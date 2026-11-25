"""Train the proposed model with case-wise 5-fold cross-validation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from pnvlm.checkpoint import save_checkpoint
from pnvlm.data import (
    build_dataloaders,
    build_transform,
    malignancy_sample_weights,
    set_seed,
    split_fold,
    NodulePatchDataset,
)
from pnvlm.loss import attribute_loss_settings, multiclass_asymmetric_loss
from pnvlm.model import build_models, text_encoder_parameters
from pnvlm.prompts import ATTRIBUTE_PROMPTS


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def encode_prompts(clip_model, tokenizer, texts: list[str], device, *, training: bool) -> torch.Tensor:
    tokens = tokenizer(texts).to(device)
    if training:
        clip_model.train()
        embeds = clip_model.encode_text(tokens)
    else:
        clip_model.eval()
        with torch.no_grad():
            embeds = clip_model.encode_text(tokens)
    return F.normalize(embeds, dim=-1)


class Trainer:
    def __init__(self, model, clip_model, tokenizer, train_loader, valid_loader, cfg, device, checkpoint_dir: Path):
        self.model = model
        self.clip_model = clip_model
        self.tokenizer = tokenizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.cfg = cfg
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.attributes = list(cfg["outputs"])
        self.malignancy_index = self.attributes.index("malignancy")
        self.epochs = int(cfg["train"]["epochs"])
        self.lambda_mal = float(cfg["train"]["malignancy_loss_weight"])
        self.lambda_aux = float(cfg["train"]["finding_loss_weight"])
        lr = float(cfg["train"]["lr"])
        base, backbone, text = self._parameter_groups()
        groups = []
        max_lrs = []
        if base:
            groups.append({"params": base, "lr": lr})
            max_lrs.append(lr)
        if backbone:
            scaled = lr * float(cfg["train"]["backbone_lr_scale"])
            groups.append({"params": backbone, "lr": scaled})
            max_lrs.append(scaled)
        if text:
            scaled = lr * float(cfg["train"]["text_encoder_lr_scale"])
            groups.append({"params": text, "lr": scaled})
            max_lrs.append(scaled)
        self.optimizer = torch.optim.AdamW(groups, weight_decay=float(cfg["train"]["weight_decay"]))
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=max_lrs,
            epochs=self.epochs,
            steps_per_epoch=len(self.train_loader),
            pct_start=float(cfg["train"]["onecycle_pct_start"]),
            anneal_strategy=str(cfg["train"]["onecycle_anneal"]),
        )
        self.best_val_loss = float("inf")
        self.best_auroc = float("-inf")
        self.best_auprc = float("-inf")
        self.history = []

    def _parameter_groups(self):
        base, backbone = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "vision_backbone" in name:
                backbone.append(param)
            else:
                base.append(param)
        text = list(text_encoder_parameters(self.clip_model))
        return base, backbone, text

    def _prompts(self, attribute: str, *, training: bool) -> torch.Tensor:
        return encode_prompts(
            self.clip_model,
            self.tokenizer,
            ATTRIBUTE_PROMPTS[attribute],
            self.device,
            training=training,
        )

    def _batch_loss(self, batch, *, training: bool):
        images = batch["image"].to(self.device)
        labels = batch["label"].to(self.device)
        soft = batch["soft_label"].to(self.device)
        mil_mask = batch["mil_mask"].to(self.device)
        embeddings = self.model(images, mil_mask=mil_mask)
        temperature = self.model.get_temperature()
        weighted = None
        total_weight = 0.0
        per_attr = {}
        malignancy_prompts = None
        for index, attribute in enumerate(self.attributes):
            mask = labels[:, index] != -1
            if not mask.any():
                continue
            prompts = self._prompts(attribute, training=training)
            if attribute == "malignancy":
                malignancy_prompts = prompts
            gammas, weights = attribute_loss_settings(self.cfg["loss"], attribute)
            loss = multiclass_asymmetric_loss(
                embeddings[mask, index, :],
                prompts,
                soft[mask, index],
                gammas=gammas,
                weights=weights,
                clip=float(self.cfg["loss"]["clip"]),
                temperature=temperature,
            )
            weight = self.lambda_mal if attribute == "malignancy" else self.lambda_aux
            weighted = weight * loss if weighted is None else weighted + weight * loss
            total_weight += weight
            per_attr[attribute] = loss
        if weighted is None or total_weight <= 0:
            return None
        total = weighted / total_weight
        if malignancy_prompts is None:
            probability = embeddings.new_zeros(embeddings.shape[0])
            valid = torch.zeros(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
        else:
            logits = torch.matmul(embeddings[:, self.malignancy_index, :], malignancy_prompts.t()) / temperature
            probability = F.softmax(logits, dim=-1)[:, 1]
            valid = labels[:, self.malignancy_index] != -1
        return total, per_attr, images, probability, valid

    def train_step(self, batch) -> float:
        self.model.train()
        breakdown = self._batch_loss(batch, training=True)
        if breakdown is None:
            raise RuntimeError("batch had no supervised labels")
        total, _, _, _, _ = breakdown
        self.optimizer.zero_grad()
        total.backward()
        self.optimizer.step()
        self.scheduler.step()
        return float(total.detach().item())

    @torch.no_grad()
    def validate(self) -> tuple[float, float, float]:
        self.model.eval()
        self.clip_model.eval()
        losses = []
        scores = []
        targets = []
        for batch in self.valid_loader:
            breakdown = self._batch_loss(batch, training=False)
            if breakdown is None:
                continue
            total, _, _, probability, valid = breakdown
            losses.append(float(total.item()))
            if valid.any():
                labels = batch["label"].to(self.device)
                scores.extend(probability[valid].detach().cpu().tolist())
                targets.extend(labels[valid, self.malignancy_index].detach().cpu().tolist())
        mean_loss = float(sum(losses) / max(len(losses), 1))
        y_true = torch.tensor(targets)
        y_score = torch.tensor(scores)
        if y_true.numel() == 0 or len(set(int(v) for v in targets)) < 2:
            return mean_loss, float("nan"), float("nan")
        auroc = float(roc_auc_score(y_true.numpy(), y_score.numpy()))
        auprc = float(average_precision_score(y_true.numpy(), y_score.numpy()))
        return mean_loss, auroc, auprc

    def fit(self) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.epochs):
            self.model.train()
            running = 0.0
            seen = 0
            for batch in tqdm(self.train_loader, desc=f"epoch {epoch + 1}/{self.epochs}"):
                value = self.train_step(batch)
                running += value
                seen += 1
            val_loss, auroc, auprc = self.validate()
            print(
                f"epoch {epoch + 1}: train_loss={running / max(seen, 1):.4f} "
                f"val_loss={val_loss:.4f} val_auroc={auroc:.4f} val_auprc={auprc:.4f}"
            )
            self.history.append(
                {"epoch": epoch + 1, "train_loss": running / max(seen, 1), "val_loss": val_loss, "val_auroc": auroc, "val_auprc": auprc}
            )
            if math.isfinite(val_loss) and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                save_checkpoint(
                    str(self.checkpoint_dir / "checkpoint_best.pth"),
                    self.model,
                    self.optimizer,
                    self.clip_model,
                    self.attributes,
                )
            if math.isfinite(auroc) and (
                auroc > self.best_auroc or (auroc == self.best_auroc and math.isfinite(auprc) and auprc > self.best_auprc)
            ):
                self.best_auroc = auroc
                if math.isfinite(auprc):
                    self.best_auprc = auprc
                save_checkpoint(
                    str(self.checkpoint_dir / "checkpoint_best_malignancy.pth"),
                    self.model,
                    self.optimizer,
                    self.clip_model,
                    self.attributes,
                )
                print(f"saved best malignancy checkpoint AUROC={auroc:.4f} AUPRC={auprc:.4f}")
        save_checkpoint(
            str(self.checkpoint_dir / "checkpoint_final.pth"),
            self.model,
            self.optimizer,
            self.clip_model,
            self.attributes,
        )
        pd.DataFrame(self.history).to_csv(self.checkpoint_dir / "training_history.csv", index=False)


def apply_overrides(cfg: dict, args) -> dict:
    if args.csv:
        cfg["data"]["csv_file"] = args.csv
    if args.patch_dir:
        cfg["data"]["patch_dir"] = args.patch_dir
    if args.checkpoint_dir:
        cfg["paths"]["checkpoint_dir"] = args.checkpoint_dir
    if args.device:
        cfg["device"] = args.device
    if args.num_workers is not None:
        cfg["train"]["num_workers"] = args.num_workers
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    return cfg


def run_fold(cfg: dict, fold: int, device: torch.device):
    attributes = list(cfg["outputs"])
    train_ds_full = NodulePatchDataset(
        cfg["data"]["csv_file"],
        cfg["data"]["patch_dir"],
        attributes,
        transform=build_transform(cfg, deterministic=False),
        nine_views_crop_size=int(cfg["data"]["nine_views_crop_size"]),
        nine_views_jitter=int(cfg["data"]["nine_views_jitter"]),
        eval_mode=False,
    )
    valid_ds_full = NodulePatchDataset(
        cfg["data"]["csv_file"],
        cfg["data"]["patch_dir"],
        attributes,
        transform=build_transform(cfg, deterministic=True),
        nine_views_crop_size=int(cfg["data"]["nine_views_crop_size"]),
        nine_views_jitter=int(cfg["data"]["nine_views_jitter"]),
        eval_mode=True,
    )
    train_ds, valid_ds = split_fold(train_ds_full, valid_ds_full, cfg, fold)
    print(f"fold {fold}: train={len(train_ds)} val={len(valid_ds)}")
    weights = malignancy_sample_weights(train_ds, train_ds_full, "malignancy_score")
    train_loader, valid_loader = build_dataloaders(cfg, train_ds, valid_ds, weights)
    clip_model, tokenizer, model = build_models(cfg, attributes, device)
    trainer = Trainer(
        model,
        clip_model,
        tokenizer,
        train_loader,
        valid_loader,
        cfg,
        device,
        Path(cfg["paths"]["checkpoint_dir"]) / f"fold_{fold}",
    )
    trainer.fit()


def main():
    parser = argparse.ArgumentParser(description="Train the proposed lung-nodule model.")
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--fold", type=int, default=None, help="Train one fold. Omit to train folds 0-4 in one process.")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--patch-dir", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    cfg = apply_overrides(load_config(args.config), args)
    set_seed(int(cfg["seed"]))
    device = torch.device(cfg["device"] if torch.cuda.is_available() or "cpu" in str(cfg["device"]) else "cpu")
    folds = [args.fold] if args.fold is not None else list(range(int(cfg["cv_n_splits"])))
    for fold in folds:
        run_fold(cfg, fold, device)


if __name__ == "__main__":
    main()
