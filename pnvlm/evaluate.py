"""External evaluation: five-fold mean, beta calibration, patient-level metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from betacal import BetaCalibration
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from pnvlm.checkpoint import load_checkpoint
from pnvlm.data import NodulePatchDataset, build_transform, collate_bag_batch, group_kfold_indices, set_seed
from pnvlm.model import build_models
from pnvlm.prompts import ATTRIBUTE_PROMPTS
from pnvlm.train import encode_prompts, load_config


def patient_max(case_ids, labels, probs):
    """Patient score and label are the maximum over that patient's nodules.

    Patients are ordered by the string of the case id.
    """
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs).astype(float)
    keys = np.asarray(case_ids, dtype=object)
    unique = sorted(set(keys.tolist()), key=lambda item: str(item))
    y_true = np.array([int(np.max(labels[keys == key])) for key in unique], dtype=int)
    y_score = np.array([float(np.max(probs[keys == key])) for key in unique], dtype=float)
    return y_true, y_score


def bootstrap_ci(y_true, y_score, metric, n_boot: int, seed: int):
    """Patient-level percentile interval from ``numpy.random.default_rng(seed)``.

    Resampling is unstratified and with replacement. Replicates with one class
    are skipped. The interval is the 2.5 and 97.5 percentiles.
    """
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        index = rng.integers(0, n, size=n)
        sample_y = y_true[index]
        if len(np.unique(sample_y)) < 2:
            continue
        values.append(float(metric(sample_y, y_score[index])))
    if not values:
        return float("nan"), float("nan")
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


@torch.no_grad()
def predict_dataset(model, clip_model, tokenizer, dataset, cfg, device):
    model.eval()
    clip_model.eval()
    loader = DataLoader(
        dataset,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["train"]["num_workers"]),
        collate_fn=collate_bag_batch,
    )
    malignancy = cfg["outputs"].index("malignancy")
    prompts = encode_prompts(
        clip_model, tokenizer, ATTRIBUTE_PROMPTS["malignancy"], device, training=False
    )
    probs = []
    labels = []
    case_ids = []
    file_names = []
    for batch in tqdm(loader, desc="predict"):
        images = batch["image"].to(device)
        embeddings = model(images, mil_mask=batch["mil_mask"].to(device))
        logits = torch.matmul(embeddings[:, malignancy, :], prompts.t()) / model.get_temperature()
        positive = F.softmax(logits, dim=-1)[:, 1]
        label = batch["label"][:, malignancy]
        keep = label != -1
        kept = keep.tolist()
        probs.extend(positive[keep].detach().cpu().tolist())
        labels.extend(label[keep].tolist())
        for case_id, file_name, flag in zip(batch["case_id"], batch["file_name"], kept):
            if not flag:
                continue
            case_ids.append(case_id if str(case_id).strip() else file_name)
            file_names.append(file_name)
    return {
        "probs": np.asarray(probs, dtype=float),
        "labels": np.asarray(labels, dtype=int),
        "case_id": case_ids,
        "file_name": file_names,
    }


def validation_indices(dataset: NodulePatchDataset, cfg: dict, fold: int):
    groups = dataset.metadata["case_id"].fillna("__missing_group__").astype(str).values
    _, valid_idx = group_kfold_indices(
        groups, n_splits=int(cfg["cv_n_splits"]), fold=fold, seed=int(cfg["seed"])
    )
    return valid_idx


def fit_beta(probs: np.ndarray, labels: np.ndarray) -> BetaCalibration:
    calibrator = BetaCalibration(parameters="abm")
    calibrator.fit(np.asarray(probs, dtype=float).reshape(-1), np.asarray(labels, dtype=int).reshape(-1))
    return calibrator


def build_eval_dataset(csv_file: str, patch_dir: str, cfg: dict) -> NodulePatchDataset:
    return NodulePatchDataset(
        csv_file,
        patch_dir,
        list(cfg["outputs"]),
        transform=build_transform(cfg, deterministic=True),
        nine_views_crop_size=int(cfg["data"]["nine_views_crop_size"]),
        nine_views_jitter=int(cfg["data"]["nine_views_jitter"]),
        eval_mode=True,
    )


def checkpoint_paths(args, n_splits: int) -> list[tuple[int, str]]:
    if args.checkpoint:
        folds = [int(item) for item in args.folds.split(",")] if args.folds else [0]
        if len(folds) != 1:
            raise ValueError("--checkpoint loads one file; pass a single --folds value")
        return [(folds[0], args.checkpoint)]
    root = Path(args.checkpoint_root)
    name = args.checkpoint_name
    folds = [int(item) for item in args.folds.split(",")] if args.folds else list(range(n_splits))
    paths = []
    for fold in folds:
        published = root / f"pnvlm_fold{fold}.pth"
        trained = root / f"fold_{fold}" / name
        paths.append((fold, str(published if published.is_file() else trained)))
    return paths


def main():
    parser = argparse.ArgumentParser(description="Evaluate the proposed model on an external cohort.")
    parser.add_argument("--config", default="configs/proposed.yaml")
    parser.add_argument("--checkpoint", default=None, help="One checkpoint file, for a single-fold check.")
    parser.add_argument("--checkpoint-root", default=None, help="Directory of pnvlm_fold0.pth ... pnvlm_fold4.pth, or fold_<k>/ checkpoints.")
    parser.add_argument("--checkpoint-name", default=None)
    parser.add_argument("--folds", default=None, help="Comma-separated folds, for example 0,1,2,3,4.")
    parser.add_argument("--lidc-csv", default=None)
    parser.add_argument("--lidc-patch-dir", default=None)
    parser.add_argument("--target-csv", default=None)
    parser.add_argument("--target-patch-dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg["device"] = args.device
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.checkpoint_name:
        cfg["evaluate"]["checkpoint_name"] = args.checkpoint_name
    args.checkpoint_name = cfg["evaluate"]["checkpoint_name"]
    if args.checkpoint_root is None and args.checkpoint is None:
        args.checkpoint_root = cfg["paths"]["checkpoint_dir"]
    lidc_csv = args.lidc_csv or cfg["data"]["csv_file"]
    lidc_patch = args.lidc_patch_dir or cfg["data"]["patch_dir"]
    target_csv = args.target_csv or cfg["external"]["csv_file"]
    target_patch = args.target_patch_dir or cfg["external"]["patch_dir"]
    device = torch.device(cfg["device"])
    set_seed(int(cfg["seed"]))
    paths = checkpoint_paths(args, int(cfg["cv_n_splits"]))
    target = build_eval_dataset(target_csv, target_patch, cfg)
    lidc = build_eval_dataset(lidc_csv, lidc_patch, cfg)
    fold_probs = []
    labels = None
    case_ids = None
    for fold, path in paths:
        print(f"loading fold {fold}: {path}")
        clip_model, tokenizer, model = build_models(cfg, list(cfg["outputs"]), device)
        load_checkpoint(path, model, clip_model, map_location=device)
        valid_idx = validation_indices(lidc, cfg, fold)
        val_pred = predict_dataset(model, clip_model, tokenizer, Subset(lidc, valid_idx), cfg, device)
        calibrator = fit_beta(val_pred["probs"], val_pred["labels"])
        pred = predict_dataset(model, clip_model, tokenizer, target, cfg, device)
        if labels is None:
            labels = pred["labels"]
            case_ids = pred["case_id"]
        probs = np.asarray(calibrator.predict(pred["probs"]), dtype=float).reshape(-1)
        fold_probs.append(probs)
        print(f"fold {fold}: nodules={len(probs)} mean_prob={float(np.mean(probs)):.4f}")
    stacked = np.mean(np.stack(fold_probs, axis=0), axis=0)
    y_true, y_score = patient_max(case_ids, labels, stacked)
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))
    n_boot = int(cfg["evaluate"]["n_bootstrap"])
    seed = int(cfg["evaluate"]["bootstrap_seed"])
    auroc_ci = bootstrap_ci(y_true, y_score, roc_auc_score, n_boot, seed)
    auprc_ci = bootstrap_ci(y_true, y_score, average_precision_score, n_boot, seed)
    print(
        f"patients={len(y_true)} nodules={len(stacked)} "
        f"AUROC={auroc:.4f} ({auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}) "
        f"AUPRC={auprc:.4f} ({auprc_ci[0]:.4f}, {auprc_ci[1]:.4f})"
    )


if __name__ == "__main__":
    main()
