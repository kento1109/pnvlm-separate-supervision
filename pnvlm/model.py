"""OpenCLIP ViT-B/16 backbone and the shared-pooled proposed model.

`pos_enc`, `text_to_vision`, `learnable_random_queries`, and `decoder` are
kept for checkpoint compatibility and for the initialization order of a
from-scratch run. The forward pass does not use them.
"""

from __future__ import annotations

import math

import open_clip
import torch
import torch.nn.functional as F
from positional_encodings.torch_encodings import PositionalEncodingPermute2D
from torch import nn


class AttentionMIL(nn.Module):
    """Attention-based MIL pooling over K view embeddings. Masked positions receive -inf."""

    def __init__(self, feature_size: int, M: int = 256, L: int = 128, attention_branches: int = 1):
        super().__init__()
        self.M = M
        self.L = L
        self.ATTENTION_BRANCHES = attention_branches
        self.feature_size = feature_size
        self.projector = nn.Sequential(nn.Linear(feature_size, self.M), nn.ReLU())
        self.attention = nn.Sequential(
            nn.Linear(self.M, self.L),
            nn.Tanh(),
            nn.Linear(self.L, self.ATTENTION_BRANCHES),
        )
        nn.init.kaiming_normal_(self.projector[0].weight)
        nn.init.kaiming_normal_(self.attention[0].weight)
        nn.init.kaiming_normal_(self.attention[2].weight)

    def forward(self, embeds: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        projected = self.projector(embeds)
        attentions = self.attention(projected)
        if mask is not None:
            attentions = attentions.masked_fill((1 - mask).unsqueeze(-1).to(torch.bool), float("-inf"))
        attentions = F.softmax(attentions, dim=1)
        return (attentions * projected).sum(dim=1)


class OpenCLIPBackbone(nn.Module):
    """CLIP image tower. The last ``unfreeze_blocks`` residual blocks stay trainable."""

    def __init__(self, model_id: str = "ViT-B-16", pretrained: str = "openai", unfreeze_blocks: int = 6):
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(
            model_id,
            pretrained=pretrained,
            force_quick_gelu=(pretrained == "openai"),
        )
        self.visual = model.visual
        self.embed_dim = self.visual.transformer.width
        # Same modules as visual.transformer.resblocks, so checkpoints store both prefixes.
        self.blocks = self.visual.transformer.resblocks
        with torch.no_grad():
            device = next(self.parameters()).device
            self.output_dim = int(self.visual(torch.zeros(1, 3, 224, 224, device=device)).shape[-1])
        for param in self.visual.parameters():
            param.requires_grad = False
        if unfreeze_blocks > 0:
            for block in self.blocks[-unfreeze_blocks:]:
                for param in block.parameters():
                    param.requires_grad = True
        self.is_frozen = unfreeze_blocks == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.visual(x)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.is_frozen:
            self.visual.eval()
        return self


class ProposedModel(nn.Module):
    """One shared pooled visual vector, compared with every finding's class prompts."""

    def __init__(
        self,
        vision_backbone: OpenCLIPBackbone,
        attribute_names: list[str],
        embed_dim: int = 512,
        decoder_depth: int = 2,
        initial_temperature: float = 0.07,
        logit_scale_max: float = 100.0,
        fusion_dropout: float = 0.1,
    ):
        super().__init__()
        self.vision_backbone = vision_backbone
        self.attribute_names = list(attribute_names)
        self.embed_dim = embed_dim
        self.vision_dim = self.vision_backbone.embed_dim
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / initial_temperature)),
            requires_grad=False,
        )
        self.logit_scale_max = float(logit_scale_max) if logit_scale_max and logit_scale_max > 0 else None
        # Kept for checkpoint compatibility and init order. Not used in forward.
        self.pos_enc = PositionalEncodingPermute2D(self.vision_dim)
        self.text_to_vision = nn.Linear(embed_dim, self.vision_dim)
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.vision_dim, self.vision_dim),
            nn.LayerNorm(self.vision_dim),
            nn.Dropout(fusion_dropout),
        )
        # Kept for checkpoint compatibility and init order. Not used in forward.
        self.learnable_random_queries = nn.Parameter(torch.randn(len(attribute_names), self.vision_dim))
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.vision_dim,
            nhead=8,
            batch_first=True,
            norm_first=True,
        )
        # Kept for checkpoint compatibility and init order. Not used in forward.
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_depth)
        self.projector = nn.Sequential(
            nn.Linear(self.vision_dim, self.vision_dim),
            nn.LayerNorm(self.vision_dim),
            nn.GELU(),
            nn.Linear(self.vision_dim, embed_dim),
        )
        visual_out_dim = int(vision_backbone.output_dim)
        if visual_out_dim != self.vision_dim:
            self.mil_vision_proj = nn.Linear(visual_out_dim, self.vision_dim)
        else:
            self.mil_vision_proj = None
        self.mil_aggregator = AttentionMIL(
            feature_size=self.vision_dim,
            M=self.vision_dim,
            L=max(self.vision_dim // 2, 64),
            attention_branches=1,
        )
        for name in ("text_to_vision", "decoder", "learnable_random_queries"):
            module = getattr(self, name)
            if isinstance(module, nn.Parameter):
                module.requires_grad = False
            else:
                for param in module.parameters():
                    param.requires_grad = False

    def load_state_dict(self, state_dict, strict: bool = True):
        migrated = dict(state_dict)
        # Some checkpoints name this parameter log_temperature_inv.
        if "log_temperature_inv" in migrated and "logit_scale" not in migrated:
            migrated["logit_scale"] = migrated.pop("log_temperature_inv")
        elif "log_temperature_inv" in migrated:
            migrated.pop("log_temperature_inv")
        return super().load_state_dict(migrated, strict=strict)

    def get_temperature(self) -> torch.Tensor:
        scale = self.logit_scale
        if self.logit_scale_max is not None:
            scale = scale.clamp(max=math.log(self.logit_scale_max))
        return 1.0 / scale.exp()

    def encode_pooled_visual(self, x: torch.Tensor, mil_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Attention-based MIL pooling of nine CLIP embeddings, then the fusion layer. Returns [B, 768]."""
        if x.dim() != 5:
            raise ValueError(f"expected image bag [B, K, C, H, W], got {tuple(x.shape)}")
        batch, views, channels, height, width = x.shape
        features = self.vision_backbone(x.view(batch * views, channels, height, width))
        if self.mil_vision_proj is not None:
            features = self.mil_vision_proj(features)
        features = features.view(batch, views, self.vision_dim)
        pooled = self.mil_aggregator(features, mask=mil_mask)
        return self.fusion_layer(pooled)

    def forward(self, x: torch.Tensor, mil_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return L2-normalized embeddings [B, n_findings, D], replicated across findings."""
        pooled = self.encode_pooled_visual(x, mil_mask=mil_mask)
        embedded = F.normalize(self.projector(pooled), dim=-1)
        n_attr = len(self.attribute_names)
        return embedded.unsqueeze(1).expand(-1, n_attr, -1).contiguous()


def text_encoder_parameters(clip_model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the CLIP text transformer. Token embeddings and the text projection stay fixed."""
    transformer = getattr(clip_model, "transformer", None)
    if not isinstance(transformer, nn.Module):
        raise TypeError("OpenCLIP model has no transformer module")
    return [param for param in transformer.parameters() if param.requires_grad]


def build_models(cfg: dict, attribute_names: list[str], device: torch.device):
    """Create the text tower, then the vision tower, then the proposed head.

    This order matches the training run, so a fresh initialization draws random
    weights in the same sequence.
    """
    model_name = "ViT-B-16"
    pretrained = "openai"
    clip_model, _, _ = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        force_quick_gelu=True,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    clip_model = clip_model.to(device)
    backbone = OpenCLIPBackbone(
        model_id=model_name,
        pretrained=pretrained,
        unfreeze_blocks=int(cfg["model"]["unfreeze_blocks"]),
    ).to(device)
    model = ProposedModel(
        vision_backbone=backbone,
        attribute_names=attribute_names,
        embed_dim=int(cfg["model"]["embed_dim"]),
        decoder_depth=int(cfg["model"]["decoder_depth"]),
        initial_temperature=float(cfg["loss"]["temperature"]),
        logit_scale_max=float(cfg["loss"]["logit_scale_max"]),
        fusion_dropout=float(cfg["model"]["fusion_dropout"]),
    ).to(device)
    return clip_model, tokenizer, model
