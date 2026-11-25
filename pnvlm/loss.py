"""Multiclass asymmetric loss used by the proposed model."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _as_row(value, length: int, *, device, dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype).view(1, -1)
    if isinstance(value, (list, tuple)):
        return torch.tensor(value, device=device, dtype=dtype).view(1, -1)
    return torch.full((1, length), float(value), device=device, dtype=dtype)


def multiclass_asymmetric_loss_from_logits(
    logits: torch.Tensor,
    soft_labels: torch.Tensor,
    gammas,
    weights=None,
    clip: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Asymmetric multiclass loss from class logits [B, C].

    Each soft label in [0, 1] is mapped onto the class axis [0, C-1] and split
    between the two neighboring classes.
    """
    probs = F.softmax(logits, dim=-1)
    batch, n_classes = probs.shape
    device = logits.device
    dtype = probs.dtype
    gamma_row = _as_row(gammas, n_classes, device=device, dtype=dtype)
    weight_row = _as_row(1.0 if weights is None else weights, n_classes, device=device, dtype=dtype)

    with torch.no_grad():
        soft_targets = torch.zeros_like(probs)
        score = soft_labels.to(device=device, dtype=dtype).view(-1).clamp(0.0, 1.0)
        pos = score * float(max(n_classes - 1, 1))
        left = torch.floor(pos).long().clamp(0, n_classes - 1)
        right = torch.ceil(pos).long().clamp(0, n_classes - 1)
        weight_right = (pos - left.to(dtype)).clamp(0.0, 1.0)
        weight_left = 1.0 - weight_right
        rows = torch.arange(batch, device=device)
        soft_targets[rows, left] += weight_left
        soft_targets[rows, right] += weight_right

    loss_pos = soft_targets * weight_row * (1 - probs).pow(gamma_row) * torch.log(probs.clamp_min(eps))
    loss_pos_sum = -loss_pos.sum(dim=1)
    shifted = (probs - clip).clamp(min=0.0) if clip > 0 else probs
    neg_mask = 1.0 - soft_targets
    loss_neg = neg_mask * weight_row * shifted.pow(gamma_row) * torch.log((1 - shifted).clamp_min(eps))
    loss_neg_avg = -loss_neg.sum(dim=1) / neg_mask.sum(dim=1).clamp_min(1.0)
    return (loss_pos_sum + loss_neg_avg).mean()


def multiclass_asymmetric_loss(
    features: torch.Tensor,
    prompts: torch.Tensor,
    soft_labels: torch.Tensor,
    gammas,
    weights=None,
    clip: float = 0.05,
    temperature: float | torch.Tensor = 0.07,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Cosine logits ``features @ prompts.T / temperature``, then the asymmetric loss."""
    logits = torch.matmul(features, prompts.t()) / temperature
    return multiclass_asymmetric_loss_from_logits(
        logits,
        soft_labels,
        gammas=gammas,
        weights=weights,
        clip=clip,
        eps=eps,
    )


def attribute_loss_settings(loss_cfg: dict, attribute: str) -> tuple[list, list]:
    """Return per-class gammas and weights for one finding."""
    chosen = loss_cfg[attribute]
    return list(chosen["gammas"]), list(chosen["weights"])
