"""Save and load checkpoints written by the training code."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from pnvlm.prompts import ATTRIBUTE_PROMPTS


def extract_text_encoder_payload(clip_model: nn.Module) -> dict[str, Any]:
    """Non-visual OpenCLIP weights, including the text tower and CLIP logit scale."""
    state = {
        key: value.detach().cpu().clone()
        for key, value in clip_model.state_dict().items()
        if not str(key).startswith("visual.")
    }
    return {"layout": "clip_non_visual", "state_dict": state}


def load_text_encoder_payload(clip_model: nn.Module, payload: Mapping[str, Any] | None) -> None:
    if payload is None:
        raise ValueError("checkpoint has no text encoder state")
    state = payload["state_dict"] if "state_dict" in payload else payload
    incompatible = clip_model.load_state_dict(state, strict=False)
    missing = [key for key in incompatible.missing_keys if not str(key).startswith("visual.")]
    unexpected = list(incompatible.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            "text encoder state did not match "
            f"(missing={missing[:8]}, unexpected={unexpected[:8]})"
        )


def save_checkpoint(path: str, model, optimizer, clip_model, attribute_names: list[str]) -> None:
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "attribute_names": list(attribute_names),
        "attribute_prompts": {name: ATTRIBUTE_PROMPTS[name] for name in attribute_names},
        "text_encoder_state_dict": extract_text_encoder_payload(clip_model),
    }
    torch.save(payload, path)


TEXT_ENCODER_PREFIX = "text_encoder."


def _load_model_and_text(
    model,
    clip_model,
    model_state: Mapping[str, Any],
    text_state: Mapping[str, Any] | None,
    *,
    require_text: bool,
) -> dict:
    incompatible = model.load_state_dict(model_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "model state did not match "
            f"(missing={incompatible.missing_keys[:8]}, unexpected={incompatible.unexpected_keys[:8]})"
        )
    if text_state:
        load_text_encoder_payload(clip_model, text_state)
    elif require_text:
        raise ValueError("checkpoint has no text encoder state")
    return {"model_state_dict": model_state, "text_encoder_state_dict": text_state}


def load_checkpoint(path: str, model, clip_model, *, map_location="cpu") -> dict:
    """Load a published tensor dict, or a training checkpoint that still has metadata."""
    try:
        blob = torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        blob = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(blob, dict) and "model_state_dict" in blob:
        return _load_model_and_text(
            model, clip_model, blob["model_state_dict"], blob.get("text_encoder_state_dict"), require_text=True
        )
    if not isinstance(blob, dict):
        raise TypeError(f"expected a tensor dict, got {type(blob).__name__}")
    text_state = {
        key[len(TEXT_ENCODER_PREFIX) :]: value
        for key, value in blob.items()
        if str(key).startswith(TEXT_ENCODER_PREFIX)
    }
    model_state = {key: value for key, value in blob.items() if not str(key).startswith(TEXT_ENCODER_PREFIX)}
    return _load_model_and_text(model, clip_model, model_state, text_state or None, require_text=False)
