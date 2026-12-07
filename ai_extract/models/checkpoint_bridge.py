"""Load Stage 2 ``TraceParamViT`` weights into ``Stage3SpectrumViT`` (shared backbone)."""
from __future__ import annotations

from pathlib import Path

import torch
from ai_extract.training.checkpoints import read_checkpoint, load_checkpoint
import torch.nn as nn

from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.models.trace_param_vit import TraceParamViT, load_trace_param_vit_checkpoint


def _copy_conv2d_first_channels(dst: nn.Conv2d, src: nn.Conv2d, n_in: int) -> None:
    """Copy ``src`` weights into the first ``n_in`` input channels of ``dst``."""
    n = min(n_in, dst.in_channels, src.in_channels)
    with torch.no_grad():
        dst.weight.zero_()
        dst.weight[:, :n].copy_(src.weight[:, :n])
        if dst.bias is not None and src.bias is not None:
            dst.bias.copy_(src.bias)


def load_trace_param_vit_into_stage3(
    model: Stage3SpectrumViT,
    path: str | Path,
    device: torch.device,
) -> tuple[list[str], list[str], list[str]]:
    """
    Initialize ``Stage3SpectrumViT`` from a ``TraceParamViT`` checkpoint.

    Copies ViT backbone + fusion + profile encoder where shapes match.
    Center / trace Legendre / width / b_sample heads stay at init (trained in Stage 3/4).
    """
    src_model = TraceParamViT().to(device)
    missing_tp, unexpected_tp = load_trace_param_vit_checkpoint(src_model, str(path), device)
    src = src_model.state_dict()
    dst_state = model.state_dict()
    loaded: list[str] = []
    skipped: list[str] = []

    for key, val in src.items():
        if key.startswith("head_blue") or key.startswith("head_red"):
            skipped.append(key)
            continue
        if key not in dst_state:
            skipped.append(key)
            continue
        if val.shape == dst_state[key].shape:
            dst_state[key] = val.clone()
            loaded.append(key)
            continue
        if key == "pre.0.weight" and val.ndim == 4 and dst_state[key].ndim == 4:
            _copy_conv2d_first_channels(model.pre[0], src_model.pre[0], n_in=2)
            dst_state[key] = model.pre[0].weight.clone()
            loaded.append(key + " (first 2 input ch)")
            if "pre.0.bias" in dst_state and "pre.0.bias" in src:
                dst_state["pre.0.bias"] = src["pre.0.bias"].clone()
                loaded.append("pre.0.bias")
            continue
        skipped.append(f"{key}: shape {tuple(val.shape)} -> {tuple(dst_state[key].shape)}")

    model.load_state_dict(dst_state, strict=True)
    not_loaded = [k for k in dst_state if k not in loaded and not any(k == x for x in loaded)]
    return loaded, skipped, not_loaded


def load_stage3_init(
    model: Stage3SpectrumViT,
    path: str | Path,
    device: torch.device,
) -> None:
    """Load init checkpoint: ``TraceParamViT`` (Stage 2 t_*) or native ``Stage3SpectrumViT`` state."""
    payload = read_checkpoint(path, device)
    if payload["architecture"] == "TraceParamViT":
        loaded, skipped, _ = load_trace_param_vit_into_stage3(model, path, device)
        required = ("pre.0.weight", "patch.weight", "encoder.layers.0.self_attn.in_proj_weight")
        if not all(any(k.startswith(prefix) for k in loaded) for prefix in required):
            raise ValueError("Trace backbone transfer missing required layers")
        print(f"Explicit TraceParamViT backbone transfer: {len(loaded)} tensors; new center/trace heads", flush=True)
    else:
        load_checkpoint(model, path, device)
