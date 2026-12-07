"""
Stage 2 — predict per-arm ``t_*`` from 2D images; trace via ``simple_apall``.

- **Input:** 2D blue + red frames only.
- **Center:** fixed ``center_y`` from labels during training (isolates trace-parameter learning).
- **Output:** separate blue / red ``TraceFinderParams`` per observation.
- **Loss (train):** supervise normalized ``t_*`` from per-sample search cache; optional spine residual
  for logging (apall vs simulator truth).
- **Metric (val / checkpoint):** ``find_trace`` spines vs simulator generation trace.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from ai_extract.training.checkpoints import load_checkpoint, save_checkpoint
from ai_extract.training.provenance import dataset_splits, dataset_identity
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from ai_extract.models.trace_param_vit import TraceParamOutput, TraceParamViT
from ai_extract.training.trace_param_decode import PARAM_NAMES
from ai_extract.training.apall_trace import (
    combined_arm_residuals_apall,
    find_trace_spine_pair_stable,
)
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.per_sample_trace_search import load_trace_param_cache
from ai_extract.training.simulator_truth_trace import simulator_spine_pair_from_labels
from ai_extract.training.stage1_trainer import (
    CenterSupervisedDataset,
    collate_extraction_batch,
    pick_device,
    prepare_inputs,
)
from ai_extract.training.paths import (
    artificial_data_root,
    ensure_layout,
    stage_checkpoint,
    stage_run_dir,
    trace_param_cache_path,
)
from ai_extract.training.trace_stability import TraceStabilitySpec


@dataclass
class Stage2Config:
    root: str = ""  # default: artificial_data_root()
    csv: str = "input_params.csv"
    labels_csv: str = "spectra/labels.csv"
    epochs: int = 20
    batch_size: int = 8
    val_ratio: float = 0.2
    lr: float = 2e-4
    seed: int = 42
    device: str = "auto"
    num_workers: int = 0
    max_samples: int = 0
    batch_normalize: bool = False
    checkpoint: str = "stage2_trace_params.pt"
    param_cache_json: str = ""  # default: AIEXTRACT_WORKSPACE/stage2/cache/per_sample_trace_params.json
    checkpoint_metric: str = "composite"  # median | p90 | composite
    checkpoint_unstable_weight: float = 0.5  # added to median/p90 when composite
    spine_loss_weight: float = 0.0  # non-diff spine term (logging only unless >0 adds STE aux later)


@dataclass
class Stage2RunResult:
    best_score: float
    final_val: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)
    run_dir: str = ""
    checkpoint_path: str = ""


class Stage2Trainer:
    def __init__(self, cfg: Stage2Config):
        self.cfg = cfg
        ensure_layout()
        self.data_root = Path(cfg.root) if cfg.root else artificial_data_root()
        cache_path = cfg.param_cache_json or str(trace_param_cache_path())
        self.param_cache = load_trace_param_cache(cache_path)
        self.cache_path = cache_path
        if not self.param_cache:
            raise FileNotFoundError(
                f"Per-sample trace param cache missing: {cache_path}\n"
                "Run: python -m ai_extract.cache_trace_param_targets"
            )
        metadata = self.param_cache.pop("__metadata__", None)
        identity = dataset_identity(self.data_root, verify=True)
        if not metadata or metadata.get("dataset_id") != identity or metadata.get("schema") != 1:
            raise ValueError("Stale/unversioned trace cache; rebuild for this exact dataset")
        import pandas as pd
        from ai_extract.training.per_sample_trace_search import obs_key_from_row
        labels = pd.read_csv(self.data_root / cfg.labels_csv)
        expected = {obs_key_from_row(row) for _, row in labels.iterrows()}
        if set(self.param_cache) != expected:
            raise ValueError("Trace cache must cover every observation exactly once")
        for key, entry in self.param_cache.items():
            for arm in ("blue", "red"):
                norm = np.asarray(entry.get(arm, {}).get("norm", []), dtype=float)
                if norm.shape != (len(PARAM_NAMES),) or not np.isfinite(norm).all() or ((norm<0)|(norm>1)).any():
                    raise ValueError(f"Invalid trace cache target: {key}/{arm}")
        self.stab_spec = TraceStabilitySpec()
        self.device = pick_device(cfg.device)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(stage_run_dir(2, ts))
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump({**asdict(cfg), "data_root": str(self.data_root)}, f, indent=2)

    def _cache_norm_pair(self, obs_key: str) -> tuple[torch.Tensor, torch.Tensor] | None:
        entry = self.param_cache.get(obs_key)
        if not entry:
            raise ValueError(f"Missing trace target: {obs_key}")
        nb = torch.tensor(entry["blue"]["norm"], dtype=torch.float32)
        nr = torch.tensor(entry["red"]["norm"], dtype=torch.float32)
        return nb, nr

    def _build_loaders(self):
        cfg = self.cfg
        root_dir = str(self.data_root.resolve())
        csv_path = os.path.join(root_dir, cfg.csv)
        labels_path = os.path.join(root_dir, cfg.labels_csv)
        full_ds = CenterSupervisedDataset(
            csv_path, root_dir, labels_csv=labels_path
        )
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]
        train_ds, val_ds, _ = dataset_splits(full_ds, self.data_root, seed=cfg.seed, val_ratio=cfg.val_ratio)
        loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_extraction_batch}
        if cfg.num_workers > 0:
            loader_kw["num_workers"] = cfg.num_workers
        return (
            DataLoader(train_ds, shuffle=True, **loader_kw),
            DataLoader(val_ds, shuffle=False, **loader_kw),
            full_ds,
            train_ds,
            val_ds,
        )

    def _param_loss_batch(self, out, targets) -> torch.Tensor:
        keys = targets.obs_keys or []
        losses = []
        for i in range(out.trace_params_blue_norm.shape[0]):
            if not bool(targets.has_trace[i].item()):
                continue
            if i >= len(keys):
                continue
            cached = self._cache_norm_pair(keys[i])
            if cached is None:
                continue
            nb, nr = cached
            nb = nb.to(out.trace_params_blue_norm.device)
            nr = nr.to(out.trace_params_red_norm.device)
            losses.append(F.smooth_l1_loss(out.trace_params_blue_norm[i], nb))
            losses.append(F.smooth_l1_loss(out.trace_params_red_norm[i], nr))
        if not losses:
            raise ValueError("Batch has no valid trace supervision")
        return torch.stack(losses).mean()

    @torch.no_grad()
    def _spine_residual_batch(
        self,
        model: TraceParamViT,
        blue_img: torch.Tensor,
        red_img: torch.Tensor,
        targets,
        out,
    ) -> list[float]:
        residuals: list[float] = []
        vb = torch.nan_to_num(out.trace_params_blue_norm, nan=0.5, posinf=1.0, neginf=0.0).clamp(0, 1)
        vr = torch.nan_to_num(out.trace_params_red_norm, nan=0.5, posinf=1.0, neginf=0.0).clamp(0, 1)
        out_fixed = TraceParamOutput(trace_params_blue_norm=vb, trace_params_red_norm=vr, feat=out.feat)
        params_b, params_r = model.decode_params_batch(out_fixed, straight_through=False)
        for i in range(blue_img.shape[0]):
            if not bool(targets.has_trace[i].item()):
                continue
            cy = float(targets.center_y[i].item())
            tb = targets.trace_blue[i].cpu().numpy()
            tr = targets.trace_red[i].cpu().numpy()
            bimg = arm_science_channel(blue_img[i].cpu().numpy(), "blue")
            rimg = arm_science_channel(red_img[i].cpu().numpy(), "red")
            nx = bimg.shape[1]
            y_sim_b, y_sim_r = simulator_spine_pair_from_labels(cy, tb, tr, nx)
            y_ap_b, y_ap_r, st = find_trace_spine_pair_stable(
                bimg,
                rimg,
                cy,
                trace_params_blue=params_b[i],
                trace_params_red=params_r[i],
            )
            if not st.valid:
                residuals.append(self.stab_spec.invalid_loss)
                continue
            res = combined_arm_residuals_apall(y_ap_b, y_sim_b, y_ap_r, y_sim_r)
            residuals.append(float(res.mean()) + st.penalty)
        return residuals

    @torch.no_grad()
    def metrics(self, model: TraceParamViT, loader: DataLoader) -> dict[str, float]:
        model.eval()
        residuals: list[float] = []
        for blue_img, red_img, targets in loader:
            inputs = prepare_inputs(blue_img, red_img, self.cfg.batch_normalize).to(self.device)
            out = model(inputs)
            residuals.extend(self._spine_residual_batch(model, blue_img, red_img, targets, out))
        arr = np.asarray(residuals, dtype=np.float64)
        finite = arr[np.isfinite(arr) & (arr < self.stab_spec.invalid_loss * 0.5)]
        if finite.size == 0:
            finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return {"n": 0.0, "median": float("inf"), "p90": float("inf"), "mean": float("inf"), "max": float("inf"), "n_unstable": float(arr.size)}
        return {
            "n": float(finite.size),
            "median": float(np.median(finite)),
            "p90": float(np.percentile(finite, 90)),
            "mean": float(np.mean(finite)),
            "max": float(np.max(finite)),
            "n_unstable": float(arr.size - finite.size),
        }

    def _checkpoint_score(self, val_stats: dict[str, float]) -> float:
        metric = (self.cfg.checkpoint_metric or "composite").lower()
        if metric == "median":
            base = float(val_stats.get("median", 0.0))
        elif metric == "p90":
            base = float(val_stats.get("p90", 0.0))
        else:
            base = float(val_stats.get("median", 0.0))
        if metric == "composite":
            base += float(self.cfg.checkpoint_unstable_weight) * float(
                val_stats.get("n_unstable", 0.0)
            )
        return base

    def fit(self) -> Stage2RunResult:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        train_loader, val_loader, full_ds, train_ds, val_ds = self._build_loaders()
        model = TraceParamViT().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
        ckpt_path = str(stage_checkpoint(2, cfg.checkpoint))
        history: list[dict[str, float]] = []
        best_score = float("inf")

        def _subset_indices(subset) -> list[int]:
            if isinstance(subset, Subset):
                return list(subset.indices)
            return list(range(len(subset)))

        for epoch in range(cfg.epochs):
            model.train()
            train_loss = 0.0
            n_batches = 0
            for blue_img, red_img, targets in train_loader:
                inputs = prepare_inputs(blue_img, red_img, cfg.batch_normalize).to(self.device)
                out = model(inputs)
                loss = self._param_loss_batch(out, targets)
                if not torch.isfinite(loss):
                    continue
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
                n_batches += 1

            val_stats = self.metrics(model, val_loader)
            score = self._checkpoint_score(val_stats)
            row = {
                "epoch": float(epoch + 1),
                "train_param_loss": train_loss / max(n_batches, 1),
                **{f"val_{k}": v for k, v in val_stats.items()},
                "checkpoint_score": score,
            }
            history.append(row)
            print(
                f"epoch {epoch + 1}/{cfg.epochs} train_loss={row['train_param_loss']:.4f} "
                f"val_median={val_stats.get('median', 0):.3f} val_p90={val_stats.get('p90', 0):.3f} "
                f"val_unstable={int(val_stats.get('n_unstable', 0))}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                save_checkpoint(model, ckpt_path, root=self.data_root, config=cfg)

        if not os.path.isfile(ckpt_path):
            save_checkpoint(model, ckpt_path, root=self.data_root, config=cfg)
        else:
            load_checkpoint(model, ckpt_path, self.device, root=self.data_root)
        with open(os.path.join(self.run_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)
        final_val = self.metrics(model, val_loader)
        return Stage2RunResult(
            best_score=best_score,
            final_val=final_val,
            history=history,
            run_dir=self.run_dir,
            checkpoint_path=ckpt_path,
        )
