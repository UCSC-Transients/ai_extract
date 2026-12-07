"""Stage 1 center prediction trainer with diagnostics."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from ai_extract.training.checkpoints import load_checkpoint, save_checkpoint
from ai_extract.training.provenance import dataset_splits, dataset_identity
from ai_extract.models.shared_multitask.model import SpectrumMultiTaskCNN
from ai_extract.models.stage1_center_only.rescale_params import rescale_params_stage1
from ai_extract.models.spectrum_extraction_vit import SpectrumExtractionViT
from ai_extract.spectrum_2d_dataset import Spectrum2DDataset
from ai_extract.training.csv_schema import normalize_input_params_df, normalize_labels_df
from ai_extract.training.paths import artificial_data_root, ensure_layout, resolve_checkpoint, stage_checkpoint, stage_run_dir
from ai_extract.training.extraction_targets import ExtractionTargets, peak_index_from_center
from ai_extract.training.stage1_losses import narrow_peak_hinge_loss, tail_weighted_center_loss
from ai_extract.training.spatial_profile import (
    collapse_flat_profile_batch_blue,
    collapse_flat_profile_batch_red,
)
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.stage1_bounds import is_search_band_edge
from ai_extract.utils.flat_profile import get_collapsed_profile

def pick_device(device_choice: str) -> torch.device:
    d = (device_choice or "auto").lower()
    if d == "cpu":
        return torch.device("cpu")
    if d == "cuda":
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    if d == "mps":
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_output_path(path: str, data_root: str) -> str:
    if os.path.isabs(path):
        out = path
    else:
        out = os.path.normpath(os.path.join(data_root, path))
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return out


def normalize_batch(x: torch.Tensor) -> torch.Tensor:
    """Legacy batch-wide norm — prefer dataset norm only (batch_normalize=False)."""
    return (x - x.mean()) / (x.std() + 1e-6)


def load_state_dict_compatible(model: nn.Module, path: str, device: torch.device) -> tuple[list[str], list[str]]:
    """Strict current-format restore; legacy checkpoints must be retrained."""
    load_checkpoint(model, path, device)
    return [], []


def collate_extraction_batch(batch: list) -> tuple[torch.Tensor, torch.Tensor, ExtractionTargets]:
    blues, reds, tgts = zip(*batch)
    obs_keys: list[str] = []
    for t in tgts:
        if t.obs_keys:
            obs_keys.extend(t.obs_keys)
    return (
        torch.stack(blues),
        torch.stack(reds),
        ExtractionTargets(
            center_y=torch.stack([t.center_y for t in tgts]),
            trace_blue=torch.stack([t.trace_blue for t in tgts]),
            trace_red=torch.stack([t.trace_red for t in tgts]),
            has_trace=torch.stack([t.has_trace for t in tgts]),
            peak_index=torch.stack([t.peak_index for t in tgts]),
            obs_keys=obs_keys if obs_keys else None,
        ),
    )


def prepare_inputs(blue_img: torch.Tensor, red_img: torch.Tensor, batch_normalize: bool) -> torch.Tensor:
    if batch_normalize:
        raise ValueError("Batch normalization changes the versioned input contract; use dataset preprocessing")
    return torch.cat([blue_img, red_img], dim=1)


class CenterSupervisedDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        root_dir: str,
        y_min: float = 60.0,
        y_max: float = 100.0,
        *,
        labels_csv: str | None = None,
    ):
        dataset_identity(root_dir, verify=True)
        inp = normalize_input_params_df(pd.read_csv(csv_path))
        if labels_csv and os.path.isfile(labels_csv):
            lab = normalize_labels_df(pd.read_csv(labels_csv))
            trace_cols = [
                "blue_image",
                "red_image",
                "trace_b_b",
                "trace_b_c",
                "trace_b_d",
                "trace_r_b",
                "trace_r_c",
                "trace_r_d",
            ]
            scenario_cols = [
                "sn_gal_ratio",
                "sn_pos",
                "gal_pos",
                "sky_ratio",
                "gal_sep",
                "bg_regime",
                "scenario",
            ]
            merge_cols = trace_cols + [c for c in scenario_cols if c in lab.columns]
            have = [c for c in merge_cols if c in lab.columns]
            self.labels = inp.merge(lab[have], on=["blue_image", "red_image"], how="left")
        else:
            self.labels = inp
        self.root_dir = root_dir
        self.y_min = y_min
        self.y_max = y_max
        self.valid_indices: list[int] = []
        for pos in range(len(self.labels)):
            row = self.labels.iloc[pos]
            try:
                cy = float(row["center_y"])
                if y_min <= cy <= y_max:
                    self.valid_indices.append(pos)
            except (KeyError, ValueError, TypeError):
                continue
        self.base = Spectrum2DDataset(csv_path, root_dir, return_blue_red_and_truth=False)
        self.base.labels = self.labels
        if not self.valid_indices:
            raise ValueError(f"No rows with {y_min}<=center_y<={y_max}")

    def __len__(self):
        return len(self.valid_indices)

    def _trace_vec(self, row, prefix: str) -> tuple[torch.Tensor, bool]:
        cols = [f"{prefix}_b", f"{prefix}_c", f"{prefix}_d"]
        if all(c in row.index and pd.notna(row[c]) for c in cols):
            return torch.tensor([float(row[c]) for c in cols], dtype=torch.float32), True
        return torch.zeros(3, dtype=torch.float32), False

    def __getitem__(self, idx):
        base_idx = self.valid_indices[idx]
        row = self.labels.iloc[base_idx]
        blue, red = self.base[base_idx]
        center_y = float(row["center_y"])
        trace_b, has_b = self._trace_vec(row, "trace_b")
        trace_r, has_r = self._trace_vec(row, "trace_r")
        from ai_extract.training.per_sample_trace_search import obs_key_from_row

        targets = ExtractionTargets(
            center_y=torch.tensor(center_y, dtype=torch.float32),
            trace_blue=trace_b,
            trace_red=trace_r,
            has_trace=torch.tensor(has_b and has_r, dtype=torch.bool),
            peak_index=torch.tensor(0, dtype=torch.long),
            obs_keys=[obs_key_from_row(row)],
        )
        return blue, red, targets


def center_penalty_loss(
    center_pred, profile, threshold=0.4, profile_start=30, profile_bin=2
):
    _, width = profile.shape
    with torch.no_grad():
        lo, hi = (60, 100)
        start_idx = max(0, (lo - profile_start) // profile_bin)
        end_idx = (hi - profile_start) // profile_bin + 1
        valid_range = profile[:, start_idx:end_idx]
        profile_min = valid_range.min(dim=1, keepdim=True).values
        profile_max = valid_range.max(dim=1, keepdim=True).values
        norm_profile = (profile - profile_min) / (profile_max - profile_min + 1e-6)
    center_pred = center_pred.clamp(0, width - 1 - 1e-3)
    idx_left = center_pred.floor().long()
    idx_right = idx_left + 1
    weight_right = center_pred - idx_left.float()
    weight_left = 1.0 - weight_right
    val_left = torch.gather(norm_profile, 1, idx_left.unsqueeze(1)).squeeze(1)
    val_right = torch.gather(norm_profile, 1, idx_right.unsqueeze(1)).squeeze(1)
    interp_val = weight_left * val_left + weight_right * val_right
    penalty = torch.relu(threshold - interp_val) ** 2
    return penalty.mean()


@dataclass
class Stage1Config:
    csv: str = "input_params.csv"
    root: str = ""  # default: ai_extract/AIEXTRACT_WORKSPACE/artificial_data
    epochs: int = 8
    batch_size: int = 8
    val_ratio: float = 0.2
    lr: float = 2e-4
    penalty_weight: float = 25.0
    batch_normalize: bool = False
    checkpoint: str = ""  # default: AIEXTRACT_WORKSPACE/stage1/checkpoints/stage1_center_best.pt
    plot_dir: str = ""  # default: under latest run dir
    run_dir: str = ""  # default: AIEXTRACT_WORKSPACE/stage1/runs/<timestamp>
    max_samples: int = 0
    seed: int = 42
    model_type: str = "spectrum_extraction"
    labels_csv: str = ""
    device: str = "auto"
    num_workers: int = 0
    y_min: float = 60.0
    y_max: float = 100.0
    scenario_oversample: bool = False
    init_checkpoint: str = ""
    trace_weight: float = 0.0
    peak_weight: float = 0.35
    peak_center_weight: float = 0.15
    center_aux_weight: float = 1.0
    narrow_peak_weight: float = 0.15
    tail_threshold_px: float = 3.0
    tail_boost: float = 4.0
    checkpoint_metric: str = "p90"  # p90 | median | mae_reg
    freeze_regression_heads: bool = False
    width_weight: float = 0.0
    width_target_px: float = 5.0


@dataclass
class Stage1RunResult:
    best_mae: float
    final_val: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)
    run_dir: str = ""
    checkpoint_path: str = ""


class Stage1Trainer:
    def __init__(self, cfg: Stage1Config):
        self.cfg = cfg
        ensure_layout()
        self.data_root = str(artificial_data_root()) if not cfg.root or cfg.root == "." else cfg.root
        self.device = pick_device(cfg.device)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        if cfg.run_dir:
            self.run_dir = resolve_output_path(os.path.join(cfg.run_dir, ts), self.data_root)
        else:
            self.run_dir = str(stage_run_dir(1, ts))
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(asdict(cfg), f, indent=2)

    def _make_train_loader(self, train_ds, loader_kw: dict) -> DataLoader:
        if not self.cfg.scenario_oversample:
            return DataLoader(train_ds, shuffle=True, **loader_kw)
        base: CenterSupervisedDataset = train_ds.dataset
        hard = {"galaxy_trace_candidate", "gal_brighter_than_sn"}
        weights: list[float] = []
        for idx in train_ds.indices:
            row = base.labels.iloc[base.valid_indices[idx]]
            scen = str(row.get("scenario", ""))
            if scen in hard:
                weights.append(5.0)
            elif "wide_sep" in scen:
                weights.append(3.0)
            else:
                weights.append(1.0)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(train_ds, sampler=sampler, **loader_kw)

    def _build_model(self) -> nn.Module:
        if self.cfg.model_type == "legacy_cnn":
            model = SpectrumMultiTaskCNN(shared_dim=5, out_dim=32).to(self.device)
            with torch.no_grad():
                model.center_head_blue[0].weight.zero_()
                model.center_head_blue[0].bias.zero_()
                model.center_head_red[0].weight.zero_()
                model.center_head_red[0].bias.zero_()
            return model
        if self.cfg.model_type in ("vit_profile", "spectrum_extraction"):
            return SpectrumExtractionViT(y_min=self.cfg.y_min, y_max=self.cfg.y_max).to(self.device)
        raise ValueError(f"Unknown model_type: {self.cfg.model_type}")

    def _forward(self, model, inputs):
        if self.cfg.model_type == "legacy_cnn":
            return model(inputs)
        return model(inputs)

    def _loss_step(self, model, inputs, targets: ExtractionTargets, loss_fn):
        target = targets.center_y
        if self.cfg.model_type == "legacy_cnn":
            profile_blue, profile_red, center_blue, center_red, *_ = model(inputs)
            params = rescale_params_stage1(torch.cat([center_blue, center_red], dim=1))
            pred_b, pred_r = params[:, 5], params[:, 6]
            pen_b = center_penalty_loss(pred_b, profile_blue[:, 50:100])
            pen_r = center_penalty_loss(pred_r, profile_red[:, 50:100])
            center_loss = loss_fn(pred_b, target) + loss_fn(pred_r, target)
            penalty_loss = pen_b + pen_r
            loss = center_loss + self.cfg.penalty_weight * penalty_loss
            return loss, pred_b.detach(), pred_r.detach(), center_loss.detach(), penalty_loss.detach(), {}

        out = self._forward(model, inputs)
        prof_b = collapse_flat_profile_batch_blue(inputs)
        prof_r = collapse_flat_profile_batch_red(inputs)
        pen_b = center_penalty_loss(out.center_blue, prof_b, profile_start=0, profile_bin=1)
        pen_r = center_penalty_loss(out.center_red, prof_r, profile_start=0, profile_bin=1)
        peak_valid = out.peak_valid

        peak_idx = peak_index_from_center(target, out.peak_y_norm, ny=160, valid=peak_valid)
        peak_loss = F.cross_entropy(out.peak_logits, peak_idx)
        peak_center_loss = loss_fn(out.center_peaks, target)
        center_loss = tail_weighted_center_loss(
            out.center_blue,
            out.center_red,
            target,
            tail_threshold_px=self.cfg.tail_threshold_px,
            tail_boost=self.cfg.tail_boost,
        )
        penalty_loss = pen_b + pen_r

        narrow_loss = narrow_peak_hinge_loss(
            out.center_peaks, out.peak_y_norm, out.peak_width, peak_valid
        )

        trace_loss = out.center_blue.sum() * 0.0
        if self.cfg.trace_weight > 0 and targets.has_trace.any():
            m = targets.has_trace
            trace_loss = loss_fn(out.trace_blue[m], targets.trace_blue[m]) + loss_fn(
                out.trace_red[m], targets.trace_red[m]
            )

        width_loss = out.center_blue.sum() * 0.0
        if self.cfg.width_weight > 0:
            w_tgt = torch.full_like(out.width_pix, self.cfg.width_target_px)
            width_loss = loss_fn(out.width_pix, w_tgt)

        pred_loss = out.center_blue.sum() * 0.0
        if self.cfg.center_aux_weight > 0:
            pred_loss = tail_weighted_center_loss(
                out.center_peaks,
                out.center_peaks,
                target,
                tail_threshold_px=self.cfg.tail_threshold_px,
                tail_boost=self.cfg.tail_boost,
            )

        loss = (
            center_loss
            + self.cfg.penalty_weight * penalty_loss
            + self.cfg.peak_weight * peak_loss
            + self.cfg.peak_center_weight * peak_center_loss
            + self.cfg.narrow_peak_weight * narrow_loss
            + self.cfg.center_aux_weight * pred_loss
            + self.cfg.trace_weight * trace_loss
            + self.cfg.width_weight * width_loss
        )
        extra = {
            "peak_loss": peak_loss.detach(),
            "peak_center_loss": peak_center_loss.detach(),
            "narrow_loss": narrow_loss.detach(),
            "trace_loss": trace_loss.detach() if isinstance(trace_loss, torch.Tensor) else trace_loss,
        }
        return (
            loss,
            out.center_blue.detach(),
            out.center_red.detach(),
            center_loss.detach(),
            penalty_loss.detach(),
            extra,
        )

    def metrics(self, model, loader) -> dict[str, Any]:
        model.eval()
        err_b, err_r, err_classical = [], [], []
        with torch.no_grad():
            for blue_img, red_img, targets in loader:
                inputs = prepare_inputs(blue_img, red_img, self.cfg.batch_normalize).to(self.device)
                cy = targets.center_y.to(self.device)
                if self.cfg.model_type == "legacy_cnn":
                    _, _, cb, cr, *_ = model(inputs)
                    params = rescale_params_stage1(torch.cat([cb, cr], dim=1))
                    pred_b, pred_r = params[:, 5], params[:, 6]
                else:
                    out = self._forward(model, inputs)
                    pred_b = out.center_blue
                    pred_r = out.center_red
                    err_classical.extend((out.center_classical - cy).abs().cpu().tolist())
                err_b.append((pred_b - cy).abs().cpu().numpy())
                err_r.append((pred_r - cy).abs().cpu().numpy())
        eb = np.concatenate(err_b) if err_b else np.array([])
        er = np.concatenate(err_r) if err_r else np.array([])
        per_sample_max = np.maximum(eb, er) if eb.size and er.size else np.array([])
        n = per_sample_max.size
        tail3 = int(np.sum(per_sample_max >= 3.0)) if n else 0
        tail5 = int(np.sum(per_sample_max >= 5.0)) if n else 0
        mae_reg = float((np.mean(eb) + np.mean(er)) / 2.0) if eb.size else 0.0
        median_max = float(np.median(per_sample_max)) if n else 0.0
        p90_max = float(np.percentile(per_sample_max, 90)) if n else 0.0
        # Primary tail score for checkpointing (lower is better).
        tail_score = p90_max + 0.5 * (tail5 / max(n, 1))
        return {
            "classical_mae": float(np.mean(err_classical)) if err_classical else float("nan"),
            "mae_blue": float(np.mean(eb)) if eb.size else 0.0,
            "mae_red": float(np.mean(er)) if er.size else 0.0,
            "mae_reg_mean": mae_reg,
            "mae_mean": mae_reg,
            "median_max_err": median_max,
            "p90_max_err": p90_max,
            "p90_err": p90_max,
            "p95_max_err": float(np.percentile(per_sample_max, 95)) if n else 0.0,
            "max_err": float(np.max(per_sample_max)) if n else 0.0,
            "n_tail_3px": tail3,
            "n_tail_5px": tail5,
            "tail_score": tail_score,
            "errors_blue": eb,
            "errors_red": er,
            "per_sample_max": per_sample_max,
        }

    def _checkpoint_score(self, val_stats: dict[str, Any]) -> float:
        metric = (self.cfg.checkpoint_metric or "p90").lower()
        if metric == "median":
            return float(val_stats.get("median_max_err", val_stats.get("p90_err", 0.0)))
        if metric == "mae_reg":
            return float(val_stats.get("mae_reg_mean", val_stats.get("mae_mean", 0.0)))
        if metric == "tail_score":
            return float(val_stats.get("tail_score", val_stats.get("p90_max_err", 0.0)))
        return float(val_stats.get("p90_max_err", val_stats.get("p90_err", 0.0)))

    def fit(self) -> Stage1RunResult:
        cfg = self.cfg
        root_dir = os.path.abspath(self.data_root)
        csv_path = os.path.join(root_dir, cfg.csv) if not os.path.isabs(cfg.csv) else cfg.csv
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        labels_path = ""
        if cfg.labels_csv:
            labels_path = (
                os.path.join(root_dir, cfg.labels_csv)
                if not os.path.isabs(cfg.labels_csv)
                else cfg.labels_csv
            )
        full_ds = CenterSupervisedDataset(
            csv_path, root_dir, cfg.y_min, cfg.y_max, labels_csv=labels_path or None
        )
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]

        train_ds, val_ds, _ = dataset_splits(full_ds, root_dir, seed=cfg.seed, val_ratio=cfg.val_ratio)
        loader_kw = {"batch_size": cfg.batch_size, "collate_fn": collate_extraction_batch}
        if cfg.num_workers > 0:
            loader_kw["num_workers"] = cfg.num_workers
        train_loader = self._make_train_loader(train_ds, loader_kw)
        val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

        model = self._build_model()
        if not cfg.checkpoint:
            ckpt_path = str(stage_checkpoint(1, "stage1_center_best.pt"))
        elif os.path.isabs(cfg.checkpoint):
            ckpt_path = cfg.checkpoint
        elif "/" in cfg.checkpoint:
            ckpt_path = resolve_output_path(cfg.checkpoint, root_dir)
        else:
            ckpt_path = str(stage_checkpoint(1, cfg.checkpoint))
        init_path = cfg.init_checkpoint
        if init_path:
            init_path = str(resolve_checkpoint(1, init_path)) if not os.path.isabs(init_path) else init_path
        else:
            init_path = ""
        if init_path:
            missing, unexpected = load_state_dict_compatible(model, init_path, self.device)
            print(
                f"init {init_path}: loaded {len(model.state_dict()) - len(missing)}/{len(model.state_dict())} "
                f"params; new={len(missing)} skipped={len(unexpected)}",
                flush=True,
            )

        if cfg.freeze_regression_heads and cfg.model_type in ("vit_profile", "spectrum_extraction"):
            for name in ("head_blue", "head_red", "fusion"):
                for pname, p in model.named_parameters():
                    if name in pname:
                        p.requires_grad = False

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable, lr=cfg.lr)
        loss_fn = nn.SmoothL1Loss(beta=1.0)
        history = []
        best_mae = float("inf")

        for epoch in range(cfg.epochs):
            model.train()
            train_loss = 0.0
            train_center = 0.0
            train_penalty = 0.0
            train_peak = 0.0
            train_trace = 0.0
            n_batches = 0
            for blue_img, red_img, targets in train_loader:
                inputs = prepare_inputs(blue_img, red_img, cfg.batch_normalize).to(self.device)
                targets = ExtractionTargets(
                    center_y=targets.center_y.to(self.device),
                    trace_blue=targets.trace_blue.to(self.device),
                    trace_red=targets.trace_red.to(self.device),
                    has_trace=targets.has_trace.to(self.device),
                    peak_index=targets.peak_index.to(self.device),
                )
                loss, _, _, c_loss, p_loss, extra = self._loss_step(model, inputs, targets, loss_fn)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                train_center += c_loss.item()
                train_penalty += p_loss.item()
                train_peak += extra.get("peak_loss", torch.tensor(0.0)).item()
                train_trace += extra.get("trace_loss", torch.tensor(0.0)).item()
                n_batches += 1
            val_stats = self.metrics(model, val_loader)
            ck_score = self._checkpoint_score(val_stats)
            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss / max(n_batches, 1),
                "train_center_loss": train_center / max(n_batches, 1),
                "train_penalty_loss": train_penalty / max(n_batches, 1),
                "train_peak_loss": train_peak / max(n_batches, 1),
                "train_trace_loss": train_trace / max(n_batches, 1),
                **{k: v for k, v in val_stats.items() if isinstance(v, (int, float))},
            }
            history.append(row)
            if ck_score < best_mae:
                best_mae = ck_score
                save_checkpoint(model, ckpt_path, root=root_dir, config=cfg)
            print(
                f"Epoch {epoch + 1}/{cfg.epochs} "
                f"center={row['train_center_loss']:.4f} pen={row['train_penalty_loss']:.4f} "
                f"med={val_stats['median_max_err']:.3f} p90={val_stats['p90_max_err']:.3f} "
                f"mae={val_stats['mae_reg_mean']:.3f} tail3={val_stats['n_tail_3px']} tail5={val_stats['n_tail_5px']}",
                flush=True,
            )

        load_checkpoint(model, ckpt_path, self.device, root=root_dir)
        final_val = self.metrics(model, val_loader)
        plot_dir = (
            resolve_output_path(cfg.plot_dir, root_dir)
            if cfg.plot_dir
            else os.path.join(self.run_dir, "plots")
        )
        val_plot_dir = plot_dir
        self.save_val_diagnostics(model, val_ds, final_val, history, val_plot_dir)
        self.write_outlier_registry(model, val_ds, os.path.join(self.run_dir, "outlier_registry_val.csv"))
        self._write_report(full_ds, final_val, history, best_mae)
        return Stage1RunResult(
            best_mae=best_mae,
            final_val={k: v for k, v in final_val.items() if isinstance(v, (int, float))},
            history=history,
            run_dir=self.run_dir,
            checkpoint_path=ckpt_path,
        )

    def _write_report(self, dataset, val_stats, history, best_mae):
        lines = [
            "Stage 1 center training report (tail-focused metrics)",
            f"run_dir: {self.run_dir}",
            f"checkpoint_metric: {self.cfg.checkpoint_metric}",
            f"samples: {len(dataset)}",
            f"best_{self.cfg.checkpoint_metric}: {best_mae:.4f}",
            f"final_median_max_err: {val_stats.get('median_max_err', 0):.4f}",
            f"final_p90_max_err: {val_stats.get('p90_max_err', val_stats.get('p90_err', 0)):.4f}",
            f"final_mae_reg: {val_stats.get('mae_reg_mean', val_stats['mae_mean']):.4f}",
            f"final_mae_blue: {val_stats['mae_blue']:.4f}",
            f"final_mae_red: {val_stats['mae_red']:.4f}",
            f"final_max_err: {val_stats['max_err']:.4f}",
            f"final_n_tail_3px: {val_stats.get('n_tail_3px', 0)}",
            f"final_n_tail_5px: {val_stats.get('n_tail_5px', 0)}",
        ]
        cy = dataset.labels["center_y"].astype(float)
        lines.append(f"center_y range: [{cy.min():.2f}, {cy.max():.2f}] median={cy.median():.2f}")
        report_path = os.path.join(self.run_dir, "report.txt")
        with open(report_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        pd.DataFrame(history).to_csv(os.path.join(self.run_dir, "history.csv"), index=False)

    def _load_labels_meta(self, dataset: CenterSupervisedDataset) -> pd.DataFrame | None:
        labels_path = os.path.join(dataset.root_dir, "spectra", "labels.csv")
        if not os.path.isfile(labels_path):
            return None
        lab = pd.read_csv(labels_path)
        inp = dataset.labels
        if "blue_image" not in inp.columns:
            return None
        merged = inp.merge(lab, on=["blue_image", "red_image"], how="left", suffixes=("", "_lab"))
        return merged

    def save_diagnostics(self, model, dataset, val_stats, history, plot_dir):
        import shutil

        os.makedirs(plot_dir, exist_ok=True)
        os.makedirs(self.run_dir, exist_ok=True)
        model.eval()
        meta = self._load_labels_meta(dataset)
        records = []
        with torch.no_grad():
            for i in range(len(dataset)):
                blue, red, targets = dataset[i]
                inp = prepare_inputs(
                    blue.unsqueeze(0), red.unsqueeze(0), self.cfg.batch_normalize
                ).to(self.device)
                t = targets.center_y.item()
                base_idx = dataset.valid_indices[i]
                cp = None
                deploy_y: float | None = None
                peak_extra: dict = {}
                if self.cfg.model_type == "legacy_cnn":
                    _, _, cb, cr, *_ = model(inp)
                    params = rescale_params_stage1(torch.cat([cb, cr], dim=1))
                    pb, pr = params[0, 5].item(), params[0, 6].item()
                else:
                    out = self._forward(model, inp)
                    pb, pr = out.center_blue.item(), out.center_red.item()
                    cp = out.center_peaks.item()
                    deploy_y = out.center_pred.item()
                err = max(abs(pb - t), abs(pr - t))
                if cp is not None:
                    err = max(err, abs(cp - t))
                if deploy_y is not None:
                    err = max(err, abs(deploy_y - t))
                row_meta = {}
                if meta is not None and base_idx < len(meta):
                    m = meta.iloc[base_idx]
                    for col in ("sn_gal_ratio", "scenario", "sn_pos", "gal_pos"):
                        if col in m.index and pd.notna(m[col]):
                            row_meta[col] = m[col]
                    if "sn_pos" in row_meta and "gal_pos" in row_meta:
                        row_meta["gal_sep"] = abs(float(row_meta["sn_pos"]) - float(row_meta["gal_pos"]))
                deploy_rec = deploy_y if deploy_y is not None else 0.5 * (pb + pr)
                if cp is not None:
                    peak_extra = {
                        "center_peaks": cp,
                        "center_pred": deploy_rec,
                        "peak_y_px": (out.peak_y_norm * 159.0).detach().cpu().numpy().flatten(),
                        "peak_valid": out.peak_valid.detach().cpu().numpy().flatten(),
                    }
                else:
                    peak_extra = {"center_pred": deploy_rec}
                records.append((err, i, pb, pr, t, base_idx, row_meta, blue.numpy(), red.numpy(), peak_extra))

        records.sort(key=lambda x: -x[0])
        truths = [r[4] for r in records]
        preds_b = [r[2] for r in records]
        preds_r = [r[3] for r in records]

        if any(r[6].get("sn_gal_ratio") is not None for r in records):
            ratios, errs = [], []
            for r in records:
                if "sn_gal_ratio" in r[6]:
                    ratios.append(float(r[6]["sn_gal_ratio"]))
                    deploy = r[9].get("center_pred", 0.5 * (r[2] + r[3]))
                    errs.append(abs(deploy - r[4]))
            fig, ax = plt.subplots()
            ax.scatter(np.log10(np.clip(ratios, 1e-6, None)), errs, alpha=0.6, s=15)
            ax.set_xlabel("log10(sn_gal_ratio)")
            ax.set_ylabel("|center_pred - true| px")
            fig.savefig(os.path.join(plot_dir, "err_vs_sn_gal_ratio.png"), dpi=120)
            plt.close(fig)

        if any(r[6].get("gal_sep") is not None for r in records):
            seps, errs = [], []
            for r in records:
                if "gal_sep" in r[6]:
                    seps.append(r[6]["gal_sep"])
                    deploy = r[9].get("center_pred", 0.5 * (r[2] + r[3]))
                    errs.append(abs(deploy - r[4]))
            fig, ax = plt.subplots()
            ax.scatter(seps, errs, alpha=0.6, s=15)
            ax.set_xlabel("|sn_pos - gal_pos| px")
            ax.set_ylabel("|center_pred - true| px")
            fig.savefig(os.path.join(plot_dir, "err_vs_gal_sep.png"), dpi=120)
            plt.close(fig)

        err_by_scenario: dict[str, list[float]] = {}
        for r in records:
            scen = str(r[6].get("scenario", "unknown"))
            err_by_scenario.setdefault(scen, []).append(r[0])
        if err_by_scenario:
            scen_lines = ["Stratified max-error by scenario:"]
            for scen in sorted(err_by_scenario):
                errs = err_by_scenario[scen]
                scen_lines.append(f"  {scen}: n={len(errs)} mean={np.mean(errs):.3f} p90={np.percentile(errs, 90):.3f}")
            with open(os.path.join(self.run_dir, "stratified.txt"), "w") as f:
                f.write("\n".join(scen_lines) + "\n")

        best = records[-1]
        worst = records[0]
        for tag, rec in [("best", best), ("worst", worst)]:
            _err, _i, pb, pr, ty, _bi, _meta, blue_np, red_np, peak_extra = rec
            prof = get_collapsed_profile(arm_science_channel(blue_np), already_column_skysub=True)
            y_px = np.arange(prof.size)
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.plot(y_px, prof, color="0.4", lw=0.8)
            ax.axvline(ty, color="gray", ls="--", lw=1.2, label="true")
            ax.axvline(pb, color="steelblue", ls="-", label="pred blue")
            ax.axvline(pr, color="indianred", ls="-", label="pred red")
            if peak_extra.get("center_pred") is not None:
                ax.axvline(
                    peak_extra["center_pred"],
                    color="green",
                    ls="-",
                    lw=1.4,
                    label="center_pred",
                )
            if peak_extra.get("center_peaks") is not None:
                ax.axvline(
                    peak_extra["center_peaks"],
                    color="darkorange",
                    ls="-.",
                    lw=1.2,
                    label="center_peaks",
                )
            if "peak_y_px" in peak_extra:
                valid = peak_extra.get("peak_valid", np.ones_like(peak_extra["peak_y_px"], dtype=bool))
                for ypk, ok in zip(peak_extra["peak_y_px"], valid):
                    if ok:
                        ax.axvline(float(ypk), color="gold", alpha=0.35, lw=0.8)
            ax.set_xlabel("spatial pixel (y)")
            ax.set_ylabel("sky-subtracted flux")
            ax.legend(fontsize=7, ncol=2)
            ax.set_title(f"{tag} case err={_err:.2f}px")
            fig.savefig(os.path.join(plot_dir, f"profile_overlay_{tag}.png"), dpi=120)
            plt.close(fig)

        _err, _i, pb, pr, ty, _bi, _meta, blue_np, red_np, _peak_extra = worst
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.imshow(blue_np[0], origin="lower", aspect="auto", cmap="gray")
        ax.axhline(ty, color="cyan", ls="--", lw=1)
        ax.axhline(pb, color="blue", lw=1)
        ax.set_title(f"Worst spatial map err={_err:.2f}px")
        fig.savefig(os.path.join(plot_dir, "spatial_map_err.png"), dpi=120)
        plt.close(fig)

        deploy_preds = [r[9].get("center_pred", 0.5 * (r[2] + r[3])) for r in records]
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(truths, deploy_preds, alpha=0.5, s=14, label="center_pred (deploy)", color="green")
        ax.scatter(truths, preds_b, alpha=0.25, s=10, label="center_blue")
        ax.scatter(truths, preds_r, alpha=0.25, s=10, label="center_red")
        lo, hi = 55, 105
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("true center_y")
        ax.set_ylabel("predicted y (px)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        fig.savefig(os.path.join(plot_dir, "pred_vs_true_centers.png"), dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(truths, deploy_preds, alpha=0.6, s=16, color="green")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("true center_y")
        ax.set_ylabel("center_pred (px)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title("Deploy metric: center_pred vs truth (full dataset)")
        fig.savefig(os.path.join(plot_dir, "pred_vs_true_center_pred.png"), dpi=120)
        plt.close(fig)

        all_err = np.concatenate([val_stats["errors_blue"], val_stats["errors_red"]])
        fig, ax = plt.subplots()
        ax.hist(val_stats["errors_blue"], bins=30, alpha=0.5, label="blue")
        ax.hist(val_stats["errors_red"], bins=30, alpha=0.5, label="red")
        ax.set_xlabel("|error| px")
        ax.legend()
        fig.savefig(os.path.join(plot_dir, "error_hist.png"), dpi=120)
        plt.close(fig)

        if history:
            fig, ax = plt.subplots()
            ax.plot([h["epoch"] for h in history], [h.get("train_center_loss", 0) for h in history], label="center")
            ax.plot([h["epoch"] for h in history], [h.get("train_penalty_loss", 0) for h in history], label="penalty")
            ax2 = ax.twinx()
            ax2.plot([h["epoch"] for h in history], [h["mae_mean"] for h in history], "k--", label="val_mae")
            ax.legend(loc="upper left")
            fig.savefig(os.path.join(plot_dir, "train_val_loss_curve.png"), dpi=120)
            plt.close(fig)

        for rank, rec in enumerate(records[:5]):
            _, idx, pb, pr, ty, *_ = rec
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.bar(["true", "blue", "red"], [ty, pb, pr], color=["gray", "steelblue", "indianred"])
            ax.set_title(f"Worst #{rank + 1} err={max(abs(pb-ty), abs(pr-ty)):.2f}px")
            fig.savefig(os.path.join(plot_dir, f"worst_{rank + 1}_idx{idx}.png"), dpi=120)
            plt.close(fig)

        for dest in (plot_dir, self.run_dir):
            for fn in os.listdir(plot_dir):
                if fn.endswith(".png"):
                    src = os.path.join(plot_dir, fn)
                    dst = os.path.join(dest, fn)
                    if src != dst:
                        shutil.copy2(src, dst)

    def _collect_deploy_records(self, model, subset) -> list[tuple]:
        """Build per-frame records from a Dataset or Subset (e.g. val only)."""
        model.eval()
        meta = None
        if hasattr(subset, "dataset"):
            meta = self._load_labels_meta(subset.dataset)
            base_ds = subset.dataset
        else:
            meta = self._load_labels_meta(subset)
            base_ds = subset

        records = []
        with torch.no_grad():
            for i in range(len(subset)):
                blue, red, targets = subset[i]
                inp = prepare_inputs(
                    blue.unsqueeze(0), red.unsqueeze(0), self.cfg.batch_normalize
                ).to(self.device)
                t = float(targets.center_y.item())
                if hasattr(subset, "indices"):
                    base_idx = base_ds.valid_indices[subset.indices[i]]
                else:
                    base_idx = base_ds.valid_indices[i]
                out = self._forward(model, inp)
                pb, pr = out.center_blue.item(), out.center_red.item()
                deploy_y = float(out.center_pred.item())
                cp = float(out.center_peaks.item())
                err = max(abs(deploy_y - t), abs(pb - t), abs(pr - t), abs(cp - t))
                row_meta: dict = {}
                if meta is not None and base_idx < len(meta):
                    m = meta.iloc[base_idx]
                    for col in ("sn_gal_ratio", "scenario", "sn_pos", "gal_pos", "blue_image"):
                        if col in m.index and pd.notna(m[col]):
                            row_meta[col] = m[col]
                    if "sn_pos" in row_meta and "gal_pos" in row_meta:
                        row_meta["gal_sep"] = abs(float(row_meta["sn_pos"]) - float(row_meta["gal_pos"]))
                row_meta["at_search_edge"] = is_search_band_edge(deploy_y)
                row_meta["center_pred"] = deploy_y
                peak_extra = {
                    "center_peaks": cp,
                    "center_pred": deploy_y,
                }
                records.append((err, i, pb, pr, t, base_idx, row_meta, blue.numpy(), red.numpy(), peak_extra))
        records.sort(key=lambda x: -x[0])
        return records

    def save_val_diagnostics(self, model, val_ds, val_stats, history, plot_dir):
        """Post-train val-only _vs_ plots and histograms (deploy metric)."""
        import shutil

        os.makedirs(plot_dir, exist_ok=True)
        records = self._collect_deploy_records(model, val_ds)
        truths = [r[4] for r in records]
        deploy_preds = [r[9]["center_pred"] for r in records]
        preds_b = [r[2] for r in records]
        preds_r = [r[3] for r in records]
        lo, hi = 55, 105

        if any(r[6].get("sn_gal_ratio") is not None for r in records):
            ratios, errs = [], []
            for r in records:
                if "sn_gal_ratio" in r[6]:
                    ratios.append(float(r[6]["sn_gal_ratio"]))
                    errs.append(abs(r[9]["center_pred"] - r[4]))
            fig, ax = plt.subplots()
            ax.scatter(np.log10(np.clip(ratios, 1e-6, None)), errs, alpha=0.6, s=15)
            ax.set_xlabel("log10(sn_gal_ratio)")
            ax.set_ylabel("|center_pred - true| px")
            ax.set_title(f"Val only deploy error (n={len(records)})")
            fig.savefig(os.path.join(plot_dir, "err_vs_sn_gal_ratio.png"), dpi=120)
            plt.close(fig)

        if any(r[6].get("gal_sep") is not None for r in records):
            seps, errs = [], []
            for r in records:
                if "gal_sep" in r[6]:
                    seps.append(float(r[6]["gal_sep"]))
                    errs.append(abs(r[9]["center_pred"] - r[4]))
            fig, ax = plt.subplots()
            ax.scatter(seps, errs, alpha=0.6, s=15)
            ax.set_xlabel("|sn_pos - gal_pos| px")
            ax.set_ylabel("|center_pred - true| px")
            ax.set_title(f"Val only deploy error (n={len(records)})")
            fig.savefig(os.path.join(plot_dir, "err_vs_gal_sep.png"), dpi=120)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(truths, deploy_preds, alpha=0.6, s=16, color="green")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("true center_y")
        ax.set_ylabel("center_pred (px)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(f"Val: center_pred vs truth (n={len(records)})")
        fig.savefig(os.path.join(plot_dir, "pred_vs_true_center_pred.png"), dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.scatter(truths, deploy_preds, alpha=0.5, s=14, label="center_pred", color="green")
        ax.scatter(truths, preds_b, alpha=0.25, s=10, label="center_blue")
        ax.scatter(truths, preds_r, alpha=0.25, s=10, label="center_red")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("true center_y")
        ax.set_ylabel("predicted y (px)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
        ax.set_title(f"Val: all heads vs truth (n={len(records)})")
        fig.savefig(os.path.join(plot_dir, "pred_vs_true_centers.png"), dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots()
        ax.hist(val_stats["errors_blue"], bins=30, alpha=0.5, label="blue")
        ax.hist(val_stats["errors_red"], bins=30, alpha=0.5, label="red")
        ax.set_xlabel("|error| px")
        ax.set_title("Val error histogram (per-arm vs center_y)")
        ax.legend()
        fig.savefig(os.path.join(plot_dir, "error_hist.png"), dpi=120)
        plt.close(fig)

        if history:
            fig, ax = plt.subplots()
            ax.plot([h["epoch"] for h in history], [h.get("train_center_loss", 0) for h in history], label="center")
            ax.plot([h["epoch"] for h in history], [h.get("train_penalty_loss", 0) for h in history], label="penalty")
            ax2 = ax.twinx()
            ax2.plot(
                [h["epoch"] for h in history],
                [h.get("p90_max_err", h.get("p90_err", 0)) for h in history],
                "k--",
                label="val_p90",
            )
            ax2.plot(
                [h["epoch"] for h in history],
                [h.get("median_max_err", 0) for h in history],
                "k:",
                label="val_median",
            )
            ax.legend(loc="upper left")
            ax2.legend(loc="upper right")
            fig.savefig(os.path.join(plot_dir, "train_val_loss_curve.png"), dpi=120)
            plt.close(fig)

        for dest in (plot_dir, self.run_dir):
            for fn in os.listdir(plot_dir):
                if fn.endswith(".png"):
                    src = os.path.join(plot_dir, fn)
                    dst = os.path.join(dest, fn)
                    if src != dst and os.path.isdir(dest):
                        shutil.copy2(src, dst)

    def write_outlier_registry(self, model, val_ds, csv_path: str) -> pd.DataFrame:
        """Val-set failure registry for Stage 0 triage."""
        import re

        records = self._collect_deploy_records(model, val_ds)
        rows = []
        for err, val_i, pb, pr, ty, base_idx, meta, _b, _r, peak_extra in records:
            pred = float(peak_extra["center_pred"])
            blue_image = str(meta.get("blue_image", ""))
            m = re.search(r"obs(\d+)", blue_image)
            obs_id = int(m.group(1)) if m else base_idx
            rows.append(
                {
                    "val_idx": val_i,
                    "base_idx": base_idx,
                    "obs_id": obs_id,
                    "blue_image": blue_image,
                    "true_y": ty,
                    "center_pred": pred,
                    "center_blue": pb,
                    "center_red": pr,
                    "center_peaks": peak_extra.get("center_peaks"),
                    "err_px": err,
                    "err_deploy": abs(pred - ty),
                    "scenario": meta.get("scenario"),
                    "sn_gal_ratio": meta.get("sn_gal_ratio"),
                    "gal_sep": meta.get("gal_sep"),
                    "at_search_edge": meta.get("at_search_edge"),
                }
            )
        df = pd.DataFrame(rows).sort_values("err_deploy", ascending=False)
        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
        df.to_csv(csv_path, index=False)
        return df
