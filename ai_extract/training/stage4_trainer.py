"""
Stage 4 — truth center+trace, fixed width, train ``b_sample`` on galaxy-aperture shape loss + sky-line RMS ratio.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ai_extract.training.checkpoints import load_checkpoint, save_checkpoint
from ai_extract.training.provenance import dataset_splits, dataset_identity
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from ai_extract.models.checkpoint_bridge import load_stage3_init
from ai_extract.models.stage3_spectrum_loss import spectrum_loss
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.paths import (
    artificial_data_root,
    ensure_layout,
    resolve_checkpoint,
    stage_checkpoint,
    stage_run_dir,
)
from ai_extract.training.stage1_trainer import (
    CenterSupervisedDataset,
    collate_extraction_batch,
    pick_device,
    prepare_inputs,
)
from ai_extract.training.stage4_extraction import (
    STAGE4_FIXED_WIDTH_PX_DEFAULT,
    extract_spectrum_pair,
    load_arm_fits_2d,
    load_truth_spectra,
    project_bg_sample,
    resolve_mixed_id_path,
)
from ai_extract.training.stage4_spectrum_loss import STAGE4_LOSS_KWARGS
from ai_extract.training.stage4_bg_regime import (
    bg_regime_mix_for_epoch,
    ensure_bg_regime_labels,
    pooled_metrics_by_regime,
    train_sampler_weights,
)
from ai_extract.training.stage4_tough_examples import (
    ToughExampleSummary,
    ensure_minimum_tough_examples,
    save_tough_manifest,
    tough_indices_for_dataset,
)
from ai_extract.training.bg_aperture_metrics import bg_ap_metrics_pair
from ai_extract.training.sky_line_metrics import (
    sky_line_peak_indices_blue,
    sky_line_peak_indices_red,
)
from ai_extract.training.stage4_bg_loss import (
    Stage4LossWeights,
    finite_diff_bsample_stage4_loss,
    stage4_scalar_loss,
)
from ai_extract.training.truth_geometry import TruthGeometry, truth_geometry_from_row
from ai_extract.training.per_sample_trace_search import obs_key_from_row
from ai_extract.training.galaxy_aperture import load_bg_truth_2d, load_gal_ap_truth
from ai_extract.training.stage4_spectrum_plots import (
    obs_tag_from_row,
    plot_bg_6panel,
    plot_bg_center_column_diagnostic,
    plot_bg_spatial_profile,
    plot_sky_line_residual,
    plot_spectrum_6panel,
    save_history_curve,
    save_population_plots,
)


def resolve_stage4_init_checkpoint(explicit: str = "") -> Path:
    """
    Prefer Stage 3 ``Stage3SpectrumViT`` weights so center/trace stay warm (frozen in Stage 4).

    Falls back to Stage 2 trace backbone when no Stage 3 spectrum checkpoint exists.
    """
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p.resolve()
        resolved = resolve_checkpoint(3, explicit)
        if resolved.is_file():
            return resolved
        resolved = resolve_checkpoint(2, explicit)
        if resolved.is_file():
            return resolved
        return p
    for name in (
        "stage3_spectrum_best.pt",
        "stage3_center_trace.pt",
        "stage3_spectrum.pt",
        "stage4_spectrum.pt",
    ):
        p = resolve_checkpoint(3, name)
        if p.is_file():
            return p
    return resolve_checkpoint(2, "stage2_trace_params.pt")


def set_stage4_trainable(
    model: Stage3SpectrumViT,
    *,
    unfreeze_center: bool = False,
    unfreeze_trace: bool = False,
) -> None:
    """
    Train profile encoder + profile-first ``bsample_profile`` head.

    Set ``unfreeze_center`` / ``unfreeze_trace`` when joint geometry + background
    training is ready (Stage 3 center/trace weights should already be loaded).
    """
    for p in model.parameters():
        p.requires_grad = False
    for module in (
        model.profile_conv,
        model.profile_fc,
        model.peak_fc,
        model.bsample_profile,
        model.bsample_context_raw,
    ):
        for p in module.parameters():
            p.requires_grad = True
    if unfreeze_center:
        for module in (model.head_blue, model.head_red):
            for p in module.parameters():
                p.requires_grad = True
    if unfreeze_trace:
        for module in (model.trace_blue, model.trace_red):
            for p in module.parameters():
                p.requires_grad = True


@dataclass
class Stage4Config:
    oracle_training: bool = False
    root: str = ""
    csv: str = "input_params.csv"
    labels_csv: str = "spectra/labels.csv"
    epochs: int = 15
    batch_size: int = 1
    val_ratio: float = 0.2
    lr: float = 5e-5
    seed: int = 42
    holdout_seed: int = 12345
    device: str = "auto"
    num_workers: int = 0
    max_samples: int = 0
    batch_normalize: bool = False
    init_background: str = ""
    unfreeze_center: bool = False
    unfreeze_trace: bool = False
    checkpoint: str = "stage4_bsample.pt"
    fixed_width_px: float = 1.0
    fd_eps: float = 0.5
    sky_spectrum_path: str = ""
    bg_loss_weight: float = 1.0  # alias: gal_ap MSE weight
    sky_line_ratio_weight: float = 0.0
    robust_shape_loss: bool = False
    huber_delta_sigma: float = 3.0
    bg_hf_roughness_weight: float = 10.0
    bg_center_column_weight: float = 1.0
    bg_band_width_weight: float = 0.0
    min_band_px: float = 1.0
    center_col_block_detrend: int = 0
    center_col_detrend_spatial: bool = False
    epoch_center_col_plots: bool = True
    sky_only_after_epoch: int = 8
    holdout_diags: str = "none"  # all | outliers | none
    max_holdout_diags: int = 0
    diag_worst: int = 8
    diag_random: int = 4
    diag_each_epoch: bool = True
    diag_anchor_count: int = 8
    skip_diags: bool = False
    ensure_tough_examples: bool = False
    tough_min_count: int = 80
    tough_min_fraction: float = 0.25
    tough_oversample_weight: float = 4.0
    tough_loss_scale: float = 1.0
    phase_a_tough_only: bool = False
    phase_a_epochs: int = 5
    use_bg_regime_curriculum: bool = True
    train_steps_per_epoch: int = 0
    train_log_interval: int = 50
    skip_learning_audit: bool = False
    learning_audit_max_tough: int = 24


@dataclass
class Stage4RunResult:
    best_val_bg_ap: float
    final_val: dict[str, float]
    history: list[dict[str, float]] = field(default_factory=list)
    run_dir: str = ""
    checkpoint_path: str = ""


class Stage4Trainer:
    def __init__(self, cfg: Stage4Config):
        self.cfg = cfg
        if not cfg.oracle_training:
            raise ValueError("This stage is an oracle-only synthetic experiment; pass oracle_training=True explicitly")
        if cfg.batch_size != 1:
            raise ValueError("This stage supports batch_size=1 only")
        if cfg.unfreeze_center or cfg.unfreeze_trace:
            raise ValueError("Background-only training cannot unfreeze center/trace heads")
        if cfg.sky_line_ratio_weight != 0:
            raise ValueError("Raw sky RMS ratio is not noise-normalized; keep sky_line_ratio_weight=0")
        ensure_layout()
        self.data_root = Path(cfg.root) if cfg.root else artificial_data_root()
        self.device = pick_device(cfg.device)
        self.loss_kwargs = dict(STAGE4_LOSS_KWARGS)
        self.tough_summary: ToughExampleSummary | None = None
        pkg_root = Path(__file__).resolve().parents[1]
        default_sky = pkg_root / "licksky.txt"
        self.sky_spectrum_path = cfg.sky_spectrum_path or str(default_sky)
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(stage_run_dir(4, ts))
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(
                {
                    **asdict(cfg),
                    "data_root": str(self.data_root),
                    "trainable": [
                        "profile_conv",
                        "profile_fc",
                        "peak_fc",
                        "bsample_profile",
                        "bsample_context_raw",
                    ],
                    "frozen": ["center", "trace", "width", "backbone"],
                    "geometry": "truth_labels",
                    "loss": (
                        "w_gal*block_residual + w_hf*bg_hf_roughness + w_center_col*bg_center_column "
                        "+ w_bw*band_width_penalty + w_sky*(sky_line_RMS_ratio-1)^2"
                    ),
                    "gal_ap_loss_weight": cfg.bg_loss_weight,
                    "sky_line_ratio_weight": cfg.sky_line_ratio_weight,
                    "bg_hf_roughness_weight": cfg.bg_hf_roughness_weight,
                    "bg_center_column_weight": cfg.bg_center_column_weight,
                    "center_col_block_detrend": cfg.center_col_block_detrend,
                    "center_col_detrend_spatial": cfg.center_col_detrend_spatial,
                    "bg_band_width_weight": cfg.bg_band_width_weight,
                    "min_band_px": cfg.min_band_px,
                    "robust_shape_loss": cfg.robust_shape_loss,
                    "huber_delta_sigma": cfg.huber_delta_sigma,
                    "sky_only_after_epoch": cfg.sky_only_after_epoch,
                    "ckpt_metric": (
                        "mean val stage4_loss (= weighted gal_ap + sky + bg_hf + bg_center_col + band_width)"
                    ),
                    "diagnostics_only": ["spec_loss", "bg_full_mse", "6-panel spectrum plots"],
                    "fixed_width_px": cfg.fixed_width_px,
                    "sky_spectrum_path": self.sky_spectrum_path,
                },
                f,
                indent=2,
            )

    def _labels_path(self) -> str:
        return str(self.data_root / self.cfg.labels_csv)

    def _csv_path(self) -> str:
        return str(self.data_root / self.cfg.csv)

    def _build_full_dataset(self) -> CenterSupervisedDataset:
        ds = CenterSupervisedDataset(
            self._csv_path(),
            str(self.data_root),
            labels_csv=self._labels_path(),
        )
        lab = pd.read_csv(self._labels_path())
        merge_cols = [
            "blue_truth",
            "red_truth",
            "blue_gal_ap_truth",
            "red_gal_ap_truth",
            "blue_bg_truth",
            "red_bg_truth",
            "center_b",
            "center_r",
            "scenario",
            "bg_regime",
            "sn_gal_ratio",
            "gal_sep",
            "sn_pos",
            "gal_pos",
            "sky_ratio",
        ]
        for col in merge_cols:
            if col in lab.columns and col not in ds.labels.columns:
                ds.labels = ds.labels.merge(
                    lab[["blue_image", "red_image", col]],
                    on=["blue_image", "red_image"],
                    how="left",
                )
        if "gal_sep" not in ds.labels.columns and "sn_pos" in ds.labels.columns:
            ds.labels["gal_sep"] = (ds.labels["sn_pos"] - ds.labels["gal_pos"]).abs()
        return ds

    def _prepare_tough_pool(self, full_ds: CenterSupervisedDataset) -> ToughExampleSummary:
        cfg = self.cfg
        n_gen = 0
        if cfg.ensure_tough_examples:
            raise ValueError("Training may not mutate a dataset; generate a new immutable dataset first")
        summary = tough_indices_for_dataset(full_ds.labels, full_ds.valid_indices)
        self.tough_summary = summary
        save_tough_manifest(
            os.path.join(self.run_dir, "tough_examples.json"),
            summary,
            extra={"n_generated": n_gen},
        )
        print(
            f"Stage 4 tough pool: {summary.n_tough}/{summary.n_total} "
            f"(galaxy={summary.n_galaxy} host_grad={summary.n_host_gradient} sky={summary.n_curved_sky})",
            flush=True,
        )
        return summary

    def _is_tough_idx(self, base_idx: int) -> bool:
        return self.tough_summary is not None and base_idx in self.tough_summary.scores

    def _loss_weights_for_epoch(self, epoch: int) -> Stage4LossWeights:
        cfg = self.cfg
        if epoch < cfg.sky_only_after_epoch:
            return Stage4LossWeights(
                gal_ap=cfg.bg_loss_weight,
                sky_line_ratio=0.0,
                bg_hf_roughness=cfg.bg_hf_roughness_weight,
                bg_center_column=cfg.bg_center_column_weight,
                bg_band_width=cfg.bg_band_width_weight,
                min_band_px=cfg.min_band_px,
                robust_shape=cfg.robust_shape_loss,
                huber_delta_sigma=cfg.huber_delta_sigma,
                center_col_block_detrend=cfg.center_col_block_detrend,
                center_col_detrend_spatial=cfg.center_col_detrend_spatial,
            )
        return Stage4LossWeights(
            gal_ap=cfg.bg_loss_weight,
            sky_line_ratio=cfg.sky_line_ratio_weight,
            bg_hf_roughness=cfg.bg_hf_roughness_weight,
            bg_center_column=cfg.bg_center_column_weight,
            bg_band_width=cfg.bg_band_width_weight,
            min_band_px=cfg.min_band_px,
            robust_shape=cfg.robust_shape_loss,
            huber_delta_sigma=cfg.huber_delta_sigma,
            center_col_block_detrend=cfg.center_col_block_detrend,
            center_col_detrend_spatial=cfg.center_col_detrend_spatial,
        )

    def _include_sky_line_ratio_for_epoch(self, epoch: int) -> bool:
        return epoch >= self.cfg.sky_only_after_epoch

    @staticmethod
    def _fmt_epoch_metric(value: float, *, active: bool) -> str:
        if not active or not np.isfinite(value):
            return "n/a"
        return f"{value:.4f}"

    def _ckpt_metric(self, val_total_mean: float) -> float:
        """Best checkpoint = lowest mean validation ``stage4_scalar_loss`` total."""
        return float(val_total_mean)

    def _select_diag_anchor_indices(
        self,
        val_ds: Subset,
        tough_summary: ToughExampleSummary,
    ) -> list[int]:
        val_indices = [int(val_ds.indices[i]) for i in range(len(val_ds))]
        tough_set = set(tough_summary.scores.keys())
        tough_val = [i for i in val_indices if i in tough_set]
        easy_val = [i for i in val_indices if i not in tough_set]
        n_each = max(1, self.cfg.diag_anchor_count // 2)
        rng = np.random.default_rng(self.cfg.holdout_seed)
        anchors: list[int] = []
        if easy_val:
            pick = rng.choice(len(easy_val), size=min(n_each, len(easy_val)), replace=False)
            anchors.extend(int(easy_val[int(i)]) for i in pick)
        if tough_val:
            pick = rng.choice(len(tough_val), size=min(n_each, len(tough_val)), replace=False)
            anchors.extend(int(tough_val[int(i)]) for i in pick)
        return anchors

    def _split_loaders(
        self,
        seed: int,
        tough_summary: ToughExampleSummary,
        *,
        train_epoch: int | None = None,
    ) -> tuple[DataLoader, DataLoader, CenterSupervisedDataset, Subset, Subset]:
        cfg = self.cfg
        full_ds = self._build_full_dataset()
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]
        labels_path = self._labels_path()
        full_ds.labels = ensure_bg_regime_labels(labels_path, full_ds.valid_indices)
        train_ds, val_ds, _ = dataset_splits(full_ds, self.data_root, seed=self.cfg.seed, val_ratio=cfg.val_ratio)
        kw: dict = {"batch_size": cfg.batch_size, "collate_fn": collate_extraction_batch}
        if cfg.num_workers > 0:
            kw["num_workers"] = cfg.num_workers
        train_idx = [int(train_ds.indices[i]) for i in range(len(train_ds))]
        val_idx = [int(val_ds.indices[i]) for i in range(len(val_ds))]
        if cfg.use_bg_regime_curriculum and train_epoch is not None:
            mix = bg_regime_mix_for_epoch(train_epoch + 1, total_epochs=cfg.epochs)
            weights = train_sampler_weights(full_ds.labels, train_idx, mix)
        else:
            from ai_extract.training.stage4_tough_examples import sample_weight_for_index

            weights = [
                sample_weight_for_index(
                    train_idx[i],
                    tough_summary,
                    tough_weight=cfg.tough_oversample_weight,
                )
                for i in range(len(train_idx))
            ]
        w_t = torch.tensor(weights, dtype=torch.double)
        if float(w_t.sum()) <= 0:
            w_t = torch.ones(len(weights), dtype=torch.double)
        n_train_steps = len(weights)
        if cfg.train_steps_per_epoch > 0:
            n_train_steps = min(int(cfg.train_steps_per_epoch), len(weights))
        train_loader = DataLoader(
            train_ds,
            sampler=WeightedRandomSampler(
                w_t, num_samples=n_train_steps, replacement=True
            ),
            **kw,
        )
        val_loader = DataLoader(val_ds, shuffle=False, **kw)
        return train_loader, val_loader, full_ds, train_ds, val_ds

    def _init_background_model(self) -> Stage3SpectrumViT:
        model = Stage3SpectrumViT().to(self.device)
        p = resolve_stage4_init_checkpoint(self.cfg.init_background)
        load_stage3_init(model, p, self.device)
        set_stage4_trainable(
            model,
            unfreeze_center=self.cfg.unfreeze_center,
            unfreeze_trace=self.cfg.unfreeze_trace,
        )
        return model

    def _base_idx_from_obs_key(self, full_ds: CenterSupervisedDataset, obs_key: str) -> int:
        for bi in full_ds.valid_indices:
            if obs_key_from_row(full_ds.labels.iloc[bi]) == obs_key:
                return int(bi)
        return int(full_ds.valid_indices[0])

    def _truth_geom_for_row(self, row) -> TruthGeometry:
        from astropy.io import fits

        blue_fits = str(self.data_root / row["blue_image"])
        if not Path(blue_fits).is_file():
            blue_fits = resolve_mixed_id_path(str(self.data_root), str(row["blue_image"]))
        nx = int(fits.getdata(blue_fits).shape[1])
        return truth_geometry_from_row(row, nx)

    @torch.no_grad()
    def _eval_sample(
        self,
        *,
        base_idx: int,
        row,
        blue_img: torch.Tensor,
        red_img: torch.Tensor,
        bg_model: Stage3SpectrumViT,
        width_px: float,
        loss_weights: Stage4LossWeights | None = None,
    ) -> dict:
        geom = self._truth_geom_for_row(row)
        inputs = prepare_inputs(blue_img, red_img, self.cfg.batch_normalize).to(self.device)
        ctx = Stage3SpectrumViT.context_from_row(row, self.device)
        b_t = bg_model.forward_bsample_fixed_width(inputs, width_px, context=ctx)
        b_list = project_bg_sample(width_px, b_t[0].detach().cpu().view(-1).tolist())
        truth_b, truth_r = load_truth_spectra(str(self.data_root), row)
        w = loss_weights or self._loss_weights_for_epoch(self.cfg.epochs - 1)
        include_sky = w.sky_line_ratio > 0.0
        loss_out = stage4_scalar_loss(
            root=str(self.data_root),
            row=row,
            geom=geom,
            width_px=width_px,
            b_sample=b_list,
            sky_spectrum_path=self.sky_spectrum_path,
            weights=w,
            include_sky_line_ratio=include_sky,
        )
        if not np.isfinite(loss_out.total):
            return {
                "idx": int(base_idx),
                "obs": obs_tag_from_row(row, base_idx),
                "spec_loss": float("nan"),
                "gal_ap_shape_loss": float("nan"),
                "gal_ap_mse": float("nan"),
                "gal_ap_bias": float("nan"),
                "gal_ap_block_residual": float("nan"),
                "gal_ap_shape": float("nan"),
                "gal_ap_sn_leak": float("nan"),
                "gal_ap_gal_amp_max": float("nan"),
                "bg_full_mse": float("nan"),
                "bg_hf_roughness": float("nan"),
                "bg_center_column_loss": float("nan"),
                "bg_band_width_penalty": float("nan"),
                "band_lo_px": float("nan"),
                "band_hi_px": float("nan"),
                "sky_line_ratio_loss": float("nan"),
                "sky_line_ratio": float("nan"),
                "bg_ap_mse": float("nan"),
                "fail": True,
                "error": "stage4_scalar_loss failed",
            }
        try:
            b_spec, b_err, r_spec, r_err = extract_spectrum_pair(
                str(self.data_root),
                row,
                geom=geom,
                width_px=width_px,
                b_sample=b_list,
            )
        except Exception as e:
            return {
                "idx": int(base_idx),
                "obs": obs_tag_from_row(row, base_idx),
                "spec_loss": float("nan"),
                "gal_ap_shape_loss": float(loss_out.gal_ap_shape_loss),
                "gal_ap_mse": float(loss_out.gal_ap_mse),
                "gal_ap_bias": float(loss_out.gal_ap_bias),
                "gal_ap_block_residual": float(loss_out.gal_ap_block_residual),
                "gal_ap_shape": float(loss_out.gal_ap_cosine),
                "gal_ap_sn_leak": float(loss_out.gal_ap_sn_leak),
                "gal_ap_gal_amp_max": float(loss_out.gal_ap_gal_amp_max),
                "bg_full_mse": float(loss_out.bg_full_mse),
                "bg_hf_roughness": float(loss_out.bg_hf_roughness),
                "bg_center_column_loss": float(loss_out.bg_center_column_loss),
                "bg_band_width_penalty": float(loss_out.bg_band_width_penalty),
                "band_lo_px": float(loss_out.band_lo_px),
                "band_hi_px": float(loss_out.band_hi_px),
                "sky_line_ratio_loss": float(loss_out.sky_line_ratio_loss),
                "sky_line_ratio": float(loss_out.sky_line_ratio),
                "bg_ap_mse": float(loss_out.gal_ap_mse),
                "fail": True,
                "error": str(e),
            }
        lb = spectrum_loss(
            torch.tensor(b_spec, dtype=torch.float32),
            torch.tensor(truth_b, dtype=torch.float32),
            torch.tensor(b_err, dtype=torch.float32),
            **self.loss_kwargs,
        )
        lr = spectrum_loss(
            torch.tensor(r_spec, dtype=torch.float32),
            torch.tensor(truth_r, dtype=torch.float32),
            torch.tensor(r_err, dtype=torch.float32),
            **self.loss_kwargs,
        )
        spec = 0.5 * (lb["total"].item() + lr["total"].item())
        out: dict = {
            "idx": int(base_idx),
            "obs": obs_tag_from_row(row, base_idx),
            "spec_loss": float(spec),
            "gal_ap_shape_loss": float(loss_out.gal_ap_shape_loss),
            "gal_ap_mse": float(loss_out.gal_ap_mse),
            "gal_ap_bias": float(loss_out.gal_ap_bias),
            "gal_ap_block_residual": float(loss_out.gal_ap_block_residual),
            "gal_ap_shape": float(loss_out.gal_ap_cosine),
            "gal_ap_sn_leak": float(loss_out.gal_ap_sn_leak),
            "gal_ap_gal_amp_max": float(loss_out.gal_ap_gal_amp_max),
            "bg_full_mse": float(loss_out.bg_full_mse),
            "bg_hf_roughness": float(loss_out.bg_hf_roughness),
            "bg_center_column_loss": float(loss_out.bg_center_column_loss),
            "bg_band_width_penalty": float(loss_out.bg_band_width_penalty),
            "band_lo_px": float(loss_out.band_lo_px),
            "band_hi_px": float(loss_out.band_hi_px),
            "sky_line_ratio_loss": float(loss_out.sky_line_ratio_loss),
            "sky_line_ratio": float(loss_out.sky_line_ratio),
            "bg_ap_mse": float(loss_out.gal_ap_mse),
            "stage4_loss": float(loss_out.total),
            "shape": 0.5 * (lb["shape"].item() + lr["shape"].item()),
            "reg": 0.5 * (lb["reg"].item() + lr["reg"].item()),
            "neg": 0.5 * (lb["neg"].item() + lr["neg"].item()),
            "b0": float(b_list[0]),
            "b1": float(b_list[1]),
            "b2": float(b_list[2]),
            "b3": float(b_list[3]),
            "b_spread": float(b_list[3] - b_list[0]),
            "fixed_width_px": float(width_px),
            "center_blue": float(geom.center_blue),
            "center_red": float(geom.center_red),
            "fail": False,
            "scenario": str(row.get("scenario", "")),
            "bg_regime": str(row.get("bg_regime", "default")),
            "_b_spec": b_spec,
            "_r_spec": r_spec,
            "_b_truth": truth_b,
            "_r_truth": truth_r,
            "_b_err": b_err,
            "_r_err": r_err,
            "_loss_parts": {
                "total": float(spec),
                "shape": 0.5 * (lb["shape"].item() + lr["shape"].item()),
                "neg": 0.5 * (lb["neg"].item() + lr["neg"].item()),
            },
            "_geom": geom,
        }
        out["frac_neg_raw"] = 0.5 * (
            float(np.mean(b_spec < 0)) + float(np.mean(r_spec < 0))
        )
        return out

    def _records_from_subset(
        self,
        subset: Subset,
        full_ds: CenterSupervisedDataset,
        bg_model: Stage3SpectrumViT,
    ) -> list[dict]:
        records = []
        for pos in range(len(subset)):
            base_idx = subset.indices[pos]
            row = full_ds.labels.iloc[base_idx]
            blue, red, _ = subset[pos]
            rec = self._eval_sample(
                base_idx=base_idx,
                row=row,
                blue_img=blue.unsqueeze(0),
                red_img=red.unsqueeze(0),
                bg_model=bg_model,
                width_px=self.cfg.fixed_width_px,
            )
            records.append(rec)
        return records

    def _write_6panel(
        self,
        rec: dict,
        row,
        blue_img: torch.Tensor,
        red_img: torch.Tensor,
        out_path: str,
    ) -> None:
        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        nx = bimg.shape[1]
        b_list = project_bg_sample(float(rec["fixed_width_px"]), [rec["b0"], rec["b1"], rec["b2"], rec["b3"]])
        plot_spectrum_6panel(
            tag=rec["obs"],
            blue_img=bimg,
            red_img=rimg,
            y_spine_b=geom.spine_blue(nx),
            y_spine_r=geom.spine_red(nx),
            center_blue=geom.center_blue,
            center_red=geom.center_red,
            width_px=rec["fixed_width_px"],
            b_sample=b_list,
            b_spec=rec["_b_spec"],
            r_spec=rec["_r_spec"],
            b_truth=rec["_b_truth"],
            r_truth=rec["_r_truth"],
            b_err=rec.get("_b_err"),
            r_err=rec.get("_r_err"),
            loss_parts=rec.get("_loss_parts", {}),
            out_path=out_path,
        )

    def _write_bg_1d(
        self,
        rec: dict,
        row,
        out_path: str,
    ) -> None:
        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        width_px = float(rec["fixed_width_px"])
        b_list = project_bg_sample(width_px, [rec["b0"], rec["b1"], rec["b2"], rec["b3"]])
        metrics = bg_ap_metrics_pair(
            blue_img=bimg,
            red_img=rimg,
            trace_blue=geom.spine_blue(bimg.shape[1]),
            trace_red=geom.spine_red(rimg.shape[1]),
            center_blue=geom.center_blue,
            center_red=geom.center_red,
            tp_blue=geom.tp_blue,
            tp_red=geom.tp_red,
            b_sample=b_list,
            width_px=width_px,
            data_root=str(self.data_root),
            row=row,
            legendre_blue=geom.legendre_blue,
            legendre_red=geom.legendre_red,
            sky_spectrum_path=self.sky_spectrum_path,
        )
        ext_b = metrics.pop("_bg_extracted_blue")
        ext_r = metrics.pop("_bg_extracted_red")
        _ = ext_b, ext_r
        plot_bg_6panel(
            tag=rec["obs"],
            blue_ext_bg=metrics.get("_ext_bg_blue", np.array([])),
            blue_bg_truth=metrics.get("_bg_truth_blue", np.array([])),
            blue_ext_gal=metrics.get("_ext_gal_blue", np.array([])),
            blue_gal_truth=metrics.get("_gal_truth_blue", np.array([])),
            blue_gal_residual=metrics.get("_gal_residual_blue", np.array([])),
            red_ext_bg=metrics.get("_ext_bg_red", np.array([])),
            red_bg_truth=metrics.get("_bg_truth_red", np.array([])),
            red_ext_gal=metrics.get("_ext_gal_red", np.array([])),
            red_gal_truth=metrics.get("_gal_truth_red", np.array([])),
            red_gal_residual=metrics.get("_gal_residual_red", np.array([])),
            out_path=out_path,
            width_px=width_px,
            gal_ap_shape_loss=metrics.get("gal_ap_shape_loss"),
            gal_ap_shape_loss_blue=metrics.get("gal_ap_shape_loss_blue"),
            gal_ap_shape_loss_red=metrics.get("gal_ap_shape_loss_red"),
            gal_ap_block_residual=metrics.get("gal_ap_block_residual"),
            gal_ap_block_residual_blue=metrics.get("gal_ap_block_residual_blue"),
            gal_ap_block_residual_red=metrics.get("gal_ap_block_residual_red"),
            gal_ap_sn_leak=metrics.get("gal_ap_sn_leak"),
            gal_ap_bias=metrics.get("gal_ap_bias"),
            gal_ap_mse=metrics.get("gal_ap_mse"),
            gal_ap_mse_blue=metrics.get("gal_ap_mse_blue"),
            gal_ap_mse_red=metrics.get("gal_ap_mse_red"),
        )

    def _write_bg_spatial_profile(self, rec: dict, row, out_path: str) -> None:
        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        width_px = float(rec["fixed_width_px"])
        b_list = project_bg_sample(width_px, [rec["b0"], rec["b1"], rec["b2"], rec["b3"]])
        trace_b = geom.spine_blue(bimg.shape[1])
        trace_r = geom.spine_red(rimg.shape[1])

        def _load_2d(col: str) -> np.ndarray | None:
            rel = row.get(col) if hasattr(row, "get") else None
            if rel is None or not str(rel).strip() or str(rel).lower() == "nan":
                return None
            try:
                return load_bg_truth_2d(str(self.data_root), str(rel))
            except (OSError, FileNotFoundError):
                return None

        def _load_gal(col: str) -> np.ndarray | None:
            rel = row.get(col) if hasattr(row, "get") else None
            if rel is None or not str(rel).strip() or str(rel).lower() == "nan":
                return None
            try:
                return load_gal_ap_truth(str(self.data_root), str(rel))
            except (OSError, FileNotFoundError):
                return None

        plot_bg_spatial_profile(
            tag=rec["obs"],
            blue_img=bimg,
            red_img=rimg,
            trace_blue=trace_b,
            trace_red=trace_r,
            tp_blue=geom.tp_blue,
            tp_red=geom.tp_red,
            b_sample=b_list,
            width_px=width_px,
            out_path=out_path,
            legendre_blue=geom.legendre_blue,
            legendre_red=geom.legendre_red,
            blue_bg_truth_2d=_load_2d("blue_bg_truth"),
            red_bg_truth_2d=_load_2d("red_bg_truth"),
            blue_gal_ap=_load_gal("blue_gal_ap_truth"),
            red_gal_ap=_load_gal("red_gal_ap_truth"),
            gal_ap_block=rec.get("gal_ap_block_residual"),
            bg_center_col_loss=rec.get("bg_center_column_loss"),
        )

    def _write_bg_center_column_diagnostic(
        self,
        rec: dict,
        row,
        out_path: str,
        *,
        epoch: int | None = None,
        worst_columns: bool = False,
    ) -> None:
        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        width_px = float(rec["fixed_width_px"])
        b_list = project_bg_sample(width_px, [rec["b0"], rec["b1"], rec["b2"], rec["b3"]])
        metrics = bg_ap_metrics_pair(
            blue_img=bimg,
            red_img=rimg,
            trace_blue=geom.spine_blue(bimg.shape[1]),
            trace_red=geom.spine_red(rimg.shape[1]),
            center_blue=geom.center_blue,
            center_red=geom.center_red,
            tp_blue=geom.tp_blue,
            tp_red=geom.tp_red,
            b_sample=b_list,
            width_px=width_px,
            data_root=str(self.data_root),
            row=row,
            legendre_blue=geom.legendre_blue,
            legendre_red=geom.legendre_red,
            sky_spectrum_path=self.sky_spectrum_path,
            center_col_block_detrend=self.cfg.center_col_block_detrend,
            center_col_detrend_spatial=self.cfg.center_col_detrend_spatial,
        )
        plot_bg_center_column_diagnostic(
            tag=rec["obs"],
            epoch=epoch,
            blue_img=bimg,
            red_img=rimg,
            trace_blue=geom.spine_blue(bimg.shape[1]),
            trace_red=geom.spine_red(rimg.shape[1]),
            tp_blue=geom.tp_blue,
            tp_red=geom.tp_red,
            b_sample=b_list,
            width_px=width_px,
            legendre_blue=geom.legendre_blue,
            legendre_red=geom.legendre_red,
            blue_fit=metrics.get("_bg_fit_2d_blue"),
            red_fit=metrics.get("_bg_fit_2d_red"),
            blue_truth=metrics.get("_bg_truth_2d_blue"),
            red_truth=metrics.get("_bg_truth_2d_red"),
            blue_detail=metrics.get("_center_col_detail_blue"),
            red_detail=metrics.get("_center_col_detail_red"),
            pair_loss=metrics.get("bg_center_column_loss"),
            blue_arm_loss=metrics.get("bg_center_column_loss_blue"),
            red_arm_loss=metrics.get("bg_center_column_loss_red"),
            weight=self.cfg.bg_center_column_weight,
            band_lo_px=metrics.get("band_lo_px"),
            band_hi_px=metrics.get("band_hi_px"),
            gal_trace_blue=metrics.get("_gal_trace_blue"),
            gal_trace_red=metrics.get("_gal_trace_red"),
            forward_blue=metrics.get("_forward_bg_blue"),
            forward_red=metrics.get("_forward_bg_red"),
            out_path=out_path,
            worst_columns=worst_columns,
        )

    def _write_sky_panel(self, rec: dict, row, out_path: str) -> None:
        from astropy.io import fits

        blue_fits = str(self.data_root / row["blue_image"])
        if not Path(blue_fits).is_file():
            blue_fits = resolve_mixed_id_path(str(self.data_root), str(row["blue_image"]))
        nx_b = int(fits.getdata(blue_fits).shape[1])
        red_fits = str(self.data_root / row["red_image"])
        if not Path(red_fits).is_file():
            red_fits = resolve_mixed_id_path(str(self.data_root), str(row["red_image"]))
        nx_r = int(fits.getdata(red_fits).shape[1])
        peaks_b = sky_line_peak_indices_blue(nx_b, self.sky_spectrum_path)
        peaks_r = sky_line_peak_indices_red(nx_r, self.sky_spectrum_path)
        plot_sky_line_residual(
            tag=rec["obs"],
            b_spec=rec["_b_spec"],
            r_spec=rec["_r_spec"],
            b_truth=rec["_b_truth"],
            r_truth=rec["_r_truth"],
            peaks_b=peaks_b,
            peaks_r=peaks_r,
            out_path=out_path,
            sky_line_ratio=rec.get("sky_line_ratio"),
            sky_line_ratio_loss=rec.get("sky_line_ratio_loss"),
        )

    def _run_diags(
        self,
        *,
        val_subset: Subset,
        holdout_subset: Subset,
        full_ds: CenterSupervisedDataset,
        bg_model: Stage3SpectrumViT,
    ) -> tuple[list[dict], list[dict]]:
        val_recs = self._records_from_subset(val_subset, full_ds, bg_model)
        hold_recs = (self._records_from_subset(holdout_subset, full_ds, bg_model)
                     if self.cfg.holdout_diags != "none" else [])
        if self.cfg.skip_diags:
            return val_recs, hold_recs
        diag_root = os.path.join(self.run_dir, "diagnostics")
        os.makedirs(diag_root, exist_ok=True)

        save_population_plots(val_recs, os.path.join(diag_root, "val"), tag="stage4_val")
        save_population_plots(hold_recs, os.path.join(diag_root, "holdout"), tag="stage4_holdout")

        val_dir = os.path.join(diag_root, "val")
        val_ok = [r for r in val_recs if not r.get("fail")]
        val_ok.sort(
            key=lambda r: r.get(
                "stage4_loss", r.get("gal_ap_shape_loss", r.get("gal_ap_mse", r.get("spec_loss", 0.0)))
            ),
            reverse=True,
        )
        for rec in val_ok[: self.cfg.diag_worst]:
            self._plot_record_6panel(rec, full_ds, os.path.join(val_dir, f"diag_{rec['obs']}"))

        rng = np.random.default_rng(self.cfg.seed)
        pool = val_ok[self.cfg.diag_worst :]
        if self.cfg.diag_random > 0 and pool:
            n_rand = min(self.cfg.diag_random, len(pool))
            for i in rng.choice(len(pool), size=n_rand, replace=False):
                rec = pool[int(i)]
                self._plot_record_6panel(rec, full_ds, os.path.join(val_dir, f"diag_{rec['obs']}_random"))

        hold_dir = os.path.join(diag_root, "holdout")
        hold_ok = [r for r in hold_recs if not r.get("fail")]
        if self.cfg.holdout_diags == "none":
            hold_ok = []
        elif self.cfg.holdout_diags == "outliers":
            hold_ok.sort(
                key=lambda r: r.get(
                    "stage4_loss", r.get("gal_ap_shape_loss", r.get("gal_ap_mse", r.get("spec_loss", 0.0)))
                ),
                reverse=True,
            )
            hold_ok = hold_ok[: max(self.cfg.diag_worst, 20)]
        elif self.cfg.max_holdout_diags > 0:
            hold_ok = hold_ok[: self.cfg.max_holdout_diags]
        for rec in hold_ok:
            self._plot_record_6panel(rec, full_ds, os.path.join(hold_dir, f"diag_{rec['obs']}"))

        return val_recs, hold_recs

    def _plot_record_6panel(
        self,
        rec: dict,
        full_ds: CenterSupervisedDataset,
        out_subdir: str,
        *,
        sky_panel: bool = False,
        epoch: int | None = None,
        center_col_worst_columns: bool = False,
    ) -> None:
        base_idx = rec["idx"]
        row = full_ds.labels.iloc[base_idx]
        pos = full_ds.valid_indices.index(base_idx)
        blue, red, _ = full_ds[pos]
        os.makedirs(out_subdir, exist_ok=True)
        self._write_6panel(
            rec,
            row,
            blue.unsqueeze(0),
            red.unsqueeze(0),
            os.path.join(out_subdir, f"{rec['obs']}_spectrum_6panel.png"),
        )
        self._write_bg_1d(rec, row, os.path.join(out_subdir, f"{rec['obs']}_bg_6panel.png"))
        self._write_bg_spatial_profile(
            rec, row, os.path.join(out_subdir, f"{rec['obs']}_bg_spatial_profile.png")
        )
        if sky_panel:
            self._write_sky_panel(
                rec,
                row,
                os.path.join(out_subdir, f"{rec['obs']}_sky_line_residual.png"),
            )
        if self.cfg.epoch_center_col_plots:
            self._write_bg_center_column_diagnostic(
                rec,
                row,
                os.path.join(out_subdir, f"{rec['obs']}_bg_center_col.png"),
                epoch=epoch,
                worst_columns=center_col_worst_columns,
            )

    def _run_epoch_diags(
        self,
        epoch: int,
        val_recs: list[dict],
        full_ds: CenterSupervisedDataset,
        anchor_indices: list[int],
    ) -> None:
        if self.cfg.skip_diags or not self.cfg.diag_each_epoch:
            return
        epoch_dir = os.path.join(self.run_dir, "diagnostics", f"epoch_{epoch + 1:03d}")
        val_ok = [r for r in val_recs if not r.get("fail")]
        save_population_plots(val_ok, epoch_dir, tag="stage4_val")

        by_idx = {int(r["idx"]): r for r in val_ok}
        for base_idx in anchor_indices:
            rec = by_idx.get(int(base_idx))
            if rec is None:
                continue
            self._plot_record_6panel(
                rec,
                full_ds,
                os.path.join(epoch_dir, "anchors", rec["obs"]),
                sky_panel=True,
                epoch=epoch + 1,
            )

        val_sorted = sorted(
            val_ok,
            key=lambda r: r.get(
                "stage4_loss", r.get("gal_ap_shape_loss", r.get("gal_ap_mse", r.get("spec_loss", 0.0)))
            ),
            reverse=True,
        )
        n_worst = max(1, self.cfg.diag_worst // 2)
        n_contam = max(1, self.cfg.diag_worst - n_worst)
        plotted: set[int] = set()
        for rec in val_sorted[:n_worst]:
            plotted.add(int(rec["idx"]))
            self._plot_record_6panel(
                rec,
                full_ds,
                os.path.join(epoch_dir, "worst", rec["obs"]),
                sky_panel=False,
                epoch=epoch + 1,
                center_col_worst_columns=True,
            )

        contam_sorted = sorted(
            val_ok,
            key=lambda r: (
                float(r["gal_ap_sn_leak"])
                if np.isfinite(r.get("gal_ap_sn_leak", float("nan")))
                else 0.0
            ),
            reverse=True,
        )
        n_contam_plotted = 0
        for rec in contam_sorted:
            leak = float(rec.get("gal_ap_sn_leak", 0.0) or 0.0)
            if not np.isfinite(leak) or leak <= 0.0:
                continue
            if int(rec["idx"]) in plotted:
                continue
            plotted.add(int(rec["idx"]))
            self._plot_record_6panel(
                rec,
                full_ds,
                os.path.join(epoch_dir, "worst_sn_contam", rec["obs"]),
                sky_panel=False,
            )
            n_contam_plotted += 1
            if n_contam_plotted >= n_contam:
                break

    def fit(self) -> Stage4RunResult:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        width_px = float(cfg.fixed_width_px)

        full_ds = self._build_full_dataset()
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]
        tough_summary = self._prepare_tough_pool(full_ds)
        full_ds = self._build_full_dataset()
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]
        tough_summary = tough_indices_for_dataset(full_ds.labels, full_ds.valid_indices)
        self.tough_summary = tough_summary

        train_loader, val_loader, full_ds, train_ds, val_ds = self._split_loaders(
            cfg.seed, tough_summary, train_epoch=0
        )
        _, _, holdout_ds = dataset_splits(full_ds, self.data_root, seed=cfg.seed, val_ratio=cfg.val_ratio)
        anchor_indices = self._select_diag_anchor_indices(val_ds, tough_summary)

        bg_model = self._init_background_model()
        init_ckpt_path = os.path.join(self.run_dir, "bsample_init.pt")
        save_checkpoint(bg_model, init_ckpt_path, root=self.data_root, config=cfg, mode="oracle-geometry-context")
        optimizer = optim.Adam([p for p in bg_model.parameters() if p.requires_grad], lr=cfg.lr)

        ckpt_path = str(stage_checkpoint(4, cfg.checkpoint))
        best_ckpt = str(stage_checkpoint(4, Path(cfg.checkpoint).stem + "_best.pt"))
        best_ckpt_bg = str(stage_checkpoint(4, Path(cfg.checkpoint).stem + "_best_bg.pt"))
        history: list[dict] = []
        best_val_ckpt_metric = float("inf")
        best_val_bg_only = float("inf")
        hist_path = os.path.join(self.run_dir, "history.json")
        curve_path = os.path.join(self.run_dir, "diagnostics", "train_val_loss_curve.png")

        curriculum_note = (
            "bg_regime curriculum 50/40/10/0 -> 10/10/50/30 -> 5/5/30/60"
            if cfg.use_bg_regime_curriculum
            else f"phase_a_tough_only={cfg.phase_a_tough_only} tough_w={cfg.tough_oversample_weight}"
        )
        n_train_est = max(1, int(len(train_ds) * (1.0 - cfg.val_ratio)))
        steps_note = (
            f"train_steps/epoch={cfg.train_steps_per_epoch or n_train_est}"
            if cfg.train_steps_per_epoch > 0
            else f"train_steps/epoch~{n_train_est}"
        )
        print(
            f"Stage 4: fixed_width={width_px} truth center+trace; train b_sample "
            f"(w_gal={cfg.bg_loss_weight} w_sky={cfg.sky_line_ratio_weight}; "
            f"gal-only epochs 1-{cfg.sky_only_after_epoch}; "
            f"w_hf={cfg.bg_hf_roughness_weight} w_center_col={cfg.bg_center_column_weight} "
            f"w_bw={cfg.bg_band_width_weight} "
            f"min_band={cfg.min_band_px:.2g}px; "
            f"{curriculum_note}; {steps_note}; "
            f"robust_shape={cfg.robust_shape_loss} delta={cfg.huber_delta_sigma:.2g})",
            flush=True,
        )
        if cfg.skip_diags:
            print("Stage 4: skip_diags=True (no PNG diagnostics)", flush=True)
        elif not cfg.diag_each_epoch:
            print(
                "Stage 4: diag_each_epoch=False (--no-diag-each-epoch); "
                "epoch anchors/worst PNGs skipped; val/holdout diags run at end",
                flush=True,
            )
        else:
            print(
                f"Stage 4: epoch diags enabled "
                f"(anchors={cfg.diag_anchor_count}, worst~{max(1, cfg.diag_worst // 2)}+"
                f"{max(1, cfg.diag_worst - max(1, cfg.diag_worst // 2))} contam) "
                f"under {self.run_dir}/diagnostics/epoch_NNN/",
                flush=True,
            )
        print(f"Stage 4: run_dir={self.run_dir}", flush=True)

        for epoch in range(cfg.epochs):
            np.random.seed(cfg.seed + epoch)
            if cfg.use_bg_regime_curriculum:
                train_loader, _, full_ds, train_ds, _ = self._split_loaders(
                    cfg.seed, tough_summary, train_epoch=epoch
                )
                mix = bg_regime_mix_for_epoch(epoch + 1, total_epochs=cfg.epochs)
                print(
                    f"  epoch {epoch + 1} train mix: "
                    + " ".join(f"{k}={mix[k]:.0%}" for k in ("easy", "soft", "default", "tough")),
                    flush=True,
                )
            loss_weights = self._loss_weights_for_epoch(epoch)
            include_sky = self._include_sky_line_ratio_for_epoch(epoch)
            bg_model.train()
            train_loss_sum = 0.0
            train_fd_sum = 0.0
            train_gal_loss = 0.0
            train_gal_block = 0.0
            train_gal_sn_leak = 0.0
            train_gal_bias = 0.0
            train_gal_mse = 0.0
            train_sky_ratio_loss = 0.0
            train_sky_ratio = 0.0
            train_bg_full = 0.0
            train_bg_hf = 0.0
            train_bg_center_col = 0.0
            train_band_pen = 0.0
            train_hf_vals: list[float] = []
            n_batches = 0
            n_skipped_bad_loss = 0
            skipped_easy_phase_a = 0
            t_epoch = time.perf_counter()
            for blue, red, targets in train_loader:
                obs_key = targets.obs_keys[0] if targets.obs_keys else ""
                base_idx = self._base_idx_from_obs_key(full_ds, obs_key)
                if (
                    not cfg.use_bg_regime_curriculum
                    and cfg.phase_a_tough_only
                    and epoch < cfg.phase_a_epochs
                    and not self._is_tough_idx(base_idx)
                ):
                    skipped_easy_phase_a += 1
                    continue
                row = full_ds.labels.iloc[base_idx]
                geom = self._truth_geom_for_row(row)
                inputs = prepare_inputs(blue, red, cfg.batch_normalize).to(self.device)
                ctx = Stage3SpectrumViT.context_from_row(row, self.device)
                b_pred = bg_model.forward_bsample_fixed_width(inputs, width_px, context=ctx)
                loss, loss_diag = finite_diff_bsample_stage4_loss(
                    b_pred,
                    root=str(self.data_root),
                    row=row,
                    geom=geom,
                    width_px=width_px,
                    sky_spectrum_path=self.sky_spectrum_path,
                    eps=cfg.fd_eps,
                    weights=loss_weights,
                    include_sky_line_ratio=include_sky,
                )
                if self._is_tough_idx(base_idx):
                    loss = loss * float(cfg.tough_loss_scale)
                scalar_loss = loss_diag.total
                gal_loss = loss_diag.gal_ap_shape_loss
                sky_rloss = loss_diag.sky_line_ratio_loss
                sky_ratio = loss_diag.sky_line_ratio
                bg_full_mse = loss_diag.bg_full_mse
                gal_mse = loss_diag.gal_ap_mse
                gal_bias = loss_diag.gal_ap_bias
                gal_block = loss_diag.gal_ap_block_residual
                gal_sn = loss_diag.gal_ap_sn_leak
                optimizer.zero_grad()
                if not loss.requires_grad:
                    continue
                loss.backward()
                optimizer.step()
                train_fd_sum += float(loss.item())
                if np.isfinite(scalar_loss):
                    train_loss_sum += float(scalar_loss)
                if np.isfinite(gal_loss):
                    train_gal_loss += float(gal_loss)
                if np.isfinite(gal_block):
                    train_gal_block += float(gal_block)
                if np.isfinite(gal_sn):
                    train_gal_sn_leak += float(gal_sn)
                if np.isfinite(gal_bias):
                    train_gal_bias += float(gal_bias)
                if np.isfinite(gal_mse):
                    train_gal_mse += float(gal_mse)
                if np.isfinite(sky_rloss):
                    train_sky_ratio_loss += float(sky_rloss)
                if np.isfinite(sky_ratio):
                    train_sky_ratio += float(sky_ratio)
                if np.isfinite(bg_full_mse):
                    train_bg_full += float(bg_full_mse)
                if np.isfinite(loss_diag.bg_hf_roughness):
                    hf_v = float(loss_diag.bg_hf_roughness)
                    train_bg_hf += hf_v
                    train_hf_vals.append(hf_v)
                if np.isfinite(loss_diag.bg_center_column_loss):
                    train_bg_center_col += float(loss_diag.bg_center_column_loss)
                if np.isfinite(loss_diag.bg_band_width_penalty):
                    train_band_pen += float(loss_diag.bg_band_width_penalty)
                n_batches += 1
                if cfg.train_log_interval > 0 and n_batches % int(cfg.train_log_interval) == 0:
                    elapsed = time.perf_counter() - t_epoch
                    print(
                        f"  train {n_batches} steps, {elapsed / 60.0:.1f} min elapsed",
                        flush=True,
                    )

            bg_model.eval()
            val_gal: list[float] = []
            val_total: list[float] = []
            val_sky_ratio_loss: list[float] = []
            val_sky_ratio: list[float] = []
            val_bg_full: list[float] = []
            val_bg_hf: list[float] = []
            val_bg_center_col: list[float] = []
            val_band_pen: list[float] = []
            val_spec: list[float] = []
            val_tough_gal: list[float] = []
            val_recs: list[dict] = []
            val_fails = 0
            with torch.no_grad():
                for blue, red, targets in val_loader:
                    obs_key = targets.obs_keys[0] if targets.obs_keys else ""
                    base_idx = self._base_idx_from_obs_key(full_ds, obs_key)
                    row = full_ds.labels.iloc[base_idx]
                    rec = self._eval_sample(
                        base_idx=base_idx,
                        row=row,
                        blue_img=blue,
                        red_img=red,
                        bg_model=bg_model,
                        width_px=width_px,
                        loss_weights=loss_weights,
                    )
                    val_recs.append(rec)
                    if rec.get("fail"):
                        val_fails += 1
                        continue
                    if np.isfinite(rec.get("gal_ap_shape_loss", float("nan"))):
                        val_gal.append(float(rec["gal_ap_shape_loss"]))
                    if np.isfinite(rec.get("stage4_loss", float("nan"))):
                        val_total.append(float(rec["stage4_loss"]))
                    if np.isfinite(rec.get("sky_line_ratio_loss", float("nan"))):
                        val_sky_ratio_loss.append(float(rec["sky_line_ratio_loss"]))
                    if np.isfinite(rec.get("sky_line_ratio", float("nan"))):
                        val_sky_ratio.append(float(rec["sky_line_ratio"]))
                    if np.isfinite(rec.get("bg_full_mse", float("nan"))):
                        val_bg_full.append(float(rec["bg_full_mse"]))
                    if np.isfinite(rec.get("bg_hf_roughness", float("nan"))):
                        val_bg_hf.append(float(rec["bg_hf_roughness"]))
                    if np.isfinite(rec.get("bg_center_column_loss", float("nan"))):
                        val_bg_center_col.append(float(rec["bg_center_column_loss"]))
                    if np.isfinite(rec.get("bg_band_width_penalty", float("nan"))):
                        val_band_pen.append(float(rec["bg_band_width_penalty"]))
                    val_spec.append(rec["spec_loss"])
                    if self._is_tough_idx(base_idx) and np.isfinite(
                        rec.get("gal_ap_shape_loss", float("nan"))
                    ):
                        val_tough_gal.append(float(rec["gal_ap_shape_loss"]))

            val_gal_mean = float(np.mean(val_gal)) if val_gal and not val_fails else float("inf")
            val_total_mean = float(np.mean(val_total)) if val_total and not val_fails else float("inf")
            sky_active = include_sky
            if sky_active and val_sky_ratio_loss:
                val_sky_ratio_loss_mean = float(np.mean(val_sky_ratio_loss))
            else:
                val_sky_ratio_loss_mean = float("nan")
            if sky_active and val_sky_ratio:
                val_sky_ratio_mean = float(np.mean(val_sky_ratio))
            else:
                val_sky_ratio_mean = float("nan")
            val_bg_full_mean = float(np.mean(val_bg_full)) if val_bg_full else float("inf")
            val_bg_hf_mean = float(np.mean(val_bg_hf)) if val_bg_hf else float("nan")
            val_bg_center_col_mean = float(np.mean(val_bg_center_col)) if val_bg_center_col else float("nan")
            val_band_pen_mean = float(np.mean(val_band_pen)) if val_band_pen else float("nan")
            val_spec_mean = float(np.mean(val_spec)) if val_spec else float("inf")
            val_tough_gal_mean = float(np.mean(val_tough_gal)) if val_tough_gal else val_gal_mean
            val_band_lo_std = float(np.std([float(r["band_lo_px"]) for r in val_recs if not r.get("fail") and np.isfinite(r.get("band_lo_px", float("nan")))])) if val_recs else float("nan")
            val_band_hi_std = float(np.std([float(r["band_hi_px"]) for r in val_recs if not r.get("fail") and np.isfinite(r.get("band_hi_px", float("nan")))])) if val_recs else float("nan")
            val_ok = [r for r in val_recs if not r.get("fail")]
            val_b0_std = float(np.std([float(r["b0"]) for r in val_ok])) if val_ok else float("nan")
            val_b_spread_std = float(np.std([float(r["b_spread"]) for r in val_ok])) if val_ok else float("nan")
            regime_stats = pooled_metrics_by_regime(val_recs, full_ds.labels)
            ckpt_metric = self._ckpt_metric(val_total_mean)
            n_train = max(n_batches, 1)
            row_hist = {
                "epoch": float(epoch + 1),
                "train_loss": train_loss_sum / n_train,
                "train_fd": train_fd_sum / n_train,
                "train_gal_ap_shape_loss": train_gal_loss / n_train,
                "train_gal_ap_block_residual": train_gal_block / n_train,
                "train_gal_ap_sn_leak": train_gal_sn_leak / n_train,
                "train_gal_ap_bias": train_gal_bias / n_train,
                "train_gal_ap_mse": train_gal_mse / n_train,
                "train_sky_line_ratio_loss": (
                    train_sky_ratio_loss / n_train if sky_active else float("nan")
                ),
                "train_sky_line_ratio": (
                    train_sky_ratio / n_train if sky_active else float("nan")
                ),
                "train_bg_full_mse": train_bg_full / n_train,
                "train_bg_hf_roughness": (
                    float(np.median(train_hf_vals)) if train_hf_vals else train_bg_hf / n_train
                ),
                "train_bg_hf_roughness_mean": train_bg_hf / n_train,
                "train_bg_center_column_loss": train_bg_center_col / n_train,
                "train_skip_bad_loss": float(n_skipped_bad_loss),
                "train_bg_band_width_penalty": train_band_pen / n_train,
                "val_gal_ap_shape_loss": val_gal_mean,
                "val_stage4_loss": val_total_mean,
                "val_gal_ap_mse": float(
                    np.mean(
                        [
                            float(r["gal_ap_mse"])
                            for r in val_recs
                            if not r.get("fail") and np.isfinite(r.get("gal_ap_mse", float("nan")))
                        ]
                    )
                )
                if any(
                    not r.get("fail") and np.isfinite(r.get("gal_ap_mse", float("nan")))
                    for r in val_recs
                )
                else float("inf"),
                "val_sky_line_ratio_loss": val_sky_ratio_loss_mean,
                "val_sky_line_ratio": val_sky_ratio_mean,
                "val_bg_full_mse": val_bg_full_mean,
                "val_bg_hf_roughness": val_bg_hf_mean,
                "val_bg_center_column_loss": val_bg_center_col_mean,
                "val_bg_band_width_penalty": val_band_pen_mean,
                "val_spec": val_spec_mean,
                "val_gal_ap_shape_loss_tough": val_tough_gal_mean,
                "val_ckpt_metric": ckpt_metric,
                "val_fail": float(val_fails),
                "val_b0_std": val_b0_std,
                "val_b_spread_std": val_b_spread_std,
                "n_val": float(len(val_gal)),
            }
            for regime, stats in regime_stats.items():
                row_hist[f"val_{regime}_gal"] = stats.get("gal_ap_shape_loss", float("nan"))
                row_hist[f"val_{regime}_bg_hf"] = stats.get("bg_hf_roughness", float("nan"))
                row_hist[f"val_{regime}_band_lo"] = stats.get("band_lo_px", float("nan"))
                row_hist[f"val_{regime}_n"] = stats.get("n", 0.0)
            history.append(row_hist)
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)
            save_history_curve(history, curve_path)
            self._run_epoch_diags(epoch, val_recs, full_ds, anchor_indices)
            print(
                f"epoch {epoch + 1}/{cfg.epochs} loss={row_hist['train_loss']:.4f} "
                f"fd={row_hist['train_fd']:.4f} "
                f"gal_loss={row_hist['train_gal_ap_shape_loss']:.4f} "
                f"gal_block={row_hist['train_gal_ap_block_residual']:.4f} "
                f"gal_sn={row_hist['train_gal_ap_sn_leak']:.4f} "
                f"gal_bias={row_hist['train_gal_ap_bias']:.2f} "
                f"gal_mse={row_hist['train_gal_ap_mse']:.4f} "
                f"bg_hf={row_hist['train_bg_hf_roughness']:.4f} "
                f"bg_center_col={row_hist['train_bg_center_column_loss']:.4f} "
                f"band_pen={row_hist['train_bg_band_width_penalty']:.4f} "
                f"sky_r={self._fmt_epoch_metric(row_hist['train_sky_line_ratio'], active=sky_active)} "
                f"sky_loss={self._fmt_epoch_metric(row_hist['train_sky_line_ratio_loss'], active=sky_active)} "
                f"val_gal_loss={row_hist['val_gal_ap_shape_loss']:.4f} "
                f"val_total={row_hist['val_stage4_loss']:.4f} "
                f"val_gal_mse={row_hist['val_gal_ap_mse']:.4f} "
                f"val_sky_r={self._fmt_epoch_metric(row_hist['val_sky_line_ratio'], active=sky_active)} "
                f"val_sky_loss={self._fmt_epoch_metric(row_hist['val_sky_line_ratio_loss'], active=sky_active)} "
                f"val_bg_full={row_hist['val_bg_full_mse']:.4f} "
                f"val_bg_center_col={row_hist['val_bg_center_column_loss']:.4f} "
                f"val_spec={row_hist['val_spec']:.4f} "
                f"val_band_lo_std={val_band_lo_std:.3f} val_band_hi_std={val_band_hi_std:.3f} "
                f"val_b0_std={val_b0_std:.3f} val_b_spread_std={val_b_spread_std:.3f} "
                f"skipA={skipped_easy_phase_a} skipBad={int(row_hist.get('train_skip_bad_loss', 0))} "
                f"fail={val_fails}",
                flush=True,
            )
            if ckpt_metric < best_val_ckpt_metric:
                best_val_ckpt_metric = ckpt_metric
                save_checkpoint(bg_model, best_ckpt, root=self.data_root, config=cfg, mode="oracle-geometry-context")
            if val_gal_mean < best_val_bg_only:
                best_val_bg_only = val_gal_mean
                save_checkpoint(bg_model, best_ckpt_bg, root=self.data_root, config=cfg, mode="oracle-geometry-context")

        save_checkpoint(bg_model, ckpt_path, root=self.data_root, config=cfg, mode="oracle-geometry-context")
        if os.path.isfile(best_ckpt):
            load_checkpoint(bg_model, best_ckpt, self.device, root=self.data_root)

        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)
        save_history_curve(history, curve_path)

        bg_model.eval()
        val_recs, hold_recs = self._run_diags(
            val_subset=val_ds,
            holdout_subset=holdout_ds,
            full_ds=full_ds,
            bg_model=bg_model,
        )
        final_val = _pooled_stats([r for r in val_recs if not r.get("fail")])
        final_val.update(n_requested=len(val_recs), n_failed=sum(bool(r.get("fail")) for r in val_recs))

        report_path = str(Path(self.run_dir) / "stage4_report.json")
        with open(report_path, "w") as f:
            json.dump(
                {
                    "val": final_val,
                    "holdout": {**_pooled_stats([r for r in hold_recs if not r.get("fail")]),
                                "n_requested": len(hold_recs),
                                "n_failed": sum(bool(r.get("fail")) for r in hold_recs),
                                "opened": cfg.holdout_diags != "none"},
                    "final_val": final_val,
                    "tough_pool": {
                        "n_tough": tough_summary.n_tough,
                        "n_total": tough_summary.n_total,
                    },
                    "fixed_width_px": cfg.fixed_width_px,
                    "checkpoint": str(stage_checkpoint(4, cfg.checkpoint)),
                    "checkpoint_best_gal": best_ckpt_bg,
                    "best_val_ckpt_metric": best_val_ckpt_metric,
                    "best_val_bg_only": best_val_bg_only,
                },
                f,
                indent=2,
            )

        return Stage4RunResult(
            best_val_bg_ap=best_val_ckpt_metric,
            final_val=final_val,
            history=history,
            run_dir=self.run_dir,
            checkpoint_path=ckpt_path,
        )


def _pooled_stats(records: list[dict]) -> dict:
    if not records:
        return {"n": 0}
    bg = np.asarray(
        [r.get("gal_ap_shape_loss", r.get("gal_ap_mse", float("nan"))) for r in records],
        dtype=np.float64,
    )
    bg_f = bg[np.isfinite(bg)]
    sl = np.asarray([r.get("spec_loss", float("nan")) for r in records], dtype=np.float64)
    sl_f = sl[np.isfinite(sl)]
    return {
        "n": int(bg_f.size),
        "gal_ap_median": float(np.median(bg_f)) if bg_f.size else 0.0,
        "gal_ap_mean": float(np.mean(bg_f)) if bg_f.size else 0.0,
        "bg_ap_median": float(np.median(bg_f)) if bg_f.size else 0.0,
        "bg_ap_mean": float(np.mean(bg_f)) if bg_f.size else 0.0,
        "spec_median": float(np.median(sl_f)) if sl_f.size else 0.0,
        "spec_mean": float(np.mean(sl_f)) if sl_f.size else 0.0,
    }
