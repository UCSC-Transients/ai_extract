"""Stage 5 — truth center/trace, frozen b_sample, train ap_low/ap_high on SN spectrum loss."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ai_extract.training.checkpoints import load_checkpoint, save_checkpoint
from ai_extract.training.provenance import dataset_splits, dataset_identity
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from ai_extract.models.checkpoint_bridge import load_stage3_init
from ai_extract.models.stage3_spectrum_model import Stage3SpectrumViT
from ai_extract.training.paths import (
    artificial_data_root,
    ensure_layout,
    resolve_checkpoint,
    stage_checkpoint,
    stage_run_dir,
)
from ai_extract.training.per_sample_trace_search import obs_key_from_row
from ai_extract.training.stage1_trainer import (
    CenterSupervisedDataset,
    collate_extraction_batch,
    pick_device,
    prepare_inputs,
)
from ai_extract.training.bg_sample_constraints import project_bg_sample
from ai_extract.training.stage4_extraction import load_truth_spectra
from ai_extract.training.stage5_extraction import extract_spectrum_pair_stage5, seeing_pix_from_row
from ai_extract.training.stage5_loss import (
    Stage5LossWeights,
    finite_diff_aperture_stage5_loss,
    stage5_scalar_loss,
)
from ai_extract.training.stage4_spectrum_plots import (
    obs_tag_from_row,
    plot_bg_6panel,
    plot_bg_spatial_profile,
    plot_spectrum_6panel,
    save_history_curve,
    save_population_plots,
)
from ai_extract.training.truth_geometry import TruthGeometry, truth_geometry_from_row


def init_stage5_aperture_heads(model: Stage3SpectrumViT, *, half_width_px: float = 2.0) -> None:
    """Bias-init ap_low/ap_high near ``half_width_px`` (default: half of 1 px Stage 4 width)."""
    span = model.ap_edge_max - model.ap_edge_min
    target = (float(half_width_px) - model.ap_edge_min) / span
    target = float(np.clip(target, 1e-4, 1.0 - 1e-4))
    logit = float(np.log(target / (1.0 - target)))
    with torch.no_grad():
        model.ap_low_head.weight.zero_()
        model.ap_high_head.weight.zero_()
        model.ap_low_head.bias.fill_(logit)
        model.ap_high_head.bias.fill_(logit)


def set_stage5_trainable(model: Stage3SpectrumViT) -> None:
    """Train aperture heads only; backbone, center, trace, bsample frozen."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.ap_low_head.parameters():
        p.requires_grad = True
    for p in model.ap_high_head.parameters():
        p.requires_grad = True


@dataclass
class Stage5Config:
    oracle_training: bool = False
    root: str = ""
    csv: str = "input_params.csv"
    labels_csv: str = "spectra/labels.csv"
    epochs: int = 15
    batch_size: int = 1
    val_ratio: float = 0.2
    lr: float = 1e-4
    seed: int = 42
    device: str = "auto"
    max_samples: int = 0
    batch_normalize: bool = False
    init_checkpoint: str = "stage4_bsample_best_bg.pt"
    checkpoint: str = "stage5_aperture.pt"
    bsample_width_px: float = 1.0
    ap_init_half_px: float = 2.0
    fd_eps: float = 0.1
    sky_spectrum_path: str = ""
    shape_weight: float = 1.0
    flux_weight: float = 0.25
    robust_shape_loss: bool = False
    huber_delta_sigma: float = 3.0
    skip_diags: bool = False
    diag_each_epoch: bool = True
    diag_worst: int = 8
    diag_random: int = 4
    diag_anchor_count: int = 8


@dataclass
class Stage5RunResult:
    best_val_loss: float
    final_val: dict[str, float]
    run_dir: str = ""
    checkpoint_path: str = ""


class Stage5Trainer:
    def __init__(self, cfg: Stage5Config):
        self.cfg = cfg
        if not cfg.oracle_training:
            raise ValueError("This stage is an oracle-only synthetic experiment; pass oracle_training=True explicitly")
        if cfg.batch_size != 1:
            raise ValueError("This stage supports batch_size=1 only")
        ensure_layout()
        self.data_root = Path(cfg.root) if cfg.root else artificial_data_root()
        self.device = pick_device(cfg.device)
        pkg_root = Path(__file__).resolve().parents[1]
        self.sky_spectrum_path = cfg.sky_spectrum_path or str(pkg_root / "licksky.txt")
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        self.run_dir = str(stage_run_dir(5, ts))
        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "config.json"), "w") as f:
            json.dump(
                {
                    **asdict(cfg),
                    "data_root": str(self.data_root),
                    "trainable": ["ap_low_head", "ap_high_head"],
                    "frozen": ["center", "trace", "bsample", "backbone"],
                    "geometry": "truth_labels",
                    "extraction": "horne",
                    "robust_shape_loss": cfg.robust_shape_loss,
                    "huber_delta_sigma": cfg.huber_delta_sigma,
                },
                f,
                indent=2,
            )

    def _labels_path(self) -> str:
        return str(self.data_root / self.cfg.labels_csv)

    def _csv_path(self) -> str:
        return str(self.data_root / self.cfg.csv)

    def _build_dataset(self) -> CenterSupervisedDataset:
        ds = CenterSupervisedDataset(
            self._csv_path(),
            str(self.data_root),
            labels_csv=self._labels_path(),
        )
        lab = pd.read_csv(self._labels_path())
        for col in (
            "blue_truth",
            "red_truth",
            "blue_gal_ap_truth",
            "red_gal_ap_truth",
            "center_b",
            "center_r",
            "seeing_arcsec",
        ):
            if col in lab.columns and col not in ds.labels.columns:
                ds.labels = ds.labels.merge(
                    lab[["blue_image", "red_image", col]],
                    on=["blue_image", "red_image"],
                    how="left",
                )
        return ds

    def _truth_geom_for_row(self, row) -> TruthGeometry:
        from astropy.io import fits

        from ai_extract.training.stage4_extraction import resolve_mixed_id_path

        blue_fits = str(self.data_root / row["blue_image"])
        if not Path(blue_fits).is_file():
            blue_fits = resolve_mixed_id_path(str(self.data_root), str(row["blue_image"]))
        nx = int(fits.getdata(blue_fits).shape[1])
        return truth_geometry_from_row(row, nx)

    def _resolve_stage4_init_checkpoint(self) -> Path:
        """Prefer ``stage4_bsample_best_bg.pt``; honor explicit ``init_checkpoint`` when found."""
        path = resolve_checkpoint(4, self.cfg.init_checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f"Stage 5 requires its declared Stage 4 checkpoint: {path}")
        return path.resolve()

    def _init_model(self) -> Stage3SpectrumViT:
        model = Stage3SpectrumViT().to(self.device)
        p = self._resolve_stage4_init_checkpoint()
        load_stage3_init(model, p, self.device)
        print(f"Stage 5 init from {p}", flush=True)
        set_stage5_trainable(model)
        init_stage5_aperture_heads(model, half_width_px=self.cfg.ap_init_half_px)
        return model

    @staticmethod
    def _base_idx_from_obs_key(full_ds: CenterSupervisedDataset, obs_key: str) -> int:
        for bi in full_ds.valid_indices:
            if obs_key_from_row(full_ds.labels.iloc[bi]) == obs_key:
                return int(bi)
        return int(full_ds.valid_indices[0])

    def _raw_bsample(self, model: Stage3SpectrumViT, row, inputs: torch.Tensor) -> list[float]:
        ctx = Stage3SpectrumViT.context_from_row(row, self.device)
        with torch.no_grad():
            b = model.forward_bsample_fixed_width(inputs, self.cfg.bsample_width_px, context=ctx)
        return b[0].cpu().view(-1).tolist()

    @staticmethod
    def _project_bsample(ap_low_px: float, ap_high_px: float, b_raw: list[float]) -> list[float]:
        al, ah = float(ap_low_px), float(ap_high_px)
        return project_bg_sample(al + ah, [float(x) for x in b_raw], ap_low_px=al, ap_high_px=ah)

    def _eval_sample(
        self,
        *,
        base_idx: int,
        row,
        blue_img: torch.Tensor,
        red_img: torch.Tensor,
        model: Stage3SpectrumViT,
        weights: Stage5LossWeights,
    ) -> dict:
        geom = self._truth_geom_for_row(row)
        inputs = prepare_inputs(blue_img, red_img, self.cfg.batch_normalize).to(self.device)
        ap_low, ap_high = model.forward_aperture_fixed_bsample(
            inputs, self.cfg.bsample_width_px, context=Stage3SpectrumViT.context_from_row(row, self.device)
        )
        al = float(ap_low[0].detach().cpu().item())
        ah = float(ap_high[0].detach().cpu().item())
        b_raw = self._raw_bsample(model, row, inputs)
        b_list = self._project_bsample(al, ah, b_raw)
        total, l_shape, l_flux, flux_ratio, flux_skipped = stage5_scalar_loss(
            root=str(self.data_root),
            row=row,
            geom=geom,
            ap_low_px=al,
            ap_high_px=ah,
            b_sample=b_raw,
            sky_spectrum_path=self.sky_spectrum_path,
            weights=weights,
        )
        out: dict = {
            "idx": int(base_idx),
            "obs": obs_tag_from_row(row, base_idx),
            "stage5_loss": float(total),
            "L_shape": float(l_shape),
            "L_flux": float(l_flux),
            "flux_ratio": float(flux_ratio) if np.isfinite(flux_ratio) else float("nan"),
            "flux_skipped": bool(flux_skipped),
            "ap_low": al,
            "ap_high": ah,
            "b_sample": b_list,
            "fail": bool(flux_skipped) or not np.isfinite(total) or not np.isfinite(l_shape),
        }
        if out["fail"]:
            return out
        try:
            truth_b, truth_r = load_truth_spectra(str(self.data_root), row)
            b_spec, b_err, r_spec, r_err = extract_spectrum_pair_stage5(
                str(self.data_root),
                row,
                geom=geom,
                ap_low_px=al,
                ap_high_px=ah,
                b_sample=b_raw,
                seeing_fwhm_pix=seeing_pix_from_row(row),
            )
            out["_b_spec"] = b_spec
            out["_r_spec"] = r_spec
            out["_b_truth"] = truth_b
            out["_r_truth"] = truth_r
            out["_geom"] = geom
            out["_b_err"] = b_err
            out["_r_err"] = r_err
        except Exception as e:
            out["fail"] = True
            out["error"] = str(e)
        return out

    def _select_diag_anchor_indices(self, val_ds: Subset) -> list[int]:
        val_indices = [int(val_ds.indices[i]) for i in range(len(val_ds))]
        n = min(self.cfg.diag_anchor_count, len(val_indices))
        if n <= 0:
            return []
        rng = np.random.default_rng(self.cfg.seed)
        pick = rng.choice(len(val_indices), size=n, replace=False)
        return [int(val_indices[int(i)]) for i in pick]

    def _write_spatial_profile(self, rec: dict, row, out_path: str) -> None:
        from ai_extract.training.galaxy_aperture import load_bg_truth_2d, load_gal_ap_truth
        from ai_extract.training.stage4_extraction import load_arm_fits_2d

        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        al, ah = float(rec["ap_low"]), float(rec["ap_high"])
        b_list = project_bg_sample(
            al + ah,
            list(rec.get("b_sample", [-25.0, -10.0, 10.0, 25.0])),
            ap_low_px=al,
            ap_high_px=ah,
        )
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
            width_px=al + ah,
            out_path=out_path,
            legendre_blue=geom.legendre_blue,
            legendre_red=geom.legendre_red,
            blue_bg_truth_2d=_load_2d("blue_truth"),
            red_bg_truth_2d=_load_2d("red_truth"),
            blue_gal_ap=_load_gal("blue_gal_ap_truth"),
            red_gal_ap=_load_gal("red_gal_ap_truth"),
            gal_ap_block=rec.get("L_shape"),
            ap_low_px=al,
            ap_high_px=ah,
        )

    def _write_bg_6panel(self, rec: dict, row, out_path: str) -> None:
        from ai_extract.training.bg_aperture_metrics import bg_ap_metrics_pair
        from ai_extract.training.stage4_extraction import load_arm_fits_2d

        geom: TruthGeometry = rec["_geom"]
        bimg = load_arm_fits_2d(str(self.data_root), row, "blue", column_skysub=False)
        rimg = load_arm_fits_2d(str(self.data_root), row, "red", column_skysub=False)
        al, ah = float(rec["ap_low"]), float(rec["ap_high"])
        width_px = al + ah
        b_list = project_bg_sample(
            width_px,
            list(rec.get("b_sample", [-25.0, -10.0, 10.0, 25.0])),
            ap_low_px=al,
            ap_high_px=ah,
        )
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
            ap_low_px=al,
            ap_high_px=ah,
        )
        metrics.pop("_bg_extracted_blue", None)
        metrics.pop("_bg_extracted_red", None)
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

    def _plot_record(
        self,
        rec: dict,
        full_ds: CenterSupervisedDataset,
        out_subdir: str,
    ) -> None:
        if "_b_spec" not in rec:
            return
        from ai_extract.training.stage4_extraction import load_arm_fits_2d

        row = full_ds.labels.iloc[rec["idx"]]
        geom = rec["_geom"]
        os.makedirs(out_subdir, exist_ok=True)
        nx = load_arm_fits_2d(str(self.data_root), row, "blue").shape[1]
        plot_spectrum_6panel(
            tag=rec["obs"],
            blue_img=load_arm_fits_2d(str(self.data_root), row, "blue"),
            red_img=load_arm_fits_2d(str(self.data_root), row, "red"),
            y_spine_b=geom.spine_blue(nx),
            y_spine_r=geom.spine_red(nx),
            center_blue=geom.center_blue,
            center_red=geom.center_red,
            width_px=rec["ap_low"] + rec["ap_high"],
            b_sample=rec.get("b_sample", [-25.0, -10.0, 10.0, 25.0]),
            b_spec=rec["_b_spec"],
            r_spec=rec["_r_spec"],
            b_truth=rec["_b_truth"],
            r_truth=rec["_r_truth"],
            b_err=rec.get("_b_err"),
            r_err=rec.get("_r_err"),
            loss_parts={
                "total": rec["stage5_loss"],
                "shape": rec["L_shape"],
                "flux": rec["L_flux"],
                "flux_ratio": rec.get("flux_ratio"),
            },
            out_path=os.path.join(out_subdir, f"{rec['obs']}_spectrum_6panel.png"),
        )
        self._write_bg_6panel(rec, row, os.path.join(out_subdir, f"{rec['obs']}_bg_6panel.png"))
        self._write_spatial_profile(
            rec, row, os.path.join(out_subdir, f"{rec['obs']}_bg_spatial_profile.png")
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
        save_population_plots(val_ok, epoch_dir, tag="stage5_val")

        by_idx = {int(r["idx"]): r for r in val_ok}
        for base_idx in anchor_indices:
            rec = by_idx.get(int(base_idx))
            if rec is None:
                continue
            self._plot_record(rec, full_ds, os.path.join(epoch_dir, "anchors", rec["obs"]))

        val_sorted = sorted(val_ok, key=lambda r: r.get("stage5_loss", 0.0), reverse=True)
        plotted: set[int] = set()
        for rec in val_sorted[: max(1, self.cfg.diag_worst)]:
            plotted.add(int(rec["idx"]))
            self._plot_record(rec, full_ds, os.path.join(epoch_dir, "worst", rec["obs"]))

        pool = [r for r in val_ok if int(r["idx"]) not in plotted]
        if self.cfg.diag_random > 0 and pool:
            rng = np.random.default_rng(self.cfg.seed + epoch)
            n_rand = min(self.cfg.diag_random, len(pool))
            for i in rng.choice(len(pool), size=n_rand, replace=False):
                rec = pool[int(i)]
                self._plot_record(rec, full_ds, os.path.join(epoch_dir, "random", rec["obs"]))

    def fit(self) -> Stage5RunResult:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        weights = Stage5LossWeights(
            shape=cfg.shape_weight,
            flux=cfg.flux_weight,
            robust_shape=cfg.robust_shape_loss,
            huber_delta_sigma=cfg.huber_delta_sigma,
        )

        full_ds = self._build_dataset()
        if cfg.max_samples > 0:
            full_ds.valid_indices = full_ds.valid_indices[: cfg.max_samples]
        train_ds, val_ds, _ = dataset_splits(full_ds, self.data_root, seed=cfg.seed, val_ratio=cfg.val_ratio)
        kw = {"batch_size": cfg.batch_size, "collate_fn": collate_extraction_batch}
        train_loader = DataLoader(train_ds, shuffle=True, **kw)
        val_loader = DataLoader(val_ds, shuffle=False, **kw)
        anchor_indices = (
            self._select_diag_anchor_indices(val_ds) if isinstance(val_ds, Subset) else []
        )

        model = self._init_model()
        optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
        ckpt_path = str(stage_checkpoint(5, cfg.checkpoint))
        best_ckpt = str(stage_checkpoint(5, Path(cfg.checkpoint).stem + "_best.pt"))
        best_val_objective = float("inf")
        history: list[dict] = []
        hist_path = os.path.join(self.run_dir, "history.json")
        curve_path = os.path.join(self.run_dir, "diagnostics", "train_val_loss_curve.png")

        print(
            f"Stage 5: frozen b_sample (width={cfg.bsample_width_px}), train ap_low/ap_high "
            f"(w_shape={cfg.shape_weight} w_flux={cfg.flux_weight}; "
            f"invalid measurements counted as failures; "
            f"robust_shape={cfg.robust_shape_loss} delta={cfg.huber_delta_sigma:.2g})",
            flush=True,
        )

        for epoch in range(cfg.epochs):
            model.train()
            train_loss = 0.0
            train_shape = 0.0
            n_batches = 0
            n_skipped_flux = 0
            for blue, red, targets in train_loader:
                obs_key = targets.obs_keys[0] if targets.obs_keys else ""
                base_idx = self._base_idx_from_obs_key(full_ds, obs_key)
                row = full_ds.labels.iloc[base_idx]
                geom = self._truth_geom_for_row(row)
                inputs = prepare_inputs(blue, red, cfg.batch_normalize).to(self.device)
                ap_low, ap_high = model.forward_aperture_fixed_bsample(
                    inputs,
                    cfg.bsample_width_px,
                    context=Stage3SpectrumViT.context_from_row(row, self.device),
                )
                al = float(ap_low[0].detach().cpu())
                ah = float(ap_high[0].detach().cpu())
                b_raw = self._raw_bsample(model, row, inputs)
                _, l_shape_pre, _, _, flux_skipped = stage5_scalar_loss(
                    root=str(self.data_root),
                    row=row,
                    geom=geom,
                    ap_low_px=al,
                    ap_high_px=ah,
                    b_sample=b_raw,
                    sky_spectrum_path=self.sky_spectrum_path,
                    weights=weights,
                )
                if flux_skipped or not np.isfinite(l_shape_pre):
                    n_skipped_flux += 1
                    continue
                loss = finite_diff_aperture_stage5_loss(
                    ap_low[0],
                    ap_high[0],
                    root=str(self.data_root),
                    row=row,
                    geom=geom,
                    b_sample=b_raw,
                    sky_spectrum_path=self.sky_spectrum_path,
                    eps=cfg.fd_eps,
                    weights=weights,
                    fd_metric="total",
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scalar, l_shape, _, _, _ = stage5_scalar_loss(
                    root=str(self.data_root),
                    row=row,
                    geom=geom,
                    ap_low_px=al,
                    ap_high_px=ah,
                    b_sample=b_raw,
                    sky_spectrum_path=self.sky_spectrum_path,
                    weights=weights,
                )
                if np.isfinite(scalar):
                    train_loss += scalar
                if np.isfinite(l_shape):
                    train_shape += l_shape
                n_batches += 1

            if n_skipped_flux:
                print(
                    f"  epoch {epoch + 1}: skipped {n_skipped_flux} train samples "
                    f"(unusable extraction/reference measurement)",
                    flush=True,
                )

            model.eval()
            val_losses: list[float] = []
            val_shapes: list[float] = []
            val_fluxes: list[float] = []
            val_flux_ratios: list[float] = []
            val_ap_low: list[float] = []
            val_ap_high: list[float] = []
            val_recs: list[dict] = []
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
                        model=model,
                        weights=weights,
                    )
                    val_recs.append(rec)
                    if np.isfinite(rec.get("stage5_loss", float("nan"))):
                        val_losses.append(float(rec["stage5_loss"]))
                    if np.isfinite(rec.get("L_shape", float("nan"))):
                        val_shapes.append(float(rec["L_shape"]))
                    if np.isfinite(rec.get("L_flux", float("nan"))):
                        val_fluxes.append(float(rec["L_flux"]))
                    if not rec.get("flux_skipped") and np.isfinite(
                        rec.get("flux_ratio", float("nan"))
                    ):
                        val_flux_ratios.append(float(rec["flux_ratio"]))
                    if np.isfinite(rec.get("ap_low", float("nan"))):
                        val_ap_low.append(float(rec["ap_low"]))
                    if np.isfinite(rec.get("ap_high", float("nan"))):
                        val_ap_high.append(float(rec["ap_high"]))

            val_failed = sum(bool(r.get("fail")) or bool(r.get("flux_skipped")) for r in val_recs)
            val_mean = float(np.mean(val_losses)) if val_losses and not val_failed else float("inf")
            if n_batches == 0:
                raise RuntimeError("No usable Stage 5 training measurements; no successful training result")
            val_shape_mean = float(np.mean(val_shapes)) if val_shapes else float("nan")
            train_mean = train_loss / max(n_batches, 1)
            train_shape_mean = train_shape / max(n_batches, 1)
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_mean,
                    "train_L_shape": train_shape_mean,
                    "val_loss": val_mean,
                    "val_failed": val_failed,
                    "val_requested": len(val_recs),
                    "train_failed": n_skipped_flux,
                    "train_requested": n_batches + n_skipped_flux,
                    "val_L_shape": val_shape_mean,
                    "val_L_flux": float(np.mean(val_fluxes)) if val_fluxes else float("nan"),
                    "val_flux_ratio": float(np.mean(val_flux_ratios)) if val_flux_ratios else float("nan"),
                    "val_ap_low": float(np.mean(val_ap_low)) if val_ap_low else float("nan"),
                    "val_ap_high": float(np.mean(val_ap_high)) if val_ap_high else float("nan"),
                }
            )
            with open(hist_path, "w") as f:
                json.dump(history, f, indent=2)
            os.makedirs(os.path.dirname(curve_path), exist_ok=True)
            save_history_curve(history, curve_path)

            fr_s = (
                f" flux_ratio={history[-1]['val_flux_ratio']:.4f}"
                if np.isfinite(history[-1]["val_flux_ratio"])
                else ""
            )
            print(
                f"epoch {epoch + 1}/{cfg.epochs} "
                f"train={train_mean:.4f} val={val_mean:.4f} "
                f"L_shape train={train_shape_mean:.4f} val={val_shape_mean:.4f} "
                f"ap_low={history[-1]['val_ap_low']:.3f} ap_high={history[-1]['val_ap_high']:.3f}"
                f"{fr_s}",
                flush=True,
            )

            if np.isfinite(val_mean) and val_mean < best_val_objective:
                best_val_objective = val_mean
                save_checkpoint(model, best_ckpt, root=self.data_root, config=cfg, mode="oracle-geometry-context")

            self._run_epoch_diags(epoch, val_recs, full_ds, anchor_indices)

        save_checkpoint(model, ckpt_path, root=self.data_root, config=cfg, mode="oracle-geometry-context")
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)
        save_history_curve(history, curve_path)

        return Stage5RunResult(
            best_val_loss=best_val_objective,
            final_val=history[-1] if history else {},
            run_dir=self.run_dir,
            checkpoint_path=ckpt_path,
        )
