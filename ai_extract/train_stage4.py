"""
Stage 4 — truth center+trace, fixed width, train ``b_sample`` (gal_ap MSE + sky-line RMS ratio).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.training.paths import artificial_data_root, ensure_layout
from ai_extract.training.stage4_trainer import Stage4Config, Stage4Trainer


def main() -> None:
    ensure_layout()
    p = argparse.ArgumentParser(
        description="Stage 4 oracle experiment: train background sampling on synthetic component truth"
    )
    p.add_argument("--root", default="")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--holdout-seed", type=int, default=12345)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument(
        "--train-steps-per-epoch",
        type=int,
        default=0,
        help="cap weighted train samples per epoch (0 = full train split; use ~400-600 for faster epochs)",
    )
    p.add_argument(
        "--train-log-interval",
        type=int,
        default=50,
        help="print train progress every N steps (0 = off)",
    )
    p.add_argument(
        "--init-background",
        default="",
        help="strict initialization checkpoint (default: current Stage 3 checkpoint)",
    )
    p.add_argument(
        "--unfreeze-center",
        action="store_true",
        help="unsupported for background-only training; rejected",
    )
    p.add_argument(
        "--unfreeze-trace",
        action="store_true",
        help="unsupported for background-only training; rejected",
    )
    p.add_argument("--checkpoint", default="stage4_bsample.pt")
    p.add_argument("--fixed-width-px", type=float, default=1.0)
    p.add_argument("--fd-eps", type=float, default=0.5)
    p.add_argument("--sky-spectrum-path", default="", help="night-sky template for line peaks (default: licksky.txt)")
    p.add_argument(
        "--bg-loss-weight",
        type=float,
        default=1.0,
        help="weight on galaxy-aperture shape loss (continuum shape + bias; after sky subtract)",
    )
    p.add_argument("--gal-ap-loss-weight", type=float, default=None, help="alias for --bg-loss-weight")
    p.add_argument(
        "--sky-line-ratio-weight",
        "--sky-dipole-weight",
        dest="sky_line_ratio_weight",
        type=float,
        default=0.0,
        help="disabled until noise-normalized; must be zero",
    )
    p.add_argument("--robust-shape-loss", action="store_true", help="Huber-clipped residuals for shape loss")
    p.add_argument("--huber-delta-sigma", type=float, default=3.0)
    p.add_argument(
        "--bg-hf-weight",
        type=float,
        default=10.0,
        help="weight on normalized background HF roughness (column-to-column bg residual)",
    )
    p.add_argument(
        "--bg-center-col-weight",
        type=float,
        default=1.0,
        help="weight on 5-row center-column bg fit vs truth (p75 over continuum columns)",
    )
    p.add_argument(
        "--bg-center-col-block-detrend",
        type=int,
        default=0,
        help="optional block detrend (px) of per-column scores before p75 (0 = off)",
    )
    p.add_argument(
        "--bg-center-col-detrend-spatial",
        action="store_true",
        help="subtract mean (fit-truth) across 5-row window before squaring",
    )
    p.add_argument(
        "--no-epoch-center-col-plots",
        action="store_true",
        help="skip bg_center_col.png per-frame epoch diagnostics",
    )
    p.add_argument(
        "--bg-band-width-weight",
        type=float,
        default=0.0,
        help="weight on optional hard floor when min_band_px > 1 (0 = off by default)",
    )
    p.add_argument(
        "--min-band-px",
        type=float,
        default=1.0,
        help="hard minimum b1-b0 and b3-b2 (1 = projection floor only; no size penalty at default weight)",
    )
    p.add_argument("--sky-only-after-epoch", type=int, default=8)
    p.add_argument("--holdout-diags", choices=("all", "outliers", "none"), default="none")
    p.add_argument("--max-holdout-diags", type=int, default=0)
    p.add_argument("--diag-worst", type=int, default=8)
    p.add_argument("--diag-random", type=int, default=4)
    p.add_argument("--diag-anchor-count", type=int, default=8)
    p.add_argument("--no-diag-each-epoch", action="store_true")
    p.add_argument("--skip-diags", action="store_true")
    p.add_argument("--no-ensure-tough", action="store_true")
    p.add_argument("--tough-min-count", type=int, default=80)
    p.add_argument("--tough-oversample-weight", type=float, default=4.0)
    p.add_argument("--tough-loss-scale", type=float, default=1.0)
    p.add_argument("--phase-a-epochs", type=int, default=5)
    p.add_argument("--no-phase-a-tough-only", action="store_true")
    p.add_argument(
        "--no-bg-regime-curriculum",
        action="store_true",
        help="disable easy/soft/default/tough epoch curriculum; use legacy tough oversample",
    )
    p.add_argument("--oracle-training", action="store_true", help="Explicit synthetic truth-geometry experiment; not deployable")
    args = p.parse_args()

    gal_w = args.gal_ap_loss_weight if args.gal_ap_loss_weight is not None else args.bg_loss_weight

    cfg = Stage4Config(
        oracle_training=args.oracle_training,
        root=args.root or str(artificial_data_root()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        lr=args.lr,
        seed=args.seed,
        holdout_seed=args.holdout_seed,
        device=args.device,
        max_samples=args.max_samples,
        train_steps_per_epoch=args.train_steps_per_epoch,
        train_log_interval=args.train_log_interval,
        init_background=args.init_background,
        unfreeze_center=args.unfreeze_center,
        unfreeze_trace=args.unfreeze_trace,
        checkpoint=args.checkpoint,
        fixed_width_px=args.fixed_width_px,
        fd_eps=args.fd_eps,
        sky_spectrum_path=args.sky_spectrum_path,
        bg_loss_weight=gal_w,
        sky_line_ratio_weight=args.sky_line_ratio_weight,
        robust_shape_loss=args.robust_shape_loss,
        huber_delta_sigma=args.huber_delta_sigma,
        bg_hf_roughness_weight=args.bg_hf_weight,
        bg_center_column_weight=args.bg_center_col_weight,
        center_col_block_detrend=args.bg_center_col_block_detrend,
        center_col_detrend_spatial=args.bg_center_col_detrend_spatial,
        bg_band_width_weight=args.bg_band_width_weight,
        min_band_px=args.min_band_px,
        sky_only_after_epoch=args.sky_only_after_epoch,
        holdout_diags=args.holdout_diags,
        max_holdout_diags=args.max_holdout_diags,
        diag_worst=args.diag_worst,
        diag_random=args.diag_random,
        diag_anchor_count=args.diag_anchor_count,
        diag_each_epoch=not args.no_diag_each_epoch,
        skip_diags=args.skip_diags,
        ensure_tough_examples=False,
        tough_min_count=args.tough_min_count,
        tough_oversample_weight=args.tough_oversample_weight,
        tough_loss_scale=args.tough_loss_scale,
        phase_a_epochs=args.phase_a_epochs,
        phase_a_tough_only=not args.no_phase_a_tough_only,
        use_bg_regime_curriculum=not args.no_bg_regime_curriculum,
        epoch_center_col_plots=not args.no_epoch_center_col_plots,
    )
    result = Stage4Trainer(cfg).fit()
    print(
        f"done best_val_ckpt_metric={result.best_val_bg_ap:.4f} "
        f"final_val={result.final_val} ckpt={result.checkpoint_path} run_dir={result.run_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
