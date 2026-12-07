"""
Stage 1 center training (ViT + profile branch by default).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.training.paths import artificial_data_root, ensure_layout
from ai_extract.training.stage1_trainer import Stage1Config, Stage1Trainer


def main():
    ensure_layout()
    ap = argparse.ArgumentParser(description="Stage 1: train center prediction")
    ap.add_argument("--csv", default="input_params.csv")
    ap.add_argument("--root", default="", help="default: AIEXTRACT_WORKSPACE/artificial_data")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--penalty-weight", type=float, default=25.0)
    ap.add_argument("--scenario-oversample", action="store_true", help="Upweight hard generator scenarios in train set")
    ap.add_argument(
        "--init-checkpoint",
        default="",
        help="Explicit strict initialization; otherwise start from scratch",
    )
    ap.add_argument("--batch-normalize", action="store_true", help="Batch-wide renorm (legacy; usually off)")
    ap.add_argument("--checkpoint", default="", help="default: AIEXTRACT_WORKSPACE/stage1/checkpoints/stage1_center_best.pt")
    ap.add_argument("--plot-dir", default="", help="default: <run_dir>/plots")
    ap.add_argument("--run-dir", default="", help="default: AIEXTRACT_WORKSPACE/stage1/runs/<timestamp>")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--model-type",
        default="spectrum_extraction",
        choices=["spectrum_extraction", "vit_profile", "legacy_cnn"],
    )
    ap.add_argument("--labels-csv", default="spectra/labels.csv")
    ap.add_argument("--trace-weight", type=float, default=0.0)
    ap.add_argument("--peak-weight", type=float, default=0.35)
    ap.add_argument("--peak-center-weight", type=float, default=0.15)
    ap.add_argument("--narrow-peak-weight", type=float, default=0.15)
    ap.add_argument(
        "--center-aux-weight",
        type=float,
        default=1.0,
        help="Tail-weighted loss on fused center_pred (deploy metric)",
    )
    ap.add_argument("--tail-threshold", type=float, default=3.0)
    ap.add_argument("--tail-boost", type=float, default=4.0)
    ap.add_argument(
        "--checkpoint-metric",
        default="p90",
        choices=["p90", "median", "mae_reg", "tail_score"],
    )
    ap.add_argument(
        "--freeze-regression-heads",
        action="store_true",
        help="Freeze fusion + sigmoid heads; train peak path only",
    )
    ap.add_argument("--width-weight", type=float, default=0.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    cfg = Stage1Config(
        csv=args.csv,
        root=args.root or str(artificial_data_root()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        lr=args.lr,
        penalty_weight=args.penalty_weight,
        scenario_oversample=args.scenario_oversample,
        init_checkpoint=args.init_checkpoint,
        batch_normalize=args.batch_normalize,
        checkpoint=args.checkpoint,
        plot_dir=args.plot_dir,
        run_dir=args.run_dir,
        max_samples=args.max_samples,
        seed=args.seed,
        model_type=args.model_type,
        labels_csv=args.labels_csv,
        trace_weight=args.trace_weight,
        peak_weight=args.peak_weight,
        peak_center_weight=args.peak_center_weight,
        narrow_peak_weight=args.narrow_peak_weight,
        center_aux_weight=args.center_aux_weight,
        tail_threshold_px=args.tail_threshold,
        tail_boost=args.tail_boost,
        checkpoint_metric=args.checkpoint_metric,
        freeze_regression_heads=args.freeze_regression_heads,
        width_weight=args.width_weight,
        device=args.device,
        num_workers=args.num_workers,
    )
    result = Stage1Trainer(cfg).fit()
    print(
        f"Done. best_{args.checkpoint_metric}={result.best_mae:.4f} "
        f"run_dir={result.run_dir}"
    )


if __name__ == "__main__":
    main()
