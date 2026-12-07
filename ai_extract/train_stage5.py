"""
Stage 5 — truth center/trace, frozen Stage 4 b_sample, train ap_low/ap_high on SN spectrum loss.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.training.paths import artificial_data_root, ensure_layout
from ai_extract.training.stage5_trainer import Stage5Config, Stage5Trainer


def main() -> None:
    ensure_layout()
    p = argparse.ArgumentParser(description="Stage 5: train asymmetric aperture on SN spectrum shape + flux")
    p.add_argument("--root", default="")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument(
        "--init-checkpoint",
        default="stage4_bsample_best_bg.pt",
        help="Stage 4 checkpoint basename or path (default: stage4_bsample_best_bg.pt)",
    )
    p.add_argument("--checkpoint", default="stage5_aperture.pt")
    p.add_argument("--bsample-width-px", type=float, default=1.0, help="width used for frozen b_sample forward")
    p.add_argument("--ap-init-half-px", type=float, default=2.0, help="initial ap_low/ap_high half-width in px")
    p.add_argument("--fd-eps", type=float, default=0.1)
    p.add_argument("--shape-weight", type=float, default=1.0)
    p.add_argument("--flux-weight", type=float, default=0.25)
    p.add_argument("--robust-shape-loss", action="store_true", help="Huber-clipped residuals for shape loss")
    p.add_argument("--huber-delta-sigma", type=float, default=3.0)
    p.add_argument("--sky-spectrum-path", default="")
    p.add_argument("--skip-diags", action="store_true")
    p.add_argument("--no-diag-each-epoch", action="store_true", help="disable per-epoch diagnostic plots")
    p.add_argument("--diag-worst", type=int, default=8)
    p.add_argument("--diag-random", type=int, default=4)
    p.add_argument("--diag-anchor-count", type=int, default=8)
    p.add_argument("--oracle-training", action="store_true", help="Explicit synthetic truth-geometry experiment; not deployable")
    args = p.parse_args()

    cfg = Stage5Config(
        oracle_training=args.oracle_training,
        root=args.root or str(artificial_data_root()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        max_samples=args.max_samples,
        init_checkpoint=args.init_checkpoint,
        checkpoint=args.checkpoint,
        bsample_width_px=args.bsample_width_px,
        ap_init_half_px=args.ap_init_half_px,
        fd_eps=args.fd_eps,
        shape_weight=args.shape_weight,
        flux_weight=args.flux_weight,
        robust_shape_loss=args.robust_shape_loss,
        huber_delta_sigma=args.huber_delta_sigma,
        sky_spectrum_path=args.sky_spectrum_path,
        skip_diags=args.skip_diags,
        diag_each_epoch=not args.no_diag_each_epoch,
        diag_worst=args.diag_worst,
        diag_random=args.diag_random,
        diag_anchor_count=args.diag_anchor_count,
    )
    result = Stage5Trainer(cfg).fit()
    print(
        f"Stage 5 done best_val_objective={result.best_val_loss:.4f} ckpt={result.checkpoint_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
