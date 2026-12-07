"""
Stage 2 — per-arm ``t_*`` from 2D images; ``simple_apall`` trace vs simulator truth.

Requires per-sample cache from ``python -m ai_extract.cache_trace_param_targets``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.training.stage2_trainer import Stage2Config, Stage2Trainer
from ai_extract.training.paths import artificial_data_root, ensure_layout


def main() -> None:
    ensure_layout()
    p = argparse.ArgumentParser(description="Stage 2: predict t_* per arm from 2D images")
    p.add_argument("--root", default="", help="artificial_data root")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--checkpoint", default="stage2_trace_params.pt")
    p.add_argument("--param-cache", default="", help="per_sample_trace_params.json")
    p.add_argument(
        "--checkpoint-metric",
        choices=("p90", "median", "composite"),
        default="composite",
        help="composite = median + unstable_weight * val_unstable",
    )
    p.add_argument(
        "--checkpoint-unstable-weight",
        type=float,
        default=0.5,
        help="Penalty per unstable val spectrum when --checkpoint-metric=composite",
    )
    args = p.parse_args()

    cfg = Stage2Config(
        root=args.root or str(artificial_data_root()),
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_ratio=args.val_ratio,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        max_samples=args.max_samples,
        checkpoint=args.checkpoint,
        param_cache_json=args.param_cache,
        checkpoint_metric=args.checkpoint_metric,
        checkpoint_unstable_weight=args.checkpoint_unstable_weight,
    )
    result = Stage2Trainer(cfg).fit()
    print(
        f"done best_{cfg.checkpoint_metric}={result.best_score:.4f} "
        f"final_unstable={int(result.final_val.get('n_unstable', 0))} "
        f"final_p90={result.final_val.get('p90', 0):.4f} ckpt={result.checkpoint_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
