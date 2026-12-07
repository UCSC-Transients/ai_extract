"""
Stage 2 pipeline: cache per-sample t_* → train TraceParamViT → gate eval.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_pkg_parent = Path(__file__).resolve().parent.parent
if str(_pkg_parent) not in sys.path:
    sys.path.insert(0, str(_pkg_parent))

from ai_extract.cache_trace_param_targets import build_cache
from ai_extract.training.stage2_trainer import Stage2Config, Stage2Trainer
from ai_extract.training.paths import (
    STAGE2_DIR,
    artificial_data_root,
    ensure_layout,
    trace_param_cache_path,
)


def _py() -> str:
    return sys.executable


def main() -> None:
    ensure_layout()
    p = argparse.ArgumentParser(description="Stage 2 full pipeline")
    p.add_argument("--root", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-cache", action="store_true")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--max-cache-samples", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    args = p.parse_args()

    root = Path(args.root) if args.root else artificial_data_root()
    cache_path = trace_param_cache_path()

    if not args.skip_cache:
        print("=== cache per-sample blue/red t_* ===", flush=True)
        build_cache(
            root,
            max_samples=args.max_cache_samples,
            output=cache_path,
        )

    if not args.skip_train:
        print("=== train TraceParamViT ===", flush=True)
        cfg = Stage2Config(
            root=str(root),
            epochs=args.epochs,
            seed=args.seed,
            param_cache_json=str(cache_path),
        )
        Stage2Trainer(cfg).fit()

    if not args.skip_eval:
        print("=== residual gates ===", flush=True)
        ckpt = STAGE2_DIR / "checkpoints" / "stage2_trace_params.pt"
        subprocess.run(
            [
                _py(),
                "-m", "ai_extract.tools.residual_gate_eval",
                "--root",
                str(root),
                "--seed",
                str(args.seed),
                "--checkpoint",
                str(ckpt),
                "--trace-param-model",
                "--fixed-center-label",
                "--no-holdout",
                "--json-out",
                str(STAGE2_DIR / "residual_gate_report.json"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
