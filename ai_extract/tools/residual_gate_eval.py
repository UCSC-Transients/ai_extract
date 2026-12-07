#!/usr/bin/env python3
"""
Evaluate residual gates: **pred** = ``find_trace(image, center_pred, t_*)`` vs **truth** = simulator
trace from labels (generation). Unstable apall traces fail the gates and remain in denominators.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ai_extract.training.provenance import dataset_splits
from ai_extract.models.spectrum_extraction_vit import SpectrumExtractionViT
from ai_extract.models.trace_param_vit import TraceParamViT, load_trace_checkpoint_file
from ai_extract.training.paths import artificial_data_root, stage_runs_dir, stage_checkpoint
from ai_extract.tools.plot_residual_outlier_diag import plot_all_spectrum_diagnostics
from ai_extract.training.apall_trace import (
    combined_arm_residuals_apall,
    find_trace_spine_pair_stable_detail,
)
from ai_extract.training.simulator_truth_trace import simulator_spine_pair_from_labels
from ai_extract.training.image_profiles import arm_science_channel
from ai_extract.training.residual_gates import (
    ResidualGateReport,
    ResidualGateSpec,
    check_spectrum_residuals,
    summarize_gate_results,
)
from ai_extract.training.stage1_trainer import (
    CenterSupervisedDataset,
    collate_extraction_batch,
    load_state_dict_compatible,
    pick_device,
    prepare_inputs,
)
from ai_extract.training.trace_finder_params import TraceFinderParams


def _obs_tag(blue_image: str, base_idx: int) -> str:
    m = re.search(r"obs(\d+)", str(blue_image))
    if m:
        return f"obs{int(m.group(1)):04d}"
    return f"idx{base_idx:04d}"


def eval_residual_gates(
    root: str,
    seed: int,
    val_ratio: float,
    device: str,
    *,
    checkpoint: str,
    spec: ResidualGateSpec,
    trace_params: TraceFinderParams | None = None,
    trace_param_model: bool = False,
    fixed_center_from_labels: bool = True,
    center_checkpoint: str = "",
    split: str = "validation",
) -> tuple[ResidualGateReport, int, list[dict]]:
    root_dir = str(Path(root).resolve())
    csv_path = str(Path(root_dir) / "input_params.csv")
    labels_path = str(Path(root_dir) / "spectra" / "labels.csv")
    ds = CenterSupervisedDataset(csv_path, root_dir, labels_csv=labels_path)
    _, val_set, holdout_set = dataset_splits(ds, root_dir, seed=seed, val_ratio=val_ratio)
    if split not in ("validation", "holdout"):
        raise ValueError("Evaluation split must be validation or holdout")
    val_ds = val_set if split == "validation" else holdout_set
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_extraction_batch)
    dev = pick_device(device)
    vit_center: SpectrumExtractionViT | None = None
    trace_model: TraceParamViT | None = None
    center_ckpt = center_checkpoint or ""
    if trace_param_model:
        trace_model = TraceParamViT().to(dev)
        load_trace_checkpoint_file(trace_model, checkpoint, dev)
        trace_model.eval()
        if not fixed_center_from_labels and not center_ckpt:
            raise ValueError("Deploy evaluation requires --center-checkpoint")
        if center_ckpt:
            vit_center = SpectrumExtractionViT().to(dev)
            load_state_dict_compatible(vit_center, center_ckpt, dev)
            vit_center.eval()
    else:
        vit_center = SpectrumExtractionViT().to(dev)
        ck = center_ckpt or checkpoint
        load_state_dict_compatible(vit_center, ck, dev)
        vit_center.eval()
    global_tp = trace_params or TraceFinderParams()

    results: list = []
    n_unstable = 0
    unstable_log: list[dict] = []
    val_idx = 0
    with torch.no_grad():
        for blue, red, targets in loader:
            inputs = prepare_inputs(blue, red, False).to(dev)
            cy = float(targets.center_y.item())
            center_pred = cy
            if vit_center is not None:
                out_c = vit_center(inputs)
                center_pred = float(out_c.center_pred.item())
            center_use = cy if fixed_center_from_labels else center_pred
            base_idx = val_ds.dataset.valid_indices[val_ds.indices[val_idx]]
            row = ds.labels.iloc[base_idx]
            tag = _obs_tag(row.get("blue_image", ""), base_idx)

            bimg = arm_science_channel(blue[0].cpu().numpy(), "blue")
            rimg = arm_science_channel(red[0].cpu().numpy(), "red")

            nx = bimg.shape[1]
            y_true_b, y_true_r = simulator_spine_pair_from_labels(
                cy,
                targets.trace_blue[0].cpu().numpy(),
                targets.trace_red[0].cpu().numpy(),
                nx,
            )
            tp_b = tp_r = global_tp
            if trace_model is not None:
                tout = trace_model(inputs)
                plist_b, plist_r = trace_model.decode_params_batch(tout)
                tp_b, tp_r = plist_b[0], plist_r[0]
            trace_b, trace_r, st_p = find_trace_spine_pair_stable_detail(
                bimg,
                rimg,
                center_use,
                trace_params_blue=tp_b,
                trace_params_red=tp_r,
                verbose=False,
            )
            y_pred_b, y_pred_r = trace_b.y_spine, trace_r.y_spine
            val_idx += 1
            if not st_p.valid:
                n_unstable += 1
                unstable_log.append(
                    {"obs": tag, "reason": st_p.reason, "n_samples": st_p.n_samples}
                )
                print(
                    f"  UNSTABLE {tag}: {st_p.reason} "
                    f"(column samples={st_p.n_samples}, no reliable trace for gates)",
                    flush=True,
                )
                results.append(check_spectrum_residuals(np.full(nx * 2, np.inf), spec, obs_tag=tag))
                continue

            residuals = combined_arm_residuals_apall(y_pred_b, y_true_b, y_pred_r, y_true_r)
            res = check_spectrum_residuals(
                residuals,
                spec,
                obs_tag=tag,
                val_idx=val_idx - 1,
                base_idx=base_idx,
                y_true=0.5 * (y_true_b + y_true_r),
                y_pred=0.5 * (y_pred_b + y_pred_r),
                y_true_b=y_true_b,
                y_pred_b=y_pred_b,
                y_true_r=y_true_r,
                y_pred_r=y_pred_r,
                center_y=cy,
                center_pred=center_pred,
            )
            res._blue_batch = blue  # type: ignore[attr-defined]
            res._red_batch = red  # type: ignore[attr-defined]
            res.trace_blue = trace_b  # type: ignore[attr-defined]
            res.trace_red = trace_r  # type: ignore[attr-defined]
            res._stability = st_p.reason  # type: ignore[attr-defined]
            results.append(res)

    return summarize_gate_results(results, spec), n_unstable, unstable_log


def plot_outliers(
    report: ResidualGateReport,
    out_parent: str,
    *,
    which: str = "all",
    max_plots: int = 0,
) -> list[str]:
    return plot_all_spectrum_diagnostics(report, out_parent, which=which, max_plots=max_plots)


def _json_safe(value):
    """Encode unavailable/nonfinite diagnostics as JSON null, never successful zeros."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main() -> None:
    p = argparse.ArgumentParser(description="Residual gates via simple_apall find_trace")
    p.add_argument("--root", default="")
    p.add_argument(
        "--trace-param-model",
        action="store_true",
        help="Use Stage 2 TraceParamViT (per-arm t_*) with --checkpoint",
    )
    p.add_argument(
        "--fixed-center-label",
        action="store_true",
        help="Anchor find_trace at label center_y (Stage 2 default)",
    )
    p.add_argument(
        "--deploy-center",
        action="store_true",
        help="Use center_pred for find_trace (Stage 3 default when --center-checkpoint set)",
    )
    p.add_argument(
        "--center-checkpoint",
        default="",
        help="Stage 1 SpectrumExtractionViT center weights; with --trace-param-model enables deploy center",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--device", default="auto")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--trace-params", default="", help="JSON of tuned t_* params")
    p.add_argument("--diag-dir", default="")
    p.add_argument("--json-out", default="")
    p.add_argument("--no-holdout", action="store_true")
    p.add_argument("--max-diags", type=int, default=0, help="0 = all spectra")
    p.add_argument(
        "--diag-which",
        choices=("all", "outliers", "80", "90"),
        default="all",
        help="Which spectra get diagnostic plots (default: all)",
    )
    args = p.parse_args()
    if args.fixed_center_label and (args.deploy_center or args.center_checkpoint):
        p.error("Choose oracle label center or deployment center, not both")
    fixed_center = args.fixed_center_label
    if args.deploy_center or (args.center_checkpoint and args.trace_param_model):
        fixed_center = False
    if not args.deploy_center and not args.fixed_center_label and not args.center_checkpoint:
        fixed_center = True  # Stage 2 default

    root = Path(args.root) if args.root else artificial_data_root()
    if args.trace_param_model:
        ckpt = args.checkpoint or str(stage_checkpoint(2, "stage2_trace_params.pt"))
        trace_params = None
    else:
        ckpt = args.checkpoint or str(stage_checkpoint(1, "stage1_center_best.pt"))
        tp_path = args.trace_params or str(root / "trace_finder_params.json")
        trace_params = (
            TraceFinderParams.load(tp_path)
            if Path(tp_path).is_file()
            else TraceFinderParams()
        )

    spec = ResidualGateSpec()

    def _run(split_name: str):
        rep, n_unstable, unstable_log = eval_residual_gates(
            str(root),
            args.seed,
            args.val_ratio,
            args.device,
            checkpoint=ckpt,
            spec=spec,
            trace_params=trace_params,
            trace_param_model=args.trace_param_model,
            fixed_center_from_labels=fixed_center,
            center_checkpoint=args.center_checkpoint,
            split=split_name,
        )
        d = rep.to_dict()
        d["n_unstable"] = n_unstable
        d["n_unstable_excluded"] = 0
        d["n_evaluated"] = rep.n_spectra
        d["pass_stability"] = n_unstable == 0
        d["unstable_traces"] = unstable_log
        if trace_params is not None:
            d["trace_params"] = trace_params.to_json_dict()
        d["fixed_center"] = "label" if fixed_center else "deploy"
        d["model"] = "trace_param_vit" if args.trace_param_model else "spectrum_extraction_vit"
        return rep, d

    val_rep, val_d = _run("validation")
    report: dict = {
        "val": val_d,
        "gates": asdict_spec(spec),
        "method": "apall_vs_simulator_truth",
        "truth": "labels (generation trace)",
        "pred": "find_trace(image, fixed_center, per_arm_t_*)"
            if args.trace_param_model
            else "find_trace(image, center_pred, global_t_*)",
    }
    holdout_rep = None
    if not args.no_holdout:
        holdout_rep, holdout_d = _run("holdout")
        report["holdout"] = holdout_d

    print(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    _print_summary("val", val_d)
    if holdout_rep is not None:
        _print_summary("holdout", report["holdout"])

    diag_root = args.diag_dir or str(
        stage_runs_dir(2 if args.trace_param_model else 1) / "diag_residual_apall_outliers"
    )
    for split_name, rep in [("val", val_rep), ("holdout", holdout_rep)]:
        if rep is None:
            continue
        dirs = plot_outliers(rep, str(Path(diag_root) / split_name), which=args.diag_which, max_plots=args.max_diags)
        if dirs:
            print(f"{split_name}: wrote {len(dirs)} diag(s) under {diag_root}/{split_name}", flush=True)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(_json_safe(report), indent=2, allow_nan=False))
    if not all(d.get("pass_all") and d.get("pass_stability") for d in [val_d] + ([report["holdout"]] if holdout_rep is not None else [])):
        raise SystemExit(1)


def _print_summary(split: str, d: dict) -> None:
    print(
        f"\n{split}: pass_80={d.get('pass_80')} pass_90={d.get('pass_90')} "
        f"pass_stability={d.get('pass_stability')} "
        f"outliers_80={d.get('n_outliers_80')} "
        f"evaluated={d.get('n_evaluated', 0)} unstable_excluded={d.get('n_unstable_excluded', 0)} "
        f"pooled_p90={d.get('pooled_p90', 0):.3f}",
        flush=True,
    )


def asdict_spec(spec: ResidualGateSpec) -> dict:
    return {
        "per_spectrum": {
            "80%": f"< {spec.t80_px} px",
            "90%": f"< {spec.t90_px} px",
            "95%": f"< {spec.t95_px} px",
            "100%": f"< {spec.t100_px} px",
        },
        "stability": {
            "reject": "off-chip, y-span > 20 px, or adjacent spine step > 8 px",
            "unstable_excluded_from_pooled_stats": False,
            "pass_stability_requires": "n_unstable == 0",
        },
        "outliers_80_90_must_be_zero": True,
    }


if __name__ == "__main__":
    main()
