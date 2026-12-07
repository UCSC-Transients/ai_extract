> Historical plan retained for context. Superseded by [the 2026-12-07 recovery plan](recovery_plan_2026-12-07.md); commands, checkpoints, and performance claims below are not current.

# Trace training protocol (Stage 2)

## Layout (`ai_extract/training/`)

| Path | Contents |
|------|----------|
| `artificial_data/` | Synthetic FITS, `input_params.csv`, `spectra/labels.csv` |
| `stage1/runs/<ts>/` | Stage 1 training logs & plots |
| `stage1/checkpoints/` | Stage 1 `.pt` |
| `stage2/runs/<ts>/` | Stage 2 training logs |
| `stage2/checkpoints/` | `stage2_trace_params.pt` |
| `stage2/cache/` | `per_sample_trace_params.json` |

See `ai_extract/training/README.md`.

## Training

- **Input:** 2D images only.
- **Center:** fixed label `center_y` (deploy: Stage 1 `center_pred`).
- **Predict:** per-observation **blue** and **red** `t_*` (`TraceParamViT`).
- **Trace:** `find_trace(image, center, t_*_arm)`.
- **Truth:** simulator spine from labels.

```bash
python -m ai_extract.cache_trace_param_targets
python -m ai_extract.train_stage2
python tools/residual_gate_eval.py --trace-param-model --fixed-center-label
```
