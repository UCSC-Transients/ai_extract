> Historical plan retained for context. Superseded by [the 2026-12-07 recovery plan](recovery_plan_2026-12-07.md); commands, checkpoints, and performance claims below are not current.

# Stage 1 sign-off (2026-05-20)

## Pipeline (deploy)

| Step | Implementation |
|------|----------------|
| Sky in sim | Tilted night-sky lines (`build_tilted_sky_image_fast`) |
| Skysub | Per-column spatial median (`column_sky_subtract`) |
| 2D → 1D | Median collapse on column-skysub science (ch0 blue, ch4 red) |
| **Deploy center** | `SpectrumExtractionViT.center_pred` = `predict_paired_prominence` (classical); no `sn_pos` / chip priors |
| Data | 600 frames — `ai_extract/training/artificial_data/` |
| Stage 1 ckpt | `stage1_v11_tilted_median.pt` (regression heads for training side products only) |

## S1-O8 gates — per-column residuals (val, seed 42)

Eval (traces from **`simple_apall.find_trace`** on column-skysub science, not label Legendre):

```bash
python tools/residual_gate_eval.py --trace-param-model --fixed-center-label
```

- **True:** `find_trace(image, center_y)` → pixel-Legendre spine  
- **Pred:** `find_trace(image, center_pred)` on the same images  

Per spectrum, fraction of dispersion columns where mean(blue,red) \|pred−true\| meets:

| Gate | Requirement | Outlier count |
|------|-------------|---------------|
| **80%** | < 0.2 px | **0** spectra may fail |
| **90%** | < 0.3 px | **0** spectra may fail |
| **95%** | < 1.0 px | (monitor) |
| **100%** | < 2.0 px | (monitor) |

**Trace parameters:** only `t_*` fields (`t_nsum`, `t_step`, `t_nlost`, `t_order`, …) are tuned via iterative search — **not** aperture `width`. Tune:

```bash
python -m ai_extract.train_trace_params
```

**Stability:** traces off-chip or with y-span > **20 px** are invalid (excluded from gates / heavy loss).

**Stage 2** (`trace_target=apall`): distill ViT trace heads to apall spines; pass `--trace-params-json trace_finder_params.json`.

**Current val (center mode, seed 42):** re-run `residual_gate_eval.py` after fix; gates are **not** the same as scalar \|center_pred − center_y\|.

Outlier diagnostics (auto when failures exist):  
`{root}/diag_residual_center_outliers/{val|holdout}/diag_obs####/`  
- `{tag}_trace_residual.png` — 2-panel trace + residuals  
- `{tag}_2d_trace_zoom.png` — column-skysub 2D, center_y ±10 px, trace overlay

Legacy scalar summary: `python tools/stage1_deploy_eval.py`

## Held-out split (seed 12345, same val_ratio=0.2)

| Metric | Result | Notes |
|--------|--------|-------|
| median | 0.33 px | Under 1 px gate |
| p90 | 0.82 px | Under 2 px gate |
| n@5 | 2 | Two tail frames; monitor in Stage 2+ |
| max | 14.4 px | Classical + ViT agree on failure mode |

Holdout is **not** a hard sign-off blocker; val seed 42 is canonical.

## Classical fixes (2026-05-20)

- Prominence pairing: no search-band edge fallback; spurious/artifact filters
- `predict_paired_prominence`: morphology candidate list when pairing fails
- Detrended peak finding in search band
- `_host_sn_override`: only for ultra-narrow low pairs (not wide-sep SN@70)
- Wide-sep dual pair: prefer narrow interior pair when ΔFWHM ≥ 3 px
- Edge / host-ramp fallback: `predict_argmax_detrend_mean`

Tests: `tests/stage1/test_paired_prominence_outliers.py`, `tests/stage1/test_paired_peaks.py`

## Stage 2 — trace (protocol)

| Piece | Mechanism |
|-------|-----------|
| Inputs | 2D blue + red only |
| Truth | Simulator spine from `labels.csv` (`center_y` + `trace_*`) |
| Intermediate train | ViT trace heads @ `center_pred` vs simulator truth |
| Final trace | `find_trace(image, center_pred, t_*)` tuned via `train_trace_params` |
| Gates | `tools/residual_gate_eval.py` — apall pred vs simulator truth |

### Stage 2 entry

```bash
python -m ai_extract.run_stage2
```

Or stepwise — see `docs/plans/trace_training_protocol.md`.

**Not required before Stage 2:** further Stage 1 center training unless holdout n@5 must be zero.

## Artifacts

- Val plots: under `ai_extract/training/stage1/runs/…/plots/`
- Legacy run clutter: `ai_extract/stage1_data_v2/` (old runs/diags only; data moved to `training/artificial_data/`)
- Curriculum plan: `.cursor/plans/spectro_extract_consolidation_aca91a1e.plan.md`
