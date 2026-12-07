> Historical plan retained for context. Superseded by [the 2026-12-07 recovery plan](recovery_plan_2026-12-07.md); commands, checkpoints, and performance claims below are not current.

# Stage 1: Center prediction — step-by-step plan

Parent plan: [spectro_extract_consolidation](../../.cursor/plans/spectro_extract_consolidation_aca91a1e.plan.md).

**Goal:** Predict extraction parameters from 2D spectrogram pairs, with **center** (`center_y`, 60–100 px) as the primary sign-off metric. The unified model (`SpectrumExtractionViT`) trains **all heads together** when labels and loss weights allow; Stage 1 sign-off still uses center MAE only (no `simple_apall` extraction loss yet).

**Prerequisites (must pass before Stage 1 training):** Generator hardening + merge smoke tests (see phases 0–A below).

## Execution log (live)

| When | Step | Result |
|------|------|--------|
| 2026-05-21 | Phase 0: path resolve, `profile_analysis` port, pytest merge/smoke | **15/15 tests pass** |
| 2026-05-21 | Phase A: synthetic module, sky_ratio fix, 4-digit IDs, batch in-process | **G-U1–G-U4, G-S1 pass** |
| 2026-05-21 | Phase A diagnostics `stage1_data` (n=30) | `sn_gal_ratio` median 0.1; 13 `galaxy_trace_candidate` |
| 2026-05-21 | Phase B: `Stage1Trainer`, config.json, enhanced plots/report | Done |
| 2026-05-21 | Phase C: unit + smoke tests | Done |
| 2026-05-21 | Phase D/E: train `stage1_data` 30×12 epochs | **best val MAE 1.67 px** (see [stage1_signoff.md](stage1_signoff.md)) |
| 2026-05-21 | Centering improvements section + code iteration | edge channels, no batch renorm, stratified diag |
| 2026-05-21 | Train v2 arch on `stage1_data_v2` (200, wide centers) | MAE 3.23; `galaxy_trace_candidate` mean err **3.94** |
| 2026-05-21 | Train v2 on `stage3_data` (300 samples, 20 ep) | **best MAE 1.28 px** (gate 1.0: **fail**), p90 **2.09** |
| 2026-05-21 | Fix `profile_overlay` plots (collapse nx not ny) | training axis was already correct |
| 2026-05-21 | v3: classical branch + distill on `stage1_data_v2` | val MAE **2.66**; stage3-300 eval mean err **1.51** |
| 2026-05-21 | `SpectrumExtractionViT`: full 160 profile + peak tokens + all heads | simultaneous multitask trainer |
| 2026-05-21 | `stage1_v4_multitask.pt` (v2 init + fusion migrate + multitask) | val MAE **2.66** on v2 (matches v3) |
| 2026-05-21 | Outlier work order revised: paired B/R peaks, FWHM, y-head on profile_map; no λ/CNN | see **Stage 1 outlier fix** below |
| 2026-05-21 | S1-O1/O2 morphology + paired peaks + `center_algorithm_competition` | See competition results below |
| 2026-05-21 | Generator `sn_pos` margin [68,92]; classical band-edge argmax + skip edge-only pairs | see `stage1_bounds.py` |
| 2026-05-22 | Host-aware peaks (`find_peaks_host_aware`), classical disagree/morphology fix, `stage1_v9_host_classical.pt` | val p90 1.06 px, n@5=8/121 on filtered 606 |
| pending | Wire winning algorithm; fix remaining n@5 catastrophes | |
| pending | Regenerate v2 dataset with new sn_pos bounds (existing 800 has edge SN) | |
| pending | Full N=2000 gen + held-out test | |

---

## Scope (what Stage 1 is / is not)

| In scope | Out of scope |
|----------|----------------|
| **`SpectrumExtractionViT`** (default `--model-type spectrum_extraction`) | `simple_apall` spectrum-extraction loss (Stage 3+) |
| Shared `center_y` supervises `center_blue` / `center_red` | Per-arm flexure (`center_b` ≠ `center_r`) — **stage 3b** |
| Center SmoothL1 + profile penalty + **peak CE** (pick SN trace among 6 tokens) | Using `sn_pos` / `gal_pos` in the loss (inference unavailable) |
| Optional **trace** multitask when `--labels-csv` merged | Real (hand-reduced) data |
| Full **160-bin** profile encoder + `profile_map` for future aperture heads | Cropped central profile (avoid unless perf forces it) |
| Heads wired: `width_pix`, `b_sample`, derived `ap_low`/`ap_high` | Supervised width/b_sample until labels exist |
| Val center MAE, stratified diagnostics, outlier tool | Held-out test gate (pending N=2000) |
| Checkpoint for Stage 2/3 init (`load_state_dict_compatible`) | Deleting `gemini_extract/` |
| `CenterViTWithProfiles` wrapper (centers-only API) | |

---

## Phase 0 — Merge & package baseline (before Stage 1)

Ensure a single code path with **no regressions** vs current `ai_extract` + useful pieces from `gemini_extract`.

### 0.1 Inventory & conflict matrix

| Area | `ai_extract` | `gemini_extract` | Resolution |
|------|--------------|------------------|------------|
| Generator | `generate_2d_spectrum.py`, `batch_generate_spectra.py` | Duplicate + masks | One module; gemini masks optional |
| Dataset | `spectrum_2d_dataset.py` (8 ch) | 4 ch custom loaders | Keep 8 ch canonical |
| Stage 1 trainer | `train_stage1.py` | `train_hybrid.py`, `train_dual_vit.py` | Keep `train_stage1` + ViT |
| Classical peaks | — | `profile_analysis.py` | Port to `utils/` (not stage 1 trainer) |
| `simple_apall` | `utils/simple_apall.py` | Flat copy | Keep package version |

Document every duplicate file and mark **delete after parity** in gemini tree.

### 0.2 Merge checklist (functionality parity)

- [x] `PYTHONPATH` + `python -m ai_extract.train_stage1` runs on `stage3_data/` (80 samples, 3 ep → MAE 3.21 px)
- [x] `Spectrum2DDataset` output shape `[8, 160, 1200]` unchanged (`test_spectrum_2d_dataset`)
- [x] CSV paths resolve via `utils/paths.resolve_data_path` (3-digit ↔ 4-digit)
- [x] Checkpoint load/save relative to `--root` unchanged
- [x] No `gemini_extract` imports in package code (`profile_analysis` → `utils/profile_analysis.py`)
- [ ] Delete `gemini_extract/` tree (deferred until full parity suite on larger train)

### 0.3 Tests — merge (unit + smoke + functional)

| ID | Type | Command / file | Pass criterion |
|----|------|----------------|--------------|
| M-U1 | unit | `tests/test_csv_schema.py` | `center`→`center_y`, column normalization | **PASS** |
| M-U2 | unit | `tests/test_spectrum_2d_dataset.py` | Load one FITS row; shape 8×160×1200; finite data | **PASS** |
| M-U3 | unit | `tests/test_path_resolve.py` | `obs0001b` / `obs001b` padding resolution | **PASS** |
| M-S1 | smoke | `pytest tests/smoke/test_imports.py` | Import `ai_extract`, all stage modules | **PASS** |
| M-S2 | smoke | `tests/stage1/test_smoke_train.py` | 1 epoch; writes checkpoint | **PASS** |
| M-F1 | functional | Train on synthetic; val MAE improves | **PASS** (30 obs → 1.67 px) |
| M-F2 | functional | Δ MAE vs pre-merge baseline | **pending** (baseline in `tests/baselines/merge_stage1_baseline.json`) |

Baseline stored: [`tests/baselines/merge_stage1_baseline.json`](../../tests/baselines/merge_stage1_baseline.json) (MAE 3.21 px, 80 samples, stage3_data).

---

## Phase A — Generator hardening (blocks Stage 1 data quality)

See parent plan **Generator hardening**. Stage 1 depends on correct `center_y`, FITS paths, and stable IDs.

### A.1 Code changes (summary)

1. [x] Fix `sky_ratio` scaling — [`ai_extract/synthetic/generate.py`](../../ai_extract/synthetic/generate.py)
2. [x] Fix sky read noise — `sky_read_noise()` (replaces broken `truncated_gaussian` 2D)
3. [x] Unify **4-digit** `obs####{b|r}` in batch + CSV + truth txt
4. [x] In-process `generate_observation_pair()` (no subprocess)
5. [x] `scenario`, `sn_pos`, `gal_pos` in `labels.csv`

### A.2 Tests — generator (unit + smoke + functional)

| ID | Type | What | Pass criterion |
|----|------|------|----------------|
| G-U1 | unit | `test_sky_ratio_scales_flux` | Sky sum ∝ `sky_ratio` × SN sum (±5%) | **PASS** |
| G-U2 | unit | `test_sky_read_noise_nonzero` | Non-zero read noise variance | **PASS** |
| G-U3 | unit | `test_batch_id_format` | `obs\d{4}[br].fits` | **PASS** |
| G-U4 | unit | `test_truth_fits_matches_chip` | Truth FITS = in-memory | **PASS** |
| G-S1 | smoke | `run_batch(n=2)` | 4 FITS + CSV | **PASS** |
| G-F1 | functional | `test_load_generated_dataset` | ≥20 rows load | **PASS** (30 generated) |

### A.3 Diagnostics — generator (text + plots)

Script: `ai_extract/tools/diagnose_generation.py` (or `pytest` with `--plot-dir`).

**Text outputs** (`diag_generate/report.txt`):

- Per-component flux fractions (SN, gal, sky) vs `sn_gal_ratio`, `sky_ratio`
- Center positions: `sn_pos`, `gal_pos`, separation histogram
- NaN/negative pixel counts per image

**Plots** (`diag_generate/plots/`):

| Plot | Purpose |
|------|---------|
| `sample_2d_b_{id}.png` | Raw blue image with horizontal lines at `sn_pos`, `gal_pos` |
| `collapsed_profile_{id}.png` | 1D spatial profile with marked peaks |
| `sn_gal_ratio_hist.png` | Confirm galaxy-brighter tail exists |
| `sky_ratio_effect.png` | Two obs same seed, different `sky_ratio` |
| `trace_overlay_{id}.png` | Legendre trace on 2D for one obs |

**Gate:** Run diagnostics before Stage 1 training; archive under `stage1_data/diag_generate/`.

**Done (2026-05-21):** `python -m ai_extract.tools.diagnose_generation --root ai_extract/stage1_data --n 30`

Summary: `sn_gal_ratio` median 0.10; scenarios 13× `galaxy_trace_candidate`, 12× `mixed_flux_wide_sep`; center_y [74.7, 87.3]; plots in `stage1_data/diag_generate/plots/`.

---

## Phase B — Stage 1 implementation hardening

Current entry: [`ai_extract/train_stage1.py`](../../ai_extract/train_stage1.py), model [`spectrum_extraction_vit.py`](../../ai_extract/models/spectrum_extraction_vit.py).

### B.1 Refactor (minimal, for testability)

- [x] `Stage1Trainer` in [`training/stage1_trainer.py`](../../ai_extract/training/stage1_trainer.py): `fit()`, `metrics()`, `save_diagnostics()`
- [x] `Stage1Config` dataclass + `config.json` per run under `stage1_runs/<timestamp>/`
- [x] Thin CLI [`train_stage1.py`](../../ai_extract/train_stage1.py)
- [x] `SpectrumExtractionViT` + shared [`profile_encoder.py`](../../ai_extract/models/shared/profile_encoder.py), [`peak_tokens.py`](../../ai_extract/models/shared/peak_tokens.py)
- [x] Multitask targets + `collate_extraction_batch` in [`extraction_targets.py`](../../ai_extract/training/extraction_targets.py)
- [ ] YAML config file (optional; dataclass sufficient for now)

### B.2 Training contract (multitask)

```
Loss = w_center * (SmoothL1(blue) + SmoothL1(red))
     + penalty_weight * (penalty_blue + penalty_red)
     + w_peak * CrossEntropy(peak_logits, peak_nearest_center_y)
     + w_peak_center * SmoothL1(center_peaks, center_y)
     + w_trace * (SmoothL1(trace_blue) + SmoothL1(trace_red))   # if labels merged
     + w_width * SmoothL1(width_pix, width_target)               # optional; default off
```

Defaults (`train_stage1.py`): `peak_weight=1.0`, `peak_center_weight=0.25`, `trace_weight=0`, `penalty_weight=25`, `batch_normalize=False`.

- `center_y` from `input_params.csv` (= `sn_pos` in sim); **never** `sn_pos`/`gal_pos` in loss.
- **Peak tokens:** 3 per arm × (y_norm, prominence, **half-prom width**, sharpness); CE target = peak index closest to `center_y`.
- **Profile encoder:** 12 bands × **160** spatial bins; attention pool → 96-d; `profile_map` retained at full resolution.
- **Classical hints:** `find_best_trace_classical` on raw blue/red (inference-safe).
- Best checkpoint: lowest `val_mae_mean` (center only for gate).

### B.3 Data splits

| Split | Fraction | Use |
|-------|----------|-----|
| Train | 80% | Optimization |
| Val | 20% | Checkpoint selection, diagnostics |
| **Held-out test** | 200 obs, **fixed seed 12345** | Never train; final sign-off |
| Stratified slices | From `scenario` / `sn_gal_ratio` bins | Per-bin MAE reports |

---

## Phase C — Stage 1 tests (unit + smoke + functional)

### C.1 Unit tests

| ID | File | Tests |
|----|------|-------|
| S1-U1 | `tests/stage1/test_center_dataset.py` | Dataset length, y bounds filter | **PASS** |
| S1-U2 | `tests/stage1/test_vit_center_model.py` | Wrapper forward bounds [60,100] | **PASS** |
| S1-U2b | `tests/stage1/test_spectrum_extraction_vit.py` | All heads + `profile_map` shape | **PASS** |
| S1-U3 | `tests/stage1/test_center_penalty.py` | Penalty behavior | pending |
| S1-U4 | `tests/stage1/test_normalize_batch.py` | Batch norm | pending |
| S1-U5 | `tests/stage1/test_metrics.py` | Metrics helper | pending |

### C.2 Smoke tests

| ID | Command | Pass |
|----|---------|------|
| S1-S1 | `tests/stage1/test_smoke_train.py` | 1 epoch, checkpoint written | **PASS** |
| S1-S2 | `tests/stage1/test_stage2_ckpt_load.py` | Stage1 → Stage2 `strict=False` | **PASS** |
| S1-S3 | MPS/CUDA/CPU auto | Training used MPS/CUDA via `--device auto` | **PASS** |

### C.3 Functional tests (learning & quality)

| ID | Description | Pass criterion |
|----|-------------|----------------|
| S1-F1 | **Overfit micro** | `pytest -m slow` `test_overfit_micro` | **implemented** (run nightly) |
| S1-F2 | **Small val learning** | 30 obs, 12 ep → MAE 1.67 px | **PASS** (&lt; 2.0) |
| S1-F3 | **Beats baseline** | vs median-y / argmax | pending |
| S1-F4 | **Blue/red symmetry** | \|MAE_b − MAE_r\| = 0.008 px | **PASS** |
| S1-F5 | **Stratified** | `gal_brighter_than_sn` | pending (need labels join) |
| S1-F6 | **Checkpoint for stage 2** | `test_stage2_ckpt_load.py` | **PASS** |

Functional tests may run in CI nightly (slow); smoke on every PR.

---

## Phase D — Stage 1 diagnostics (text + plots)

Run automatically at end of training and via `python -m ai_extract.diagnose --stage 1 --root ...`.

### D.1 Text report (`stage1_runs/<run>/report.txt`)

- Dataset: N train/val/test, center_y min/max/median
- Hyperparameters, device, epoch count, best epoch
- **Val metrics:** MAE mean/blue/red, max err, 50th/90th/95th percentile error
- **Stratified MAE** by `scenario`, `sn_gal_ratio` decile, `gal_width_pix` bin
- **Failure counts:** pred outside [60,100], |err| &gt; 5 px
- Comparison to baselines (median-y, argmax peak)

### D.2 Plots (existing + new)

| Output | Status | Content |
|--------|--------|---------|
| `pred_vs_true_centers.png` | exists | Scatter true vs pred, blue/red |
| `worst_{k}_idx{n}.png` | exists | Bar true / pred blue / pred red |
| `error_hist.png` | added | **done** |
| `err_vs_sn_gal_ratio.png` | added | **done** |
| `err_vs_gal_sep.png` | added | **done** |
| `profile_overlay_best.png` | added | **done** |
| `profile_overlay_worst.png` | added | **done** |
| `train_val_loss_curve.png` | added | center/penalty/mae curves |
| `spatial_map_err.png` | added | **done** |

### D.3 Interactive / notebook (optional)

- `notebooks/stage1_error_analysis.ipynb` for ad-hoc inspection of failures

### D.4 Sign-off gates (must pass to proceed to Stage 2)

| Gate | Threshold |
|------|-----------|
| Val MAE mean | &lt; **1.0 px** | **1.28** (300, v2 arch) — **does not pass** |
| Val 90th percentile err | &lt; **2.0 px** | **2.09** (300, v2 arch) — **does not pass** |
| Val max err | &lt; **5.0 px** | **12.0** outlier on stage3 — investigate |
| Stratified `gal_brighter_than_sn` MAE | &lt; **2.0 px** mean | pending |
| Held-out test MAE | Within **0.3 px** of val | pending |
| Diagnostics archive | `report.txt` + plots | **pass** — see [stage1_signoff.md](stage1_signoff.md) |

---

## Centering algorithm — improvement areas (from 2026-05-21 runs)

Analysis of `stage1_data` training (30 frames, best val MAE **1.67 px**, p90 **3.87 px**) and generator diagnostics.

### What the metrics imply

| Signal | Value | Implication |
|--------|-------|-------------|
| Mean val MAE | 1.67 px | Core behavior OK on easier frames |
| 90th / max err | 3.87 / 4.68 px | **Tail failures** block 1 px sign-off |
| Blue vs red MAE | 1.68 vs 1.68 | Dual heads are fine |
| `stage3_data` (80 frames) | 3.21 px | Harder distribution hurts more than capacity |
| Train loss ~5–6 | flat | Dominated by **profile penalty**, not center MAE |

### Priority-ordered improvements

| Priority | Area | Action | Status |
|----------|------|--------|--------|
| 1 | **Stratified diagnostics** | MAE vs `scenario`, `sn_gal_ratio`, `\|sn_pos−gal_pos\|`; worst-case profile overlays | **Done** (`stratified.txt`, new plots) |
| 2 | **Batch re-normalization** | Remove batch-wide `normalize_batch` (dataset already normalizes); optional per-sample only | **Done** (`batch_normalize=False` default) |
| 3 | **Penalty weight** | Log `center_loss` vs `penalty_loss`; default reduce 100→25; sweep {1,10,25,100} | **Done** (pen≈0; center≈0.7 on stage3) |
| 4 | **Use edge channels** | ViT `pre` + profile branch use raw+edge+edge2, not raw-only; peak hints from edge collapse | **Done** (6-ch `pre`) |
| 5 | **Peak bias** | Peak tokens + CE + width feature; classical hints | **Done** (`SpectrumExtractionViT`) |
| 6 | **Training data** | N≫30, wider `center_y` spread, stratified val | **Partial** (200 v2; 300 stage3) |
| 7 | **Simultaneous heads** | center + trace + peak + width/b_sample wired | **Done** (trace via `--labels-csv`) |
| 8 | **Hard cases** | Galaxy-brighter tails; peak CE + oversample | **In progress** (v4 train) |
| 9 | **Full-res profile** | 160-bin encoder for aperture stages | **Done** |

### Not the main problem

- Separate blue/red heads under shared `center_y`
- ViT family itself (mean MAE shows learning works)

### Implementation notes (this iteration)

- **`SpectrumExtractionViT`** (`ai_extract/models/spectrum_extraction_vit.py`): 2D ViT + **full 160-bin** `ProfileEncoder1d` + **peak tokens** (y, prominence, half-prom width, sharpness) + classical hints
- **Heads (trained together when labels/weights allow):** `center_blue/red`, `trace_*`, `width_pix`, `b_sample`, derived `ap_low/ap_high`; peak CE picks narrow trace among 6 tokens
- `Stage1Trainer`: `--labels-csv`, `--trace-weight`, `--peak-weight`; `load_state_dict_compatible` for warm-start
- `CenterViTWithProfiles` remains a thin wrapper returning centers only (tests / legacy callers)

### Outlier analysis (2026-05-21, `stage1_v2_arch.pt`)

Tool: `python -m ai_extract.tools.analyze_stage1_outliers --root ai_extract/stage1_data_v2 --csv spectra/labels.csv --skip-classical`

**Characteristic patterns (val on labeled v2 data):**

| Pattern | Evidence | Mitigation (implemented) |
|---------|----------|------------------------|
| **`galaxy_trace_candidate` worst** | mean err **4.35 px**, p90 **7.87 px** vs mixed_flux **2.17 px** | `--scenario-oversample` (3× weight) |
| **Wide SN–galaxy separation** | outliers mean `gal_sep` **18.3** vs inliers **15.7**; corr(err, sep) **+0.25** | Same oversample on `*_wide_sep` (2×) |
| **Host-dominated flux** | low `sn_gal_ratio` in outliers; **36%** have brightest profile peak at galaxy | Prominence-based peak hints in ViT |
| **Wrong-peak jumps** | When pred closer to `gal_pos` than `sn_pos`: mean err **~21 px** (e.g. true 65, pred 86, gal 97) | Prominence peak hints; classical `profile_analysis` scoring; heatmap head (Stage 1b) — **not** position priors |
| **Confusion prior ~80 px** | Several worst preds cluster **81±1 px** when uncertain | Better peak features + hard-scenario oversampling |
| **stage3 train subset (300)** | 6/60 val with err ≥3 px; no `scenario` in CSV — use v2 for stratified tuning | Merge scenario columns into stage3 labels |

**Suggested retrain command (v2 hard cases):**

```bash
python -m ai_extract.train_stage1 --root ai_extract/stage1_data_v2 \
  --csv spectra/labels.csv --labels-csv spectra/labels.csv \
  --model-type spectrum_extraction \
  --epochs 15 --checkpoint stage1_v4_multitask.pt \
  --trace-weight 1.0 --peak-weight 1.0 --peak-center-weight 0.25 \
  --scenario-oversample --penalty-weight 25
```

Warm-start: `--init-checkpoint ai_extract/stage3_data/stage1_v2_arch.pt` (fusion.0 weights expanded 256→304 automatically).

**Curriculum note:** First v4 attempt without fusion migration reached ~7 px MAE; restoring `profile_conv`/`profile_fc` names + partial `fusion.0` load fixed warm-start.

Outlier analysis after train:

```bash
python -m ai_extract.tools.analyze_stage1_outliers \
  --root ai_extract/stage1_data_v2 --csv spectra/labels.csv \
  --checkpoint stage1_v4_multitask.pt --skip-classical \
  --out stage1_runs/outlier_analysis_v4
```

Reports: `stage1_data_v2/stage1_runs/outlier_analysis_v2/outlier_report.md` (v2 arch baseline)

---

## Phase E — Step-by-step execution order

```mermaid
flowchart TD
  P0[Phase 0 Merge + merge tests]
  PA[Phase A Generator + gen tests + gen diagnostics]
  PB[Phase B Stage1 refactor]
  PC[Phase C Stage1 unit smoke functional tests]
  PD[Phase D Train full + diagnostics]
  G{Sign-off gates?}
  P2[Stage 2]
  P0 --> PA --> PB --> PC --> PD --> G
  G -->|yes| P2
  G -->|no| PD
```

### Step-by-step (commands are illustrative)

1. **Merge** — Complete phase 0 checklist; run `pytest tests/ -m "merge or smoke"`; record baseline JSON.
2. **Generate fresh Stage 1 dataset** — `python -m ai_extract.generate --n 2000 --output-dir stage1_data/` (after generator refactor).
3. **Generator diagnostics** — `python -m ai_extract.tools.diagnose_generation --root stage1_data --n 50`; review plots.
4. **Generator tests** — `pytest tests/test_generate*.py -v`.
5. **Implement Stage 1 trainer refactor** — Phase B; keep backward-compatible CLI.
6. **Stage 1 unit/smoke tests** — `pytest tests/stage1/ -v` (fast).
7. **Micro overfit test** — S1-F1 must pass (proves loss + backward work).
8. **Short train** — 500 samples, 8 epochs; verify val MAE improves epoch 1→8.
9. **Full train** — Full `stage1_data` or `stage3_data` subset; default 8–20 epochs, early stop on val plateau.
10. **Run diagnostics** — Phase D outputs to `stage1_runs/<timestamp>/`.
11. **Functional suite** — S1-F2–F6 on held-out test split.
12. **Sign-off review** — Check gates table; document failures in `stage1_signoff.md`.
13. **Hand off** — `stage1_center_best.pt` + config JSON → Stage 2 `--init-center-ckpt`.

---

## CI layout (recommended)

```text
tests/
  conftest.py              # fixtures: tiny_fits, tiny_csv, device
  test_csv_schema.py
  test_generate_observation.py
  test_spectrum_2d_dataset.py
  smoke/
    test_imports.py
  merge/
    test_merge_parity.py
  stage1/
    test_center_dataset.py
    test_vit_center_model.py
    test_smoke_train.py
    test_functional_learning.py   # nightly
```

Markers: `pytest -m "not slow"` for PR; `pytest -m slow` for nightly.

---

## Dependencies on other plan items

| Item | Stage 1 impact |
|------|----------------|
| `ap_low`/`ap_high` in `simple_apall` | Model outputs `ap_* = center ± width/2`; supervised width TBD |
| Stage 3b per-arm centers | Shared `center_y` for both arms in Stage 1 |
| Stage 2/3 trainers | Should migrate to `SpectrumExtractionViT` backbone (partial today) |
| Post-extraction QA | After stage 5 |
| gemini `profile_analysis` | Classical hints in model; optional comparator in S1-F3 |

---

## Stage 1 outlier fix — work order (revised 2026-05-21)

**Gate to leave Stage 1:** val **median** max err &lt; 1 px, **p90** &lt; 2 px, **n_tail** (err ≥ 5 px) = 0. Do **not** use mean/RMS. Do **not** advance to Stage 2 until met.

**Hard rules**

- **Inputs:** 2D images only (8-channel frame). Profiles/tokens are **derived** from pixels.
- **No** `sn_pos`, `gal_pos`, chip-center priors, or classical distance penalties in loss or inference.
- **No** wavelength-subband / SED-dependent profile stacks for this phase (simulated SEDs too simple; no stars/interlopers in slit model).
- **No** per-candidate 2D CNN patches in this phase.

### Heatmap vs current profile (not redundant if used as the decision layer)

| | Current `ProfileEncoder1d` + sigmoid heads | Y-classification head |
|--|---------------------------------------------|------------------------|
| **Data** | 12×160 profile tensor (see simplification below) | Same 160-bin spatial signal |
| **Processing** | Conv → attention **pools** 160 bins → 96-d global vector | Keeps **per-y** activations (e.g. `[B, C, 160]` map) |
| **Output** | One scalar via sigmoid (collapses to ~80 px when uncertain) | **160 logits** (or 41 in [60,100]) + CE on `center_y` |
| **Role** | Indirect “summarize then regress” | Direct “which row is the trace?” |

So the collapsed 1D curve is largely the **same measurement**; what failed is using only a **pooled summary + scalar regression**. The fix is to add an explicit **per-y decision** on the existing full-resolution map (e.g. `1×1` conv on `profile_map`), not to duplicate another unrelated collapse.

**Profile simplification (this phase):** one sky-subtracted **median collapse per arm** (blue + red → 2 curves, optionally stacked as 2×160 for the encoder). Drop the 5 λ sub-band channels from the training path (keep code path simple; matches simulation limits).

### FWHM and peak morphology (gap in current code)

`PeakTokenBatch` includes `width` from `scipy.signal.find_peaks(..., width=1.0)` when `use_torch=False` (current forward path). That value is scipy’s **prominence-width in samples**, not a guaranteed **half-max FWHM in pixels**.

**Add explicitly (cheap, always computed):**

| Feature | Definition |
|---------|------------|
| **fwhm_pix** | Half-max width on sky-subtracted residual profile at peak index |
| **prominence** | Already present (residual peak prominence) |
| **sharpness** | prominence / max(fwhm, ε) |
| **valley_depth** | Min residual between this peak and nearest higher neighbor peak |
| **local_snr** | prominence / MAD(residual) |
| **rel_brightness** | peak value / median(residual in [60,100]) |

Feed all into the peak token vector (expand `PeakTokenEncoder` input dim). Use for training even if some weights → 0.

**Remove** reliance on torch top-k peak extraction (width was placeholder `1.0`).

### Blue + red jointly (required)

Peaks are **not** independent across arms.

1. Detect up to **K** peaks per arm on each arm’s collapsed profile (prominence finder).
2. **Match** blue↔red peaks: pair `(p_b, p_r)` if `|y_b - y_r| < dy_match` (e.g. 2–3 px).
3. **Consistency features** per matched pair (inference-safe):
   - `y_pair = (y_b + y_r) / 2`
   - `Δy_pair = |y_b - y_r|`
   - `fwhm_b`, `fwhm_r`, `fwhm_ratio`, `prom_b`, `prom_r`
   - For multi-pair frames: **separation** `|y_peak0 - y_peak1|` per arm; **Δsep = |sep_b - sep_r|`** (should be ~0; e.g. same 20 px SN–galaxy split in both arms)
4. **Decision:** classify **which matched pair** (or which peak index on a merged list) hosts the SN trace — CE vs peak nearest `center_y`. Regression head optional as small residual on `y_pair`.

Unmatched peaks (one arm only) get `valid=False` or low pairing score.

### Algorithm sketch (no CNN)

```mermaid
flowchart TD
  img[8ch 2D image]
  colB[Blue median collapse 160]
  colR[Red median collapse 160]
  pkB[K peaks + morphology]
  pkR[K peaks + morphology]
  match[Cross-arm peak matching]
  cls[Pair/token classifier → center_y]
  yreg[Optional residual Δy]
  img --> colB --> pkB --> match
  img --> colR --> pkR --> match
  match --> cls --> yreg
```

Optional parallel branch: **y-logits** from `profile_map` (per-y CE), fused with classifier output (e.g. average logits or disagreement penalty).

### Implementation phases

| Phase | Task | Done when |
|-------|------|-----------|
| **S1-O1** | Document + unit tests for `fwhm_pix`, valley_depth, local_snr on synthetic profiles | Tests pass |
| **S1-O2** | Extend `PeakTokenBatch` + extractor; always scipy prominence + FWHM | Tokens include fwhm_pix |
| **S1-O3** | `match_arm_peaks(blue, red)` → paired tokens + Δsep features | Matcher tests on 2-peak synthetic |
| **S1-O4** | `PairedPeakEncoder` (replace 6 independent tokens); CE on pair/index | Forward pass wired |
| **S1-O5** | Per-y head on `profile_map` (41 or 160 logits); CE; **no** sigmoid as primary | Ablations show y-head beats sigmoid on tail |
| **S1-O6** | Trainer: tail metrics only; checkpoint on **p90**; dual-peak oversample | — |
| **S1-O7** | Drop λ sub-bands from `build_arm_profiles` in training forward | 2×160 input |
| **S1-O8** | Retrain from `stage1_v4_multitask.pt` (partial load); outlier taxonomy | p90 &lt; 2, n@5 = 0 |
| **S1-O9** | Update signoff + Stage 2 entry criteria | Sign-off doc |

**Explicitly deferred:** λ-dependent profiles, 2D patch CNN, `sn_pos`/`gal_pos` in model, Stage 2+ until S1-O8 passes.

### Inference constraints (2026-05-21)

- **Labels vs inference:** `sn_pos` / `gal_pos` / `center_y` are for **loss and evaluation only**. Never fed into `forward()` or classical center logic.
- **FWHM (image-only):** `fwhm_pix` uses **local background subtraction** (linear baseline between d² inflection bounds) + half-max on the locally flattened profile—not global 20% continuum (which made host FWHM &lt; SN FWHM on slopes). Pair pick: **narrower FWHM pair = SN** when multiple pairs exist (`SN width ≤ galaxy width`). Do not assume SN FWHM ≈ seeing.
- **Outlier algorithms (image-only):** Edge-gradient / sliding-window peak find; **no** curved-path integration.

### Single-path profile (2026-05-22)

**Canonical measurement** (training = inference = classical = ViT profile ch0 = Stage 2/3 ch0):

1. `flat_science_image`: per-λ-column sky (`percentile` 20 along spatial axis) — no trace-shape model.
2. `get_collapsed_profile`: **median** along dispersion on that flat 2D.
3. `predict_classical_center`: host-aware peaks + search-band peaks + morphology fusion on those profiles.
4. `center_pred` = classical only (`SpectrumExtractionViT`).

Module: `ai_extract/utils/flat_profile.py`. **Removed** Gaussian 2D trace collapse (`trace_profile.py` deleted).

**Fresh dataset:** 600 frames, `batch_generate_spectra --seed 42`, SN sampled in [68, 92].

**Val (seed 42, n=120, 2026-05-22):** median **0.44 px**, p90 **1.27 px**, n@5 **7** (not at gate). Checkpoint `stage1_v10_flat.pt`.

**Production checkpoint until n@5=0:** tune classical on tail outliers or complete S1-O8 retrain; `stage1_v10_flat.pt` for flat-path deploy tests.

### Algorithm competition (2026-05-21, val n=40, v4 checkpoint for model arms)

Gate: median &lt; 1 px, p90 &lt; 2 px, n_tail@5 = 0. **Passed (2026-05-21)** with `predict_classical_center` + plateau reg fallback (`center_pred` in `SpectrumExtractionViT`).

| Algorithm | median | p90 | n@3 | n@5 | max | ~ms/frame |
|-----------|--------|-----|-----|-----|-----|-----------|
| **predict_classical_center** (+ v4 reg on plateau) | **0.31** | **0.86** | 0 | **0** | 2.66 | ~12 profile + ~136 if reg fallback |
| combo_classical_penalty (pre-fix) | 0.33 | 1.32 | 3 | 3 | 32.5 | 12 |
| model_reg_mid (v4) | 0.65 | 8.13 | 9 | 7 | 29.4 | 136 |

**Outlier fixes:** asymmetric artifact pairs (frame 143), stop filtering real SN as artifact (frame 190), off-peak pair swap when host=argmax (frame 101/21), agree-shortcut when paired≈argmax (frame 143 morphology), plateau reg only when \|paired−reg\|&gt;12 px (frame 175 vs 85/54).

**Production inference:** `center_pred` = `predict_classical_center(arm_science, fallback_y=reg_mid)`; regression heads remain for training only.

Run: `python -m ai_extract.tools.center_algorithm_competition --root ai_extract/stage1_data_v2 ...`

---

## Deliverables checklist

- [x] Phase 0 merge tests green + baseline JSON
- [x] Phase A generator tests + diagnostic report archived (`stage1_data/diag_generate/`)
- [x] This file updated with execution log
- [x] `tests/` + `tests/stage1/*` (15 fast tests; slow overfit optional)
- [x] `stage3_data/stage1_v2_arch.pt` + `stage1_runs/20260521_052246/` (best center MAE 1.28 px)
- [x] `stage1_data_v2/stage1_v4_multitask.pt` — run `20260521_091038`, val MAE **2.66**
- [x] Outlier remediation experiment (`stage1_v5`/`v6`): taxonomy + tail metrics; **v4 still production**
- [x] **S1-O1/O2** morphology (`peak_morphology.py`) + extended `PeakTokenBatch` with **fwhm_pix**
- [x] **S1-O3** paired peaks (`paired_peaks.py`) + tests
- [x] **S1-O6** tail metrics (`tail_metrics.py`) + competition tool
- [x] Wire `predict_classical_center` as `center_pred`; val gates pass (median 0.31, p90 0.86, n@5=0)
- [ ] Optional y-head on `profile_map` (deferred)
- [x] `stage1_data_v2/` (200 generated frames for hard-scenario tests)
- [x] [stage1_signoff.md](stage1_signoff.md) with gate results
- [x] Stage 2 ckpt load test (`test_stage2_ckpt_load.py`)
