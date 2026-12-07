# Expanded synthetic diagnostics — 2026-12-07

The expanded run does **not** confirm scientific readiness. Stage 4 passes the coarse 50-pixel relative-flux check for 11/72 objects; Stage 5 and a fixed extraction baseline each pass 12/72. At native-pixel resolution, all three methods pass 0/72. All coarse-bin passing objects are isolated sources. Both learned stages exceed 5% residual host contamination for 58/72 objects in the matched counterfactual diagnostic. All 216 extractions are numerically finite, which is a separate and much weaker result.

These are frozen **one-epoch smoke checkpoints**, not newly trained science models. The run diagnoses current behavior; it does not establish that ViT or any other architecture cannot work. No holdout data were opened, no real Kast data were evaluated, and no Git operations or publication occurred.

## Where the output lives

- Gallery: `diagnostics/extraction_validation_2026-12-07/index.html` from the repository root (`/Users/rfoley/ai_extract`).
- Extraction summary: `summary.png`; geometry summary: `geometry_summary.png` in that directory.
- Per-object figures: `obs0001_stage4.png` through `obs0072_stage5.png`, plus `*_fixed_baseline.png`: 216 figures total. Each now has blue/red full input images, images after subtracting the fitted background, aperture/background bands, spatial profiles, all 1,200 spectral samples per arm against independent truth, native and coarse relative residuals, an error budget, and uncertainty residuals. The error-budget curves remain explicitly interpreted as 50-pixel means.
- Start with `obs0002_stage5.png` for an isolated source passing only the coarse-bin check and `obs0038_stage5.png` for a nuclear-source failure. The latter exposes a large host residual despite accurate supplied geometry.
- Numerical products: matching compressed NPZ spectra/error budgets, `metrics.csv`, `records.jsonl`, `geometry_metrics.csv`, summary JSON files, and `protocol.json`.

The generated gallery and preserved weights are ignored by Git. Compact results and provenance are retained in [the accompanying JSON](expanded_validation_2026-12-07.json), so the proposed public source tree contains evidence without the generated diagnostic images and arrays. The obsolete first diagnostic attempt was removed from the checkout after retaining its failure records in `/private/tmp`.

## Plot and metric presentation correction

The user correctly identified misleading presentation in the first gallery. Its first image displayed `science − true host − true sky`, removing the galaxy by construction, while its spatial profile displayed the full image. The simulated galaxy was present in the input FITS data; it was hidden in the image panel. The corrected plots show the full input and a separate subtraction of the **fitted** background. Image color scales are labeled and use per-panel asinh stretches.

The former spectrum panel showed only 24 means per arm, each combining 50 native pixels (roughly 85 Å in blue and 163 Å in red). This suppressed noise and narrow structure. The corrected spectrum panel displays all 1,200 samples and their conditional uncertainties; the residual panel overlays the native errors and the coarse-bin means. The true-background control is explicitly distinct from the model extraction.

The previous `success` flag meant finite numerical output, and `failures=0` counted only numerical failures. Neither meant that the 5% check passed. Summary output now names `numerical_failures`, `relative_failures`, and `native_relative_failures` separately. Every object title reports both resolution checks in percent, and the gallery states that science requirements are not demonstrated.

An independent recomputation from all 216 saved spectra agrees with every original coarse pass/fail flag. Two fixed-baseline cases have nonpositive global normalization and remain unavailable/failing. At native resolution, **zero objects pass a strict 5% bound at every pixel**. For example, Stage 5 `obs0002` has 0.81% maximum error after 50-pixel binning but 22.37% at native resolution. This does not by itself establish calibration bias: the native check includes measurement noise and takes the maximum over 2,400 samples. The coarse result likewise cannot establish full-resolution accuracy.

The data are not uniformly high-S/N: for Stage 5, each object's median target S/N per native pixel ranges from 20–97 in isolated cases, 7–24 in faint-on-host cases, and 4–15 in nuclear cases, using the true-background control's conditional errors. Inspection of noiseless component totals gives host/target ratios 5, 50 and 100 for the offset, faint-on-host and nuclear regimes. The generator adds these galaxy components to the detector images. Across all 144 arms, `(input − source − host − sky) / sqrt(variance)` has RMS 0.996–1.005 after excluding masked cosmic rays, consistent with the prescribed noise; the galaxy was not omitted from the input. Noise- and resolution-aware science acceptance remains to be specified explicitly before the final benchmark.

## Protocol and interpretation

Seed 9042 generated 72 fresh objects: 12 each of isolated sources, offset hosts, faint sources on hosts, nuclear sources, tilted sky, and masked cosmic rays. Each has two native 160 × 1200 detector arrays. Parameters span three target count scales, three seeing values, two host widths, random centers and curved traces, and different source/host contrasts. The cosmic-ray group contains 80 injected masked events per arm. All cases use the same one source template and one galaxy template from the existing validation pool. This explores geometry, contrast and noise; it is **not spectral-template generalization**. The deliberately balanced challenge suite is not a representative population from which real failure rates can be estimated.

Stage 4 and Stage 5 use their actual predicted background bands and apertures with the actual `run_apall` extraction. The fixed baseline uses ±6-pixel apertures and background bands at −25:−15 and 15:25 pixels. All three receive true trace and seeing; learned stages also receive oracle scenario context. This separates extraction/background errors from geometry errors but cannot establish deployable performance or the wrong-object rate.

The original coarse diagnostic uses one global scalar across both arms and 50-pixel bins, fixed before evaluation, with every bin included. A coarse pass requires less than 5% error in every bin. This bin size was selected by the agent, not agreed as the final release criterion. Native-pixel results are now reported alongside it, with one global scalar fitted across both arms at that resolution. No wavelength samples are discarded in either calculation. No absolute-flux-calibration acceptance metric is imposed. Individual noisy spectra can fail this maximum-error criterion even with an unbiased extractor; a final science benchmark still needs its declared reference-noise treatment.

Host contamination is the integrated absolute residual host contribution divided by integrated absolute true target flux. The contribution is measured by removing the known synthetic host while keeping the target, detector-noise realization, masks, extraction weights and sample bands fixed, and refitting only the empirical background. Because background fitting is nonlinear, this is a defined matched counterfactual attribution, not an independently observable real-data contamination measurement. Synthetic component images are used only for validation; no forward-modeling inference was added to the extractor.

## Results

- **Stage 4:** 72/72 finite extractions; 11/72 coarse 50-pixel passes; 58/72 above 5% host contamination.
- **Stage 5:** 72/72 finite extractions; 12/72 coarse 50-pixel passes; 58/72 above 5% host contamination. All 12 isolated cases pass; all 60 host-containing cases fail even the coarse 50-pixel check.
- **Fixed baseline:** 72/72 finite extractions; 12/72 coarse 50-pixel passes; 60/72 above 5% host contamination.
- **True-background control:** coarse 50-pixel passes increase to 43/72, 51/72 and 54/72 respectively. Median residual RMS divided by supplied conditional uncertainty is 0.999, 0.996 and 0.997, close to the expected value of one. These error bars exclude uncertainty from estimating the background, trace and profile. Remaining control failures include faint-source noise; they are not silently dropped.
- **Geometry:** Stage 1 learned centers have a median worst-arm error of 8.54 pixels, and 71/72 exceed one pixel. The classical combined-center baseline has median error 0.83 pixels, with 32/72 above one pixel; its combined-center statistic is not identical to the learned worst-arm statistic. Stage 2 produces unstable traces for 15/72 objects with the true center and 24/72 with the learned center. Stage 3 has median per-object trace p90 error 9.74 pixels, with all 72 above one pixel. Unstable cases remain in the denominators.

The Stage 1 predictions cluster near the image midpoint rather than following the selected source. The host-case plots show empirical background estimates missing the host light beneath the target. Supplying the true background sharply reduces extraction errors, so background estimation is a major limitation even before fixing learned geometry. Choosing aperture widths and background bands around the current estimator is not sufficient evidence of successful host removal.

## Fixes and verification

The expanded run exposed three numerical problems, now repaired in `simple_apall.py`:

1. Convert the FITS image to float64 before subtraction so bright backgrounds do not erase faint residual precision through float32 rounding.
2. Exclude nonfinite masked background samples before binning; otherwise one masked value can poison an entire background bin or column.
3. Pair median-binned background flux with median-binned coordinates. Mean coordinates were inconsistent with median flux after masking and could bias even a linear background.

An optional `diagnostics` dictionary exposes the actual extraction internals without changing the existing three-value return. Three regression tests cover masked source/background samples, faint residuals on a bright background, and finite/coarse-bin passes coexisting with 20% native-pixel errors. After the plotting/metric clarification, the complete source suite passes **190 tests, with two fitting warnings**, in 52.54 s (the preceding numerical-fix snapshot passed 189). Undefined-name lint checks pass. Each of the 216 diagnostic extractions also checks agreement with the pure measurement API and closure of the source/background/noise error budget. These new changes were tested from the source checkout; the earlier installed-wheel smoke results describe the preceding snapshot.

## Reproduction and next work

The exact evaluated checkpoint copies are preserved locally under `.artifacts/diagnostic_checkpoints/`; their hashes appear in the JSON provenance. They are intentionally not public trained-model deliverables. Original generated inputs are at `/private/tmp/aiextract-expanded-data-9042`; the generator can recreate them. From the repository root, use new empty output/data directories:

```bash
python -m ai_extract.tools.diagnose_extraction \
  --generate --seed 9042 --replicates 12 --workers 4 \
  --root /private/tmp/aiextract-diagnostics-repeat \
  --output diagnostics/repeat \
  --stage4 .artifacts/diagnostic_checkpoints/stage4.pt \
  --stage5 .artifacts/diagnostic_checkpoints/stage5.pt
python -m ai_extract.tools.diagnose_geometry \
  --root /private/tmp/aiextract-diagnostics-repeat \
  --output diagnostics/repeat \
  --stage1 .artifacts/diagnostic_checkpoints/stage1.pt \
  --stage2 .artifacts/diagnostic_checkpoints/stage2.pt \
  --stage3 .artifacts/diagnostic_checkpoints/stage3.pt
```

Use the pinned environment in `requirements-lock.txt`. Without the local checkpoints, first produce compatible smoke checkpoints using the training commands in the README and supply their paths; those would be a different experiment.

The recovery plan now places an extraction-only empirical-background comparison before further band/aperture optimization. In parallel with that research priority, the intended 1D curriculum needs meaningful training and selected-target conditioning, followed by 2D evaluation using estimated geometry and context available at inference. Preserve these difficult cases as regression diagnostics, add independent template families, and reserve the untouched holdout for final model selection. Human-relative failures and zero wrong-object successes remain unassessed release requirements.
