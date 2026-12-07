# Authorized repair and cleanup record — 2026-12-07

This records the implementation following the initial audit. Scope: plan A–C and repository cleanup/preparation from D, for Kast synthetic training and extraction alone. The user authorized these changes and explicitly withheld commit approval. No Git repository was initialized, and nothing was committed, pushed, or published.

**Subsequent expanded validation:** the [72-object diagnostic report](expanded_validation_2026-12-07.md) adds informative Stage 4/5 output, exposes science failures, and records three further numerical fixes. The current suite passes 190 tests after the diagnostic presentation correction; the 187-test and wheel results below describe the earlier repair snapshot. The source/publication inventories have been refreshed for the expanded diagnostic pass.

The accepted galaxy-contamination definition is residual host flux relative to true extracted target flux. The first release is one selected point source, including a point source on a host galaxy. LRIS, detailed Kast FITS work, real-data benchmarking, PypeIt integration, and architecture selection remain later milestones. No forward modeling was added to the extraction interface.

## Publication authorization update

After reviewing the corrected diagnostics, the owner approved the initial project commit and supplied `https://github.com/UCSC-Transients/ai_extract`. Its existing initial commit contains the owner-selected BSD 3-Clause license. The earlier no-commit statements below describe the audit/repair phase. Historical document exclusions in `.gitignore` were corrected before staging; generated data, diagnostics and checkpoints remain excluded. Scientific-input provenance limitations remain documented separately from the project code license.

## Repair outcome

The source now has one supported Stage 3 trainer and one preprocessing contract. The missing `center1d`/`Subset` references and test import collisions are fixed. Stage 1 checkpoint selection measures learned predictions; a separate classical baseline no longer substitutes for learned performance. Stage 2 rejects missing, stale, malformed, or incomplete trace-target caches. A regenerated six-observation cache was exercised through training.

Synthetic datasets are explicitly seeded, immutable, and fingerprinted with their input templates. One template-disjoint train/validation/holdout manifest is shared across stages. Reusing a trainer seed cannot reshuffle the holdout. Regime annotations stay in memory; training no longer appends tough examples or rewrites sealed labels. Dataset mutation and inconsistent split assignments fail visibly.

Versioned checkpoints identify architecture, preprocessing, measurement convention, instrument/mode, dataset/split identity, and configuration. Restores validate tensor keys/shapes before changing model weights. Bare historical weights and incompatible bundles are rejected. Stage 2 backbone transfer is an explicit operation. Evaluation cannot silently use missing/random weights. Oracle checkpoints are rejected by deployment loading.

Stages 4 and 5 require explicit oracle mode because their training context still contains truth unavailable at inference. Unsupported batches and ineffective geometry-unfreeze options are rejected. Stage 5 finite differences, objective weights, and best-checkpoint selection now agree; continuous aperture coverage avoids an initially saturated/discrete aperture. Negative extracted flux is penalized instead of silently excluded. Unusable measurements are counted, and validation failures cannot win checkpoint selection by dropping difficult objects. Stage 4's raw sky-RMS ratio objective is disabled pending a justified noise-normalized replacement. Plot suppression no longer erases its validation summary, and the holdout stays closed by default.

Trace evaluation forwards the selected mode and center checkpoint, uses the shared split, retains unstable cases in the denominator, and fails for empty/unstable/unsuccessful evaluations. CLI JSON encodes unavailable numbers as null. The Stage 2 wrapper propagates evaluator failure and leaves the holdout closed. The evaluator is installed in the package, with a thin source-checkout wrapper.

## Extraction and simulator contracts

`ai_extract.extraction.extract_selected` operates on supplied native detector arrays, variance, bad-pixel mask, selected trace/target ID, background, and spatial profile. It never reselects a target and never reads synthetic truth. It returns flux, variance/inverse variance, validity, trace/profile/background, extraction weights, and measurement metadata. The target-lock test includes a brighter neighbor; this does not prove that an upstream supplied trace identifies the correct source in all cases.

Optimal extraction now estimates integrated detector-profile flux rather than mislabeled peak amplitude. Sum extraction is a fractional-pixel aperture sum. Masks, negative flux, detector boundaries, and variance propagation have explicit behavior. The arbitrary factor-of-20 uncertainty scaling is gone. Noise tests include independent analytic injections and repeated realizations. Uncertainty remains conditional on supplied background/profile/trace unless additional propagated background variance is provided; general pixel covariance is not implemented.

The generator writes independent target spectra plus separate source/host/sky components, variance, and masks. It uses normalized pixel-integrated profiles, consistent detector-count scaling, Poisson components, and signed zero-mean read noise. It no longer obtains target acceptance truth through the extraction helper. `snr` is retained only as legacy metadata. The old identical Keck/Kast sky duplicate was removed; the Kast template remains a simplified simulation input. This generator is training infrastructure, not an inference-time forward-modeling extractor.

The new science-metric functions encode the accepted thresholds: relative flux error below 5% over the entire declared range with one global normalization; fewer than 10% of objects above 5% host contamination relative to target flux; fewer than 2% failures on human-extractable cases; and zero wrong-object successes. No absolute flux calibration release metric was introduced. Passing execution/unit tests does not demonstrate those population thresholds.

## Preservation and cleanup

Recovery archive: `/Users/rfoley/ai_extract_recovery/20261207-pre-repair/source`.

The archive contains 48,104 pre-repair files, totaling 11,084,836,721 bytes. Its sibling `manifest.jsonl` records per-file checksums. Its sibling `cleanup-manifest.jsonl` records each cleanup action, reason, and document destination. The compact repository index is [cleanup_manifest_2026-12-07.json](cleanup_manifest_2026-12-07.json). [The changed-source index](implementation_changes_2026-12-07.json) identifies the modified/new Python files (60 at the initial repair snapshot, with subsequent diagnostic changes now included); [the proposed publication inventory](publication_manifest_2026-12-07.json) records the final checkout contents.

Cleanup removed 47,819 archived files (11,075,955,402 bytes) from the working tree, including 67 unreachable legacy Python files. These include obsolete CNN/CMA scripts, conflicting trainers/evaluators, unused helpers, generated datasets, caches, weights, plots, bytecode, and the absolute data symlink. Required templates and an intentional small historical synthetic tracing fixture remain. Unique supported test coverage was retained or migrated.

All 133 documents found inside removed artifact trees were moved to `docs/archive/` with their original relative locations preserved. Existing documents under `docs/` remain. Historical plans are explicitly labeled as superseded; archived metrics are not current validation evidence. Immediately after cleanup the tree contained 318 files and 9,578,878 bytes, before the final verification/documentation additions.

Package metadata uses the preferred distribution name `aiextract`; imports remain `ai_extract`. The root README documents clean setup, generation, every supported training smoke path, trace evaluation, and selected-source array extraction. Generated artifacts default outside the package. Dependency ranges are separated from development tools; `requirements-lock.txt` records the exact macOS Python 3.11 validation environment. CI is configured for installation, tests, undefined-name checks, and a bounded synthetic pipeline; hosted CI has not run because there is no approved repository or commit.

## Verification

- **187 tests passed** under the documented default pytest collection, including the functional learning test, independent measurement tests, provenance/checkpoint rejection, evaluator CLI forwarding, and wrapper failure propagation. Runtime: 42.48 seconds in the final full-suite run.
- The active-code undefined-name check (`ruff`, F821) passed. Static import inspection found no undeclared nonstandard runtime packages in the retained Python source.
- Built a wheel and installed it, with pinned dependencies, in a fresh Python 3.11.11 environment. Imports and the complete smoke sequence were run from `/private/tmp`, outside the source tree. Package imports resolve to the installed wheel.
- A six-observation seed-42 dataset produced four training, one validation, and one unopened holdout observation. Generation, complete trace-cache creation, Stages 1–5, and standalone evaluation each exited zero. The Stage 2 label-center gate covered one validation observation with pooled p90 residual 0.0418 pixels; this is an oracle-center execution check, not scientific signoff. Stage 1's learned one-epoch p90 was 5.433 pixels, illustrating why a smoke run is not a trained-model release.
- Tests also force empty/unstable evaluations to fail and verify nonzero CLI/wrapper exits. The old false-success paths are not inferred correct merely from the successful smoke sample.
- Two warnings remain in the tests: adaptive-quadrature roundoff in a synthetic background diagnostic, and unconstrained fit covariance on the deliberately flat classical-profile fixture. Tests assert their intended behavior; neither warning certifies calibrated scientific uncertainties. Stage 4's finite-difference/background diagnostics remain comparatively slow.
- All 133 relocated documents were byte-compared with the recovery archive. Current package Python files were byte-compared with the final built wheel. No symlinks or generated data/weights remain in the checkout; build caches were removed after verification.

The final checkpoint-failure accounting adjustments also passed a second installed-wheel Stage 4/5 smoke run. Both stages exited zero; validation retained one requested sample with zero failures, and the holdout remained closed. See [the compact verification summary](verification_2026-12-07.json) for exact results and hashes.

Local evidence is kept outside the proposed checkout under `/private/tmp/aiextract-wheel-smoke`, `/private/tmp/aiextract-wheel-final` and `/private/tmp/aiextract-repair-tests-*.log`. These temporary execution artifacts are not the durable original recovery archive. Compact final results are retained in this document and the verification summary JSON.

## Remaining work and approval boundary

A runnable research package is not yet a usable, scientifically validated trained extractor. The next authorized planning milestones are the selected-source synthetic curriculum and honest classical/CNN/ViT comparisons, followed by a vetted Kast benchmark and PypeIt adapter. Keep cosmic rays, curved traces, tilted sky, faint targets on structured hosts, and uncertainty coverage in those comparisons. Stage 4/5 truth-conditioned results cannot establish deployment performance. Median subtraction is only a localization representation; count-valued pixels and supplied noise products remain the extraction inputs.

Before an initial public commit, the owner must select a code license and confirm provenance/redistribution rights for the retained templates. [The input inventory](input_provenance_2026-12-07.json) records hashes and what is actually known; filenames are not treated as licenses or verified attribution. No real Kast example files are bundled. The preferred GitHub name is `UCSC-Transients/aiextract`, with `ai_extract` as fallback; availability and repository creation are deferred to explicit approval.

The accepted science thresholds have not been demonstrated on trained models or real data. No claim of ViT superiority, calibrated real-data error bars, or drop-in PypeIt compatibility is made.
