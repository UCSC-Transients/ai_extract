# aiextract

Kast-first **spectral extraction**, with synthetic-data generation and staged training experiments. The intended integration is a potential replacement for PypeIt's extraction method. This package does not infer source spectra through forward modeling and does not perform instrument calibration or scene reconstruction. Synthetic generation is separate training/test infrastructure.

The first usable release targets one explicitly selected point source per exposure, including a point source on a host galaxy. LRIS, all-object discovery, and general extended-source extraction are later work. This remains a research prototype: the science release criteria below have **not** been demonstrated by smoke training.

## Setup

Python 3.11 was used for validation. From this directory:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
ruff check ai_extract tools tests
```

`requirements-lock.txt` records the exact audit/repair validation environment. The package version ranges describe dependencies; they do not claim that every permitted combination has been tested. Project code uses the [BSD 3-Clause license](LICENSE) selected in the owner's GitHub repository. Retained scientific inputs have a separate [provenance inventory](docs/input_provenance_2026-12-07.json); their original distribution terms are not established by the project code license.

## Artifact workspace and reproducible synthetic training

Set an external writable workspace. Defaults use `~/.cache/aiextract`; nothing is generated inside the installed package.

```bash
export AIEXTRACT_WORKSPACE=/path/outside/checkout/aiextract-runs
python -m ai_extract.batch_generate_spectra --n 6 --seed 42 --output-dir "$AIEXTRACT_WORKSPACE/artificial_data"
python -m ai_extract.train_stage1 --epochs 1 --device cpu
python -m ai_extract.cache_trace_param_targets --random-trials 1 --coordinate-passes 1
python -m ai_extract.train_stage2 --epochs 1 --device cpu
python -m ai_extract.train_stage3 --epochs 1 --device cpu
```

This is a small execution check, not a useful trained model. Generation refuses to overwrite or append to an existing dataset. Choose a new directory for every dataset revision; `AIEXTRACT_DATA_ROOT` can select one independently of the run workspace. Dataset files and templates are hashed, and one immutable split is shared by every stage. Source and galaxy templates are separated across train/validation/holdout. The tiny example has only one validation and one holdout template family.

Stage 1 reports learned and classical centers separately. Stage 2 predicts trace-finder controls with complete fingerprinted cached supervision. The canonical Stage 3 trains direct centers and Legendre traces using the same dataset preprocessing. It can start from scratch; Stage 2 backbone transfer is optional and explicit.

Stages 4 and 5 remain **oracle-only synthetic experiments** using true geometry/context, not deployable extraction models:

```bash
python -m ai_extract.train_stage4 --epochs 1 --device cpu --oracle-training --skip-diags --train-steps-per-epoch 2
python -m ai_extract.train_stage5 --epochs 1 --device cpu --oracle-training --skip-diags
```

They require current-format initialization from the preceding supported stage. Old weights are incompatible with the corrected measurement/input contracts and are preserved externally rather than silently partially loaded. Supported stages save versioned weights and experiment metadata under the workspace. Stage 4/5 currently require batch size one. `--max-samples` must leave all three splits represented.

To evaluate trace gates:

```bash
python -m ai_extract.tools.residual_gate_eval --trace-param-model --fixed-center-label --no-holdout --max-diags 1
```

Label-center evaluation is explicitly an oracle diagnostic. Deployment-center evaluation requires `--deploy-center --center-checkpoint PATH`. Failed gates and unstable traces produce a nonzero exit status; a one-epoch smoke model is not expected to pass. Omitting `--no-holdout` explicitly opens the final holdout; do that only after model selection.

## Expanded diagnostics

The [72-object validation report](docs/expanded_validation_2026-12-07.md) records the current failures as well as the numerical fixes. Frozen one-epoch checkpoints do not meet the science requirements: Stage 5 passes a coarse 50-pixel relative-flux check for 12/72 objects, all isolated, but passes 0/72 at native-pixel resolution, and 58/72 exceed 5% residual host contamination in the synthetic counterfactual diagnostic. Stages 4/5 use oracle geometry/context here; these are not deployment results.

The local gallery is `diagnostics/extraction_validation_2026-12-07/index.html`, with a Stage 1–3 geometry summary and 216 per-object extraction figures for Stage 4, Stage 5, and a fixed baseline. This generated directory is ignored by Git. Each extraction figure shows both arms, aperture/background bands, profiles, all native spectral samples against independent truth, native and coarse relative residuals, background/host/noise contributions, and uncertainty checks. The report includes commands for `python -m ai_extract.tools.diagnose_extraction` and `python -m ai_extract.tools.diagnose_geometry` to reproduce it.

## Extraction interface

`ai_extract.extraction.extract_selected` accepts count-valued image, variance, bad-pixel mask, selected trace/target ID, background, and an optional measured spatial profile. It returns flux, variance/inverse variance, validity flags, trace, profile, background, weights, and measurement provenance. It never searches for a different target. Input arrays use **spatial rows and dispersion columns**; an eventual PypeIt adapter must translate axes and mask conventions explicitly.

```python
from ai_extract.extraction import extract_selected

result = extract_selected(
    image, variance, trace=selected_trace, target_id="selected-object",
    background=background, bad_mask=bad_pixels, profile=spatial_profile,
    method="optimal", ap_low=4.0, ap_high=4.0,
)
```

This example expects arrays supplied by the caller or upstream reduction. `optimal` returns integrated detector-profile flux; `sum` returns aperture flux. No wavelength or absolute flux calibration is performed. Uncertainty is conditional on the supplied background unless its propagated 1D variance is provided. Correlated detector-pixel noise is not yet supported. See [the measurement contract](docs/extraction_contract.md) for limitations and conventions.

## Science acceptance criteria

- Relative flux calibration error below 5% across the entire wavelength range, after one global scalar normalization; no absolute-flux-calibration acceptance metric.
- Fewer than 10% of objects with residual galaxy contamination above 5% of true extracted target flux.
- Fewer than 2% extraction failures compared with human extraction, with mutually unextractable cases identified separately.
- Zero observed wrong-object extractions on the frozen benchmark.

`ai_extract.validation.science_metrics` implements these gates. The wavelength binning and reference-noise treatment must be fixed before final evaluation. A small passing synthetic unit test does not certify these population criteria. PypeIt comparison, trained-model selection, and real Kast benchmarking remain later milestones.

## Project records

- [Recovery plan and current authorization](docs/plans/recovery_plan_2026-12-07.md)
- [Historical pre-repair audit](docs/audit_2026-12-07.md)
- [Cleanup and verification record](docs/repair_record_2026-12-07.md)

Historical documents are retained under `docs/archive/` and marked as historical in the cleanup record. The complete pre-repair source/data/weights snapshot and per-file checksums are outside the repository. The owner approved the initial project commit to [UCSC-Transients/ai_extract](https://github.com/UCSC-Transients/ai_extract) after reviewing the expanded diagnostics. Scientific release requirements remain unmet.
