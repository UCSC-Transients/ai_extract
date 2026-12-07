# Supported synthetic training workflow

Current as of 2026-12-07. See the root [README](../../README.md) for installation, executable commands, extraction conventions, and science acceptance criteria.

Training code is installed with the package. Generated data, caches, checkpoints, and runs live outside the checkout under `AIEXTRACT_WORKSPACE` (default `~/.cache/aiextract`). `AIEXTRACT_DATA_ROOT` optionally selects a separate dataset. A workspace contains `artificial_data/` and `stage1/` through `stage5/`, each with `runs/`, `checkpoints/`, and `cache/` as needed. Old in-package paths and the absolute `artificial_data` symlink are no longer supported.

Generate a new, explicitly seeded dataset into an empty directory. Its `dataset.json` fingerprints the generated files and input templates. All stages reuse the same template-disjoint `splits.json`; changing a trainer seed never reshuffles the holdout. Do not edit sealed CSVs or append observations. Regime annotations are computed in memory.

1. Stage 1 trains learned centers; learned and classical metrics are separate. Default checkpoint: `stage1/checkpoints/stage1_center_best.pt`.
2. Build the Stage 2 trace cache for every observation. Training rejects stale fingerprints, missing targets, and malformed targets. Stage 2 predicts per-arm trace-finder parameters. Default checkpoint: `stage2/checkpoints/stage2_trace_params.pt`.
3. Canonical Stage 3 trains direct centers and Legendre trace coefficients using the same four-channel preprocessing. It starts from scratch unless an initialization checkpoint is explicitly supplied. Background and aperture heads are frozen. Default checkpoint: `stage3/checkpoints/stage3_center_trace.pt`.
4. Stage 4 is an **oracle-only synthetic background-sampling experiment**, initialized from Stage 3 and using true geometry/context. It requires `--oracle-training`, keeps the aperture width fixed, and trains background sampling. Larger batches and ineffective geometry-unfreeze options are rejected. The unwhitened sky-RMS objective is disabled. Default checkpoints: `stage4/checkpoints/stage4_bsample.pt`, with separately named best-objective and best-background snapshots.
5. Stage 5 is an **oracle-only synthetic aperture experiment**, initialized from the Stage 4 best-background snapshot. It requires `--oracle-training`. Continuous aperture coverage supports finite-difference gradients; the full configured objective governs optimization and best-checkpoint selection. Flux consistency in detector units is a training regularizer, not an absolute-calibration release metric. Default checkpoint: `stage5/checkpoints/stage5_aperture.pt`.

Stages 4/5 support batch size one. They are not deployment models and do not establish target identification or contamination performance. The pure array extraction API in `ai_extract.extraction` accepts measured/supplied profiles, traces, backgrounds, masks, and variances without reading synthetic truth or doing forward modeling.

Checkpoints carry architecture, preprocessing, measurement, instrument/mode, dataset/split identity, and configuration. Old bare weights are rejected. Intentional Stage 2 backbone transfers are explicitly validated; there is no silent partial restore or automatic warm start from an old output file.

Run trace gates with `python -m ai_extract.tools.residual_gate_eval`. Use `--trace-param-model --fixed-center-label --no-holdout` for the Stage 2 oracle-center diagnostic. Deployment-center evaluation requires a current Stage 1 `--center-checkpoint` and `--deploy-center`. Empty, unstable, or failing evaluations exit unsuccessfully. The Stage 2 wrapper propagates that failure. A smoke-trained model is not expected to pass science or trace gates.

Stage 4 leaves the holdout closed by default; `--holdout-diags` explicitly opens it. The standalone trace evaluator opens it unless `--no-holdout` is supplied. Freeze model selection before final holdout evaluation. Plot suppression never suppresses validation statistics.

Historical plans, plots, and performance reports describe superseded data/weights. Preserved documents are under `docs/archive/`; the full original tree is in the external recovery archive recorded in the cleanup manifest. Their numerical results are not current validation evidence.
