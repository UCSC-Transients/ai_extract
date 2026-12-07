# Training workspace layout

Code for trainers lives here as Python modules (``*.py``). **Data and run artifacts** use subdirectories:

```
ai_extract/training/
  artificial_data/          # synthetic 2D FITS + CSV (see artificial_data/README.md)
  stage1/
    runs/<timestamp>/       # logs, plots, reports per Stage 1 train
    runs/<diag_name>/       # eval / outlier bundles (May 22+ era)
    runs/_gate_reports/     # JSON gate summaries
    checkpoints/            # .pt weights
  stage2/
    runs/<timestamp>/
    checkpoints/
    cache/                  # per_sample_trace_params.json, trace_finder_params.json
  stage3/
    runs/<timestamp>/
    checkpoints/            # stage3_center_trace.pt (joint center + trace)
  stage1_trainer.py         # … Python modules …
```

Defaults resolve via ``ai_extract.training.paths``.

**Legacy (pre–May 22, 2026):** old runs remain under ``ai_extract/stage1_data_v2/stage1_runs/`` for deletion once the current pipeline is signed off. Do not add new artifacts there.

## Stage 2

```bash
python -m ai_extract.cache_trace_param_targets
python -m ai_extract.train_stage2
python tools/residual_gate_eval.py --trace-param-model --fixed-center-label
```

Gate eval prints **`UNSTABLE obsXXXX: reason`** when apall cannot fit a trace (too few samples, off-chip, etc.) and lists them in `unstable_traces` in the JSON report.

## Stage 3 (center + trace)

Learn **center** and **Legendre trace** together; **freeze** width + `b_sample` heads. Init from Stage 2 backbone:

```bash
python -m ai_extract.train_stage3
```

Checkpoint: `training/stage3/checkpoints/stage3_center_trace.pt`  
Runs: `training/stage3/runs/<timestamp>/`

## Stage 4 (backgrounds only)

**Fixed** center + trace (init from Stage 3 checkpoint); train **width** and **background** only:

```bash
python -m ai_extract.train_stage4
```

Checkpoint: `training/stage3/checkpoints/stage4_spectrum.pt`
