# Stage 3 runs (center + trace)

Stage 3 trains **center and Legendre trace** heads. **Width and background (`b_sample`) are frozen**; extraction still uses the model’s current width/background predictions as fixed aperture settings.

```bash
python -m ai_extract.train_stage3
# same as: python -m ai_extract.train_stage3 --training-stage 3
```

Init: `stage2/checkpoints/stage2_trace_params.pt` (ViT backbone).  
Output: `stage3/checkpoints/stage3_center_trace.pt` plus `runs/<timestamp>/`.

Stage 4 (backgrounds only) is separate: `python -m ai_extract.train_stage4`.
