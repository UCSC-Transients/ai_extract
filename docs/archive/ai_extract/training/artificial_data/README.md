# Artificial (synthetic) training data

Generated 2D spectrograph frames and supervision tables. **No training run outputs** belong here — use `../stage1/runs/` or `../stage2/runs/`.

```
artificial_data/
  input_params.csv       # index: image paths, center_y, seeing, …
  spectra/               # 2D FITS (obs####b.fits, obs####r.fits)
    labels.csv           # trace coeffs, center_y, scenario, …
  truth_spectra/         # 1D truths: SN aperture flux, gal_ap, bg FITS
    obs####b.txt          # noiseless SN in 1px object aperture (PSF fudge included)
    obs####b_galap_w1.0.txt  # noiseless galaxy in same aperture (analytic)
    obs####b_bg.fits      # noiseless expected galaxy+sky 2D (for bg MSE)
  labels/                # per-obs FITS from generator (optional duplicate channel layout)
```

Regenerate with `ai_extract.synthetic.generate` (set `output_dir` to this directory).
