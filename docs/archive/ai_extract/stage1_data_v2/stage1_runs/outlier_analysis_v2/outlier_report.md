# Stage 1 outlier analysis
- dataset: /Users/rfoley/ai_extract/ai_extract/stage1_data_v2
- checkpoint: stage1_v2_arch.pt
- val n=40 (seed=42, val_ratio=0.2)
- outlier threshold: max_err >= 3.0 px → 15 samples
- p90 tail: max_err >= 7.75 px → 4 samples
### All val (n=40)
- max_err: mean=3.408 median=1.860
- n_peaks: mean=1.250 median=1.000
- gal_sep: mean=16.657 median=14.277
- sn_gal_ratio: mean=0.199 median=0.112
- scenarios: mixed_flux_wide_sep=16, galaxy_trace_candidate=13, mixed_flux=7, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 2.50%
- frac brightest_peak_is_galaxy: 16.67%
- frac pred_closer_sn_than_gal: 90.00%

### Outliers (max_err >= 3.0) (n=15)
- max_err: mean=7.359 median=6.161
- n_peaks: mean=1.200 median=1.000
- gal_sep: mean=18.334 median=19.098
- sn_gal_ratio: mean=0.175 median=0.154
- scenarios: mixed_flux_wide_sep=7, galaxy_trace_candidate=5, mixed_flux=2, gal_brighter_than_sn=1
- frac pred_jump_to_gal_peak: 6.67%
- frac brightest_peak_is_galaxy: 36.36%
- frac pred_closer_sn_than_gal: 73.33%

### Inliers (max_err < 3.0) (n=25)
- max_err: mean=1.037 median=0.959
- n_peaks: mean=1.280 median=1.000
- gal_sep: mean=15.650 median=13.258
- sn_gal_ratio: mean=0.213 median=0.106
- scenarios: mixed_flux_wide_sep=9, galaxy_trace_candidate=8, mixed_flux=5, gal_brighter_than_sn=3
- frac pred_jump_to_gal_peak: 0.00%
- frac brightest_peak_is_galaxy: 8.00%
- frac pred_closer_sn_than_gal: 100.00%

### Top 10% errors (>= 7.75 px) (n=4)
- max_err: mean=12.138 median=9.724
- n_peaks: mean=1.250 median=1.500
- gal_sep: mean=22.053 median=20.567
- sn_gal_ratio: mean=0.163 median=0.098
- scenarios: mixed_flux_wide_sep=2, galaxy_trace_candidate=2
- frac pred_jump_to_gal_peak: 25.00%
- frac brightest_peak_is_galaxy: 66.67%
- frac pred_closer_sn_than_gal: 50.00%

## Error by scenario (val)
- **gal_brighter_than_sn**: n=4 mean_err=1.71 p90=3.73 jump_to_gal=0.0%
- **galaxy_trace_candidate**: n=13 mean_err=4.35 p90=7.87 jump_to_gal=7.7%
- **mixed_flux**: n=7 mean_err=2.17 p90=5.55 jump_to_gal=0.0%
- **mixed_flux_wide_sep**: n=16 mean_err=3.61 p90=8.10 jump_to_gal=0.0%

## Correlations with max_err (val)
- corr(max_err, gal_sep) = 0.246
- corr(max_err, sn_gal_ratio) = -0.080
- corr(max_err, n_peaks) = -0.039
- corr(max_err, sky_ratio) = 0.224
- corr(max_err, gal_width_pix) = -0.414

## Multi-peak cases (n_peaks >= 2)
- n=13; pred closer to galaxy than SN: 1 (7.7%)
- mean err when pred@galaxy: 20.91 px
- mean err when pred@SN: 2.88 px

## Classical baseline on val
- mean classical_err: nan px
- mean model max_err: 3.408 px
- classical beats model on 0/40 val frames

## Recommended mitigations (from patterns)
1. **Peak hints**: replace brightness top-k with prominence-ranked peaks; optionally encode distance to chip mid or to `sn_pos` when available at train time.
2. **Penalty / aux loss**: when `n_peaks>=2`, add hinge loss if prediction is closer to `gal_pos` than `sn_pos` (synthetic labels only).
3. **Scenario oversampling**: upweight `galaxy_trace_candidate` and `gal_brighter_than_sn` in the train loader.
4. **Classical distillation**: auxiliary head matching `find_best_trace_classical` on edge-collapsed profile for hard frames.
5. **Wavelength-local profiles**: ensure sub-band profiles used in ViT are not dominated by host continuum in one λ chunk.

## Worst 10 val cases
  max_err               scenario   gal_sep  sn_gal_ratio  n_peaks    true_y    pred_b    sn_pos    gal_pos  pred_closer_sn_than_gal
20.908890 galaxy_trace_candidate 32.131791      0.016071        2 65.000000 85.696854 65.000000  97.131791                    False
10.956833    mixed_flux_wide_sep 21.674718      0.129534        0 70.447334 81.117111 70.447335  92.122052                     True
 8.492142    mixed_flux_wide_sep 14.947702      0.439098        1 89.743279 81.251137 89.743279  74.795577                    False
 8.194138 galaxy_trace_candidate 19.459530      0.066000        2 65.097534 73.291672 65.097537  84.557067                     True
 7.700432    mixed_flux_wide_sep 24.608415      0.200998        0 73.733650 81.150223 73.733650  98.342065                     True
 7.378441    mixed_flux_wide_sep 37.484660      0.164042        0 88.562416 81.183975 88.562413 126.047074                     True
 6.554535 galaxy_trace_candidate  6.473732      0.013387        1 86.157501 79.602966 86.157498  79.683765                    False
 6.160988 galaxy_trace_candidate 19.098254      0.025675        3 78.180229 72.445297 78.180228  59.081973                     True
 5.577721             mixed_flux  4.185495      0.367645        0 75.807175 81.093597 75.807177  71.621682                     True
 5.527893             mixed_flux  0.509140      0.234756        1 95.000000 89.756775 95.000000  95.509140                     True
