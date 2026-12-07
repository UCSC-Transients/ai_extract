# Stage 1 outlier analysis
- dataset: /Users/rfoley/ai_extract/ai_extract/stage1_data_v2
- checkpoint: stage1_v4_multitask.pt
- val n=160 (seed=42, val_ratio=0.2)

## Primary metrics (use these, not mean/RMS)
- **median** max_err: **0.805 px**
- **p90** max_err: **7.287 px**
- **n_tail** (err >= 5 px): **25** / 160
- mean max_err (outlier-skewed): 2.347 px

- outlier threshold: max_err >= 3.0 px → 33 samples
- p90 tail slice: max_err >= 7.29 px → 16 samples
### All val (n=160)
- max_err: mean=2.347 median=0.805
- n_peaks: mean=1.331 median=1.000
- gal_sep: mean=19.729 median=17.017
- sn_gal_ratio: mean=0.301 median=0.155
- scenarios: mixed_flux_wide_sep=68, galaxy_trace_candidate=55, mixed_flux=30, gal_brighter_than_sn=7
- frac pred_jump_to_gal_peak: 0.62%
- frac brightest_peak_is_galaxy: 23.03%
- frac pred_closer_sn_than_gal: 95.00%

### Outliers (max_err >= 3.0) (n=33)
- max_err: mean=8.283 median=7.156
- n_peaks: mean=1.152 median=1.000
- gal_sep: mean=21.169 median=21.276
- sn_gal_ratio: mean=0.229 median=0.158
- scenarios: mixed_flux_wide_sep=15, galaxy_trace_candidate=13, mixed_flux=3, gal_brighter_than_sn=2
- frac pred_jump_to_gal_peak: 3.03%
- frac brightest_peak_is_galaxy: 34.48%
- frac pred_closer_sn_than_gal: 81.82%

### Inliers (max_err < 3.0) (n=127)
- max_err: mean=0.804 median=0.596
- n_peaks: mean=1.378 median=1.000
- gal_sep: mean=19.355 median=15.833
- sn_gal_ratio: mean=0.319 median=0.154
- scenarios: mixed_flux_wide_sep=53, galaxy_trace_candidate=42, mixed_flux=27, gal_brighter_than_sn=5
- frac pred_jump_to_gal_peak: 0.00%
- frac brightest_peak_is_galaxy: 20.33%
- frac pred_closer_sn_than_gal: 98.43%

### Top 10% errors (>= 7.29 px) (n=16)
- max_err: mean=11.623 median=10.790
- n_peaks: mean=1.125 median=1.000
- gal_sep: mean=21.216 median=20.979
- sn_gal_ratio: mean=0.286 median=0.120
- scenarios: mixed_flux_wide_sep=8, galaxy_trace_candidate=7, gal_brighter_than_sn=1
- frac pred_jump_to_gal_peak: 6.25%
- frac brightest_peak_is_galaxy: 38.46%
- frac pred_closer_sn_than_gal: 75.00%

## Failure-mode taxonomy (max_err >= 3.0 px)
- Explained (non-other): 27/33 (82%)
- **center_default**: n=23 mean_err=8.79 mean|pred-80|=1.64
- **other_large_err**: n=4 mean_err=4.15 mean|pred-80|=7.57
- **galaxy_lock**: n=3 mean_err=11.69 mean|pred-80|=7.23
- **wide_sep_host_dominated**: n=2 mean_err=7.60 mean|pred-80|=7.06
- **no_peaks_detected**: n=1 mean_err=4.28 mean|pred-80|=5.12

## Failure mode by scenario (outliers)
failure_mode            center_default  galaxy_lock  no_peaks_detected  other_large_err  wide_sep_host_dominated
scenario                                                                                                        
gal_brighter_than_sn                 2            0                  0                0                        0
galaxy_trace_candidate               7            3                  1                2                        0
mixed_flux                           3            0                  0                0                        0
mixed_flux_wide_sep                 11            0                  0                2                        2

## Error by scenario (val)
- **gal_brighter_than_sn**: n=7 mean_err=3.55 p90=9.90 jump_to_gal=0.0%
- **galaxy_trace_candidate**: n=55 mean_err=2.83 p90=9.48 jump_to_gal=1.8%
- **mixed_flux**: n=30 mean_err=1.28 p90=3.07 jump_to_gal=0.0%
- **mixed_flux_wide_sep**: n=68 mean_err=2.30 p90=8.52 jump_to_gal=0.0%

## Correlations with max_err (val)
- corr(max_err, gal_sep) = 0.011
- corr(max_err, sn_gal_ratio) = -0.086
- corr(max_err, n_peaks) = -0.129
- corr(max_err, sky_ratio) = 0.308
- corr(max_err, gal_width_pix) = -0.112

## Multi-peak cases (n_peaks >= 2)
- n=60; pred closer to galaxy than SN: 1 (1.7%)
- mean err when pred@galaxy: 11.61 px
- mean err when pred@SN: 1.90 px

## Classical baseline on val
- mean classical_err: 8.210 px
- mean model max_err: 2.347 px
- classical beats model on 89/160 val frames

## Recommended mitigations (from patterns)
1. **Peak hints**: prominence-ranked peaks (not brightness top-k); chip-center distance prior in classical scorer.
2. **Scenario oversampling**: upweight hard generator scenarios during synthetic training only.
3. **Classical distillation**: train to match `find_best_trace_classical` (multi-peak scoring, no sn_pos/gal_pos at inference).
4. **Heatmap / multi-peak head (Stage 1b)**: classify among detected peaks using morphology, not regression to leaked positions.
5. **Wavelength-local profiles**: sub-band profiles so one λ chunk cannot dominate host continuum.

## Worst 10 val cases
  max_err               scenario   gal_sep  sn_gal_ratio  n_peaks    true_y    pred_b    sn_pos    gal_pos  pred_closer_sn_than_gal
16.947525    mixed_flux_wide_sep 15.556368      0.311243        2 65.000000 81.812469 65.000000  49.443632                     True
16.320831 galaxy_trace_candidate 22.291584      0.060865        2 65.000000 81.208763 65.000000  42.708416                     True
15.393364   gal_brighter_than_sn  3.633885      0.036385        1 66.368378 81.631523 66.368379  62.734494                     True
14.022827 galaxy_trace_candidate 17.642799      0.004797        1 81.467766 67.444939 81.467766  63.824968                    False
13.205833    mixed_flux_wide_sep 26.378039      0.253833        0 95.000000 81.794167 95.000000  68.621961                     True
11.607971 galaxy_trace_candidate 12.777342      0.082396        2 95.000000 83.392029 95.000000  82.222658                    False
11.467415    mixed_flux_wide_sep 43.286824      0.219805        2 70.358528 81.692245 70.358529  27.071704                     True
11.247154    mixed_flux_wide_sep 13.452043      0.975257        0 92.718369 81.471214 92.718371  79.266328                    False
10.333313 galaxy_trace_candidate 24.847652      0.023891        1 71.466942 81.668236 71.466944  96.314596                     True
10.219391    mixed_flux_wide_sep 19.852746      1.728071        1 91.962204 81.742813 91.962204 111.814949                     True
