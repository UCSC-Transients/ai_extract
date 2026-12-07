# Stage 1 outlier analysis
- dataset: /Users/rfoley/ai_extract/ai_extract/stage1_data_v2
- checkpoint: stage1_v6_tail.pt
- val n=40 (seed=42, val_ratio=0.2)

## Primary metrics (use these, not mean/RMS)
- **median** max_err: **2.024 px**
- **p90** max_err: **7.725 px**
- **n_tail** (err >= 5 px): **9** / 40
- mean max_err (outlier-skewed): 3.685 px

- outlier threshold: max_err >= 3.0 px → 13 samples
- p90 tail slice: max_err >= 7.72 px → 4 samples
### All val (n=40)
- max_err: mean=3.685 median=2.024
- n_peaks: mean=1.250 median=1.000
- gal_sep: mean=16.657 median=14.277
- sn_gal_ratio: mean=0.199 median=0.112
- scenarios: mixed_flux_wide_sep=16, galaxy_trace_candidate=13, mixed_flux=7, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 5.00%
- frac brightest_peak_is_galaxy: 16.22%
- frac pred_closer_sn_than_gal: 87.50%

### Outliers (max_err >= 3.0) (n=13)
- max_err: mean=8.440 median=7.241
- n_peaks: mean=1.231 median=1.000
- gal_sep: mean=21.039 median=19.460
- sn_gal_ratio: mean=0.154 median=0.130
- scenarios: galaxy_trace_candidate=6, mixed_flux_wide_sep=6, mixed_flux=1
- frac pred_jump_to_gal_peak: 15.38%
- frac brightest_peak_is_galaxy: 40.00%
- frac pred_closer_sn_than_gal: 76.92%

### Inliers (max_err < 3.0) (n=27)
- max_err: mean=1.396 median=1.446
- n_peaks: mean=1.259 median=1.000
- gal_sep: mean=14.547 median=11.543
- sn_gal_ratio: mean=0.220 median=0.110
- scenarios: mixed_flux_wide_sep=10, galaxy_trace_candidate=7, mixed_flux=6, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 0.00%
- frac brightest_peak_is_galaxy: 7.41%
- frac pred_closer_sn_than_gal: 92.59%

### Top 10% errors (>= 7.72 px) (n=4)
- max_err: mean=15.120 median=10.911
- n_peaks: mean=1.500 median=2.000
- gal_sep: mean=23.091 median=20.567
- sn_gal_ratio: mean=0.059 median=0.046
- scenarios: galaxy_trace_candidate=3, mixed_flux_wide_sep=1
- frac pred_jump_to_gal_peak: 50.00%
- frac brightest_peak_is_galaxy: 100.00%
- frac pred_closer_sn_than_gal: 25.00%

## Failure-mode taxonomy (max_err >= 3.0 px)
- Explained (non-other): 12/13 (92%)
- **center_default**: n=9 mean_err=6.15 mean|pred-80|=1.67
- **galaxy_lock**: n=3 mean_err=16.51 mean|pred-80|=9.77
- **other_large_err**: n=1 mean_err=4.83 mean|pred-80|=5.76

## Failure mode by scenario (outliers)
failure_mode            center_default  galaxy_lock  other_large_err
scenario                                                            
galaxy_trace_candidate               2            3                1
mixed_flux                           1            0                0
mixed_flux_wide_sep                  6            0                0

## Error by scenario (val)
- **gal_brighter_than_sn**: n=4 mean_err=1.92 p90=2.57 jump_to_gal=0.0%
- **galaxy_trace_candidate**: n=13 mean_err=5.41 p90=10.29 jump_to_gal=15.4%
- **mixed_flux**: n=7 mean_err=1.87 p90=3.79 jump_to_gal=0.0%
- **mixed_flux_wide_sep**: n=16 mean_err=3.52 p90=7.60 jump_to_gal=0.0%

## Correlations with max_err (val)
- corr(max_err, gal_sep) = 0.306
- corr(max_err, sn_gal_ratio) = -0.129
- corr(max_err, n_peaks) = 0.100
- corr(max_err, sky_ratio) = 0.157
- corr(max_err, gal_width_pix) = -0.423

## Multi-peak cases (n_peaks >= 2)
- n=13; pred closer to galaxy than SN: 2 (15.4%)
- mean err when pred@galaxy: 20.82 px
- mean err when pred@SN: 2.85 px

## Classical baseline on val
- mean classical_err: nan px
- mean model max_err: 3.685 px
- classical beats model on 0/40 val frames

## Recommended mitigations (from patterns)
1. **Peak hints**: prominence-ranked peaks (not brightness top-k); chip-center distance prior in classical scorer.
2. **Scenario oversampling**: upweight hard generator scenarios during synthetic training only.
3. **Classical distillation**: train to match `find_best_trace_classical` (multi-peak scoring, no sn_pos/gal_pos at inference).
4. **Heatmap / multi-peak head (Stage 1b)**: classify among detected peaks using morphology, not regression to leaked positions.
5. **Wavelength-local profiles**: sub-band profiles so one λ chunk cannot dominate host continuum.

## Worst 10 val cases
  max_err               scenario   gal_sep  sn_gal_ratio  n_peaks    true_y    pred_b    sn_pos    gal_pos  pred_closer_sn_than_gal
30.750969 galaxy_trace_candidate 32.131791      0.016071        2 65.000000 95.750969 65.000000  97.131791                    False
10.941269    mixed_flux_wide_sep 21.674718      0.129534        0 70.447334 81.360397 70.447335  92.122052                    False
10.880676 galaxy_trace_candidate 19.459530      0.066000        2 65.097534 75.978210 65.097537  84.557067                    False
 7.908760 galaxy_trace_candidate 19.098254      0.025675        2 78.180229 70.429298 78.180228  59.081973                     True
 7.704056    mixed_flux_wide_sep 24.608415      0.200998        0 73.733650 81.399368 73.733650  98.342065                     True
 7.501984    mixed_flux_wide_sep 14.947702      0.439098        1 89.743279 82.241295 89.743279  74.795577                     True
 7.240814    mixed_flux_wide_sep 37.484660      0.164042        1 88.562416 81.321602 88.562413 126.047074                     True
 6.053261    mixed_flux_wide_sep 27.051452      0.154390        2 73.683090 79.736351 73.683089 100.734542                     True
 5.545341             mixed_flux  4.185495      0.367645        0 75.807175 81.332726 75.807177  71.621682                     True
 4.831177 galaxy_trace_candidate 19.004162      0.077758        2 69.510925 74.342102 69.510929  50.506767                     True
