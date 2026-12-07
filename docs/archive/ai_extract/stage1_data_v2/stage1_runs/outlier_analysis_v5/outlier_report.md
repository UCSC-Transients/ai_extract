# Stage 1 outlier analysis
- dataset: /Users/rfoley/ai_extract/ai_extract/stage1_data_v2
- checkpoint: stage1_v5_peak_primary.pt
- val n=40 (seed=42, val_ratio=0.2)
- outlier threshold: max_err >= 3.0 px → 16 samples
- p90 tail: max_err >= 8.25 px → 4 samples
### All val (n=40)
- max_err: mean=3.994 median=2.237
- n_peaks: mean=1.250 median=1.000
- gal_sep: mean=16.657 median=14.277
- sn_gal_ratio: mean=0.199 median=0.112
- scenarios: mixed_flux_wide_sep=16, galaxy_trace_candidate=13, mixed_flux=7, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 5.00%
- frac brightest_peak_is_galaxy: 16.22%
- frac pred_closer_sn_than_gal: 90.00%

### Outliers (max_err >= 3.0) (n=16)
- max_err: mean=7.671 median=5.368
- n_peaks: mean=1.125 median=1.000
- gal_sep: mean=19.668 median=19.095
- sn_gal_ratio: mean=0.134 median=0.104
- scenarios: galaxy_trace_candidate=7, mixed_flux_wide_sep=6, mixed_flux=2, gal_brighter_than_sn=1
- frac pred_jump_to_gal_peak: 12.50%
- frac brightest_peak_is_galaxy: 38.46%
- frac pred_closer_sn_than_gal: 75.00%

### Inliers (max_err < 3.0) (n=24)
- max_err: mean=1.542 median=1.706
- n_peaks: mean=1.333 median=1.000
- gal_sep: mean=14.649 median=12.713
- sn_gal_ratio: mean=0.241 median=0.112
- scenarios: mixed_flux_wide_sep=10, galaxy_trace_candidate=6, mixed_flux=5, gal_brighter_than_sn=3
- frac pred_jump_to_gal_peak: 0.00%
- frac brightest_peak_is_galaxy: 4.17%
- frac pred_closer_sn_than_gal: 100.00%

### Top 10% errors (>= 8.25 px) (n=4)
- max_err: mean=15.316 median=12.386
- n_peaks: mean=1.250 median=1.500
- gal_sep: mean=27.597 median=26.903
- sn_gal_ratio: mean=0.084 median=0.078
- scenarios: mixed_flux_wide_sep=2, galaxy_trace_candidate=2
- frac pred_jump_to_gal_peak: 50.00%
- frac brightest_peak_is_galaxy: 66.67%
- frac pred_closer_sn_than_gal: 50.00%

## Failure-mode taxonomy (max_err >= 3.0 px)
- Explained (non-other): 10/16 (62%)
- **center_default**: n=7 mean_err=7.25 mean|pred-80|=0.32
- **other_large_err**: n=6 mean_err=4.46 mean|pred-80|=7.96
- **galaxy_lock**: n=2 mean_err=20.98 mean|pred-80|=12.66
- **peak_correct_regression_wrong**: n=1 mean_err=3.26 mean|pred-80|=11.82
- **Decoupling proof**: 1 outliers have center_peaks accurate (mean err 1.33 px) but regression wrong (mean 3.26 px)

## Failure mode by scenario (outliers)
failure_mode            center_default  galaxy_lock  other_large_err  peak_correct_regression_wrong
scenario                                                                                           
gal_brighter_than_sn                 0            0                1                              0
galaxy_trace_candidate               2            2                2                              1
mixed_flux                           1            0                1                              0
mixed_flux_wide_sep                  4            0                2                              0

## Error by scenario (val)
- **gal_brighter_than_sn**: n=4 mean_err=1.76 p90=3.42 jump_to_gal=0.0%
- **galaxy_trace_candidate**: n=13 mean_err=5.74 p90=13.07 jump_to_gal=15.4%
- **mixed_flux**: n=7 mean_err=2.69 p90=5.26 jump_to_gal=0.0%
- **mixed_flux_wide_sep**: n=16 mean_err=3.70 p90=8.65 jump_to_gal=0.0%

## Correlations with max_err (val)
- corr(max_err, gal_sep) = 0.271
- corr(max_err, sn_gal_ratio) = -0.193
- corr(max_err, n_peaks) = 0.049
- corr(max_err, sky_ratio) = 0.127
- corr(max_err, gal_width_pix) = -0.322

## Multi-peak cases (n_peaks >= 2)
- n=13; pred closer to galaxy than SN: 2 (15.4%)
- mean err when pred@galaxy: 20.98 px
- mean err when pred@SN: 2.31 px

## Classical baseline on val
- mean classical_err: nan px
- mean model max_err: 3.994 px
- classical beats model on 0/40 val frames

## Recommended mitigations (from patterns)
1. **Peak hints**: prominence-ranked peaks (not brightness top-k); chip-center distance prior in classical scorer.
2. **Scenario oversampling**: upweight hard generator scenarios during synthetic training only.
3. **Classical distillation**: train to match `find_best_trace_classical` (multi-peak scoring, no sn_pos/gal_pos at inference).
4. **Heatmap / multi-peak head (Stage 1b)**: classify among detected peaks using morphology, not regression to leaked positions.
5. **Wavelength-local profiles**: sub-band profiles so one λ chunk cannot dominate host continuum.

## Worst 10 val cases
  max_err               scenario   gal_sep  sn_gal_ratio  n_peaks    true_y    pred_b    sn_pos    gal_pos  pred_closer_sn_than_gal
27.352272 galaxy_trace_candidate 32.131791      0.016071        2 65.000000 88.138077 65.000000  97.131791                    False
14.598938 galaxy_trace_candidate 19.098254      0.025675        2 78.180229 63.581291 78.180228  59.081973                    False
10.172981    mixed_flux_wide_sep 21.674718      0.129534        0 70.447334 79.383392 70.447335  92.122052                     True
 9.138054    mixed_flux_wide_sep 37.484660      0.164042        1 88.562416 79.424362 88.562413 126.047074                     True
 8.152077    mixed_flux_wide_sep 14.947702      0.439098        1 89.743279 81.591202 89.743279  74.795577                    False
 6.955818 galaxy_trace_candidate  6.473732      0.013387        1 86.157501 79.201683 86.157498  79.683765                    False
 6.933929    mixed_flux_wide_sep 24.608415      0.200998        0 73.733650 79.459564 73.733650  98.342065                     True
 5.923805             mixed_flux  0.509140      0.234756        1 95.000000 89.076195 95.000000  95.509140                     True
 4.812271             mixed_flux  4.185495      0.367645        0 75.807175 79.328461 75.807177  71.621682                     True
 4.561897 galaxy_trace_candidate 19.090846      0.022508        1 83.734535 79.172638 83.734537  64.643691                     True
