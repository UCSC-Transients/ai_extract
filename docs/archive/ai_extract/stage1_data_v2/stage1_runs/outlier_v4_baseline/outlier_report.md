# Stage 1 outlier analysis
- dataset: /Users/rfoley/ai_extract/ai_extract/stage1_data_v2
- checkpoint: stage1_v4_multitask.pt
- val n=40 (seed=42, val_ratio=0.2)

## Primary metrics (use these, not mean/RMS)
- **median** max_err: **0.822 px**
- **p90** max_err: **8.227 px**
- **n_tail** (err >= 5 px): **7** / 40
- mean max_err (outlier-skewed): 2.680 px

- outlier threshold: max_err >= 3.0 px → 9 samples
- p90 tail slice: max_err >= 8.23 px → 4 samples
### All val (n=40)
- max_err: mean=2.680 median=0.822
- n_peaks: mean=1.250 median=1.000
- gal_sep: mean=16.657 median=14.277
- sn_gal_ratio: mean=0.199 median=0.112
- scenarios: mixed_flux_wide_sep=16, galaxy_trace_candidate=13, mixed_flux=7, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 5.00%
- frac brightest_peak_is_galaxy: 16.22%
- frac pred_closer_sn_than_gal: 92.50%

### Outliers (max_err >= 3.0) (n=9)
- max_err: mean=9.627 median=8.208
- n_peaks: mean=1.111 median=1.000
- gal_sep: mean=22.515 median=21.675
- sn_gal_ratio: mean=0.198 median=0.164
- scenarios: mixed_flux_wide_sep=5, galaxy_trace_candidate=3, mixed_flux=1
- frac pred_jump_to_gal_peak: 22.22%
- frac brightest_peak_is_galaxy: 50.00%
- frac pred_closer_sn_than_gal: 66.67%

### Inliers (max_err < 3.0) (n=31)
- max_err: mean=0.664 median=0.452
- n_peaks: mean=1.290 median=1.000
- gal_sep: mean=14.956 median=12.168
- sn_gal_ratio: mean=0.199 median=0.106
- scenarios: mixed_flux_wide_sep=11, galaxy_trace_candidate=10, mixed_flux=6, gal_brighter_than_sn=4
- frac pred_jump_to_gal_peak: 0.00%
- frac brightest_peak_is_galaxy: 9.68%
- frac pred_closer_sn_than_gal: 100.00%

### Top 10% errors (>= 8.23 px) (n=4)
- max_err: mean=14.694 median=10.550
- n_peaks: mean=1.500 median=2.000
- gal_sep: mean=23.091 median=20.567
- sn_gal_ratio: mean=0.059 median=0.046
- scenarios: galaxy_trace_candidate=3, mixed_flux_wide_sep=1
- frac pred_jump_to_gal_peak: 50.00%
- frac brightest_peak_is_galaxy: 100.00%
- frac pred_closer_sn_than_gal: 25.00%

## Failure-mode taxonomy (max_err >= 3.0 px)
- Explained (non-other): 7/9 (78%)
- **center_default**: n=4 mean_err=8.06 mean|pred-80|=1.75
- **galaxy_lock**: n=3 mean_err=15.81 mean|pred-80|=10.79
- **other_large_err**: n=2 mean_err=3.48 mean|pred-80|=6.32

## Failure mode by scenario (outliers)
failure_mode            center_default  galaxy_lock  other_large_err
scenario                                                            
galaxy_trace_candidate               0            3                0
mixed_flux                           1            0                0
mixed_flux_wide_sep                  3            0                2

## Error by scenario (val)
- **gal_brighter_than_sn**: n=4 mean_err=0.27 p90=0.45 jump_to_gal=0.0%
- **galaxy_trace_candidate**: n=13 mean_err=4.51 p90=9.49 jump_to_gal=15.4%
- **mixed_flux**: n=7 mean_err=1.37 p90=3.09 jump_to_gal=0.0%
- **mixed_flux_wide_sep**: n=16 mean_err=2.37 p90=7.51 jump_to_gal=0.0%

## Correlations with max_err (val)
- corr(max_err, gal_sep) = 0.275
- corr(max_err, sn_gal_ratio) = -0.161
- corr(max_err, n_peaks) = 0.021
- corr(max_err, sky_ratio) = 0.221
- corr(max_err, gal_width_pix) = -0.371

## Multi-peak cases (n_peaks >= 2)
- n=13; pred closer to galaxy than SN: 2 (15.4%)
- mean err when pred@galaxy: 19.52 px
- mean err when pred@SN: 1.43 px

## Classical baseline on val
- mean classical_err: nan px
- mean model max_err: 2.680 px
- classical beats model on 0/40 val frames

## Recommended mitigations (from patterns)
1. **Peak hints**: prominence-ranked peaks (not brightness top-k); chip-center distance prior in classical scorer.
2. **Scenario oversampling**: upweight hard generator scenarios during synthetic training only.
3. **Classical distillation**: train to match `find_best_trace_classical` (multi-peak scoring, no sn_pos/gal_pos at inference).
4. **Heatmap / multi-peak head (Stage 1b)**: classify among detected peaks using morphology, not regression to leaked positions.
5. **Wavelength-local profiles**: sub-band profiles so one λ chunk cannot dominate host continuum.

## Worst 10 val cases
  max_err               scenario   gal_sep  sn_gal_ratio  n_peaks    true_y    pred_b    sn_pos    gal_pos  pred_closer_sn_than_gal
29.277557 galaxy_trace_candidate 32.131791      0.016071        2 65.000000 94.263412 65.000000  97.131791                    False
11.335808    mixed_flux_wide_sep 21.674718      0.129534        0 70.447334 81.628082 70.447335  92.122052                    False
 9.763802 galaxy_trace_candidate 19.098254      0.025675        2 78.180229 68.416428 78.180228  59.081973                    False
 8.398064 galaxy_trace_candidate 19.459530      0.066000        2 65.097534 73.495598 65.097537  84.557067                     True
 8.207756    mixed_flux_wide_sep 24.608415      0.200998        0 73.733650 81.778717 73.733650  98.342065                     True
 6.808281    mixed_flux_wide_sep 37.484660      0.164042        1 88.562416 81.754135 88.562413 126.047074                     True
 5.885216             mixed_flux  4.185495      0.367645        0 75.807175 81.540627 75.807177  71.621682                     True
 3.565796    mixed_flux_wide_sep 14.947702      0.439098        1 89.743279 86.177483 89.743279  74.795577                     True
 3.400703    mixed_flux_wide_sep 29.046773      0.374603        2 83.047173 86.133247 83.047171  54.000397                     True
 2.357010 galaxy_trace_candidate 19.090846      0.022508        1 83.734535 81.377525 83.734537  64.643691                     True
