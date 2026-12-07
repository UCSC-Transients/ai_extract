# Extraction measurement contract

Version: `detector-flux-variance-v2`. Scope: extraction alone, initially Kast. No forward inference, instrument calibration, wavelength solution, or absolute flux calibration.

## Inputs and outputs

Images have shape `(spatial, dispersion)` and contain bias-corrected, trimmed, flat-corrected detector counts. Supply variance in squared count units and an identically shaped mask with True for excluded pixels. A gain estimate alone cannot reconstruct every noise term after flat-fielding; supplied upstream variance is preferred. Gains in the legacy FITS wrapper mean electrons per input count and read noise is in electrons.

The caller supplies a target ID and a finite trace in zero-based spatial pixel-center coordinates, one coordinate per dispersion column. The array extractor does not recenter or select a different object. This prevents an internal switch to a bright neighbor; it cannot establish that an incorrectly supplied trace belongs to the requested target. Later learned target-selection integration must be independently tested against the zero-wrong-object criterion.

The caller also supplies the background image. Optimal extraction requires a measured/estimated spatial profile supplied from upstream processing or a future trained estimator. Profile entries must be nonnegative and finite and are normalized over detector rows before masking. The algorithm applies extraction weights; it does not infer a source/host scene or predict an instrument image.

Optimal output is integrated detector-profile flux per dispersion pixel. It is not a Gaussian peak height or calibrated physical flux density. Masked spatial pixels are handled through the supplied profile without renormalizing the profile around the mask. Aperture fractions act as continuous information weights. The returned variance propagates the actual linear weights, including their fractional values.

Sum output is the fractional-pixel aperture sum, with no aperture correction. A masked pixel inside that aperture invalidates the corresponding sum, instead of silently treating missing counts as zero. An aperture extending beyond the detector is invalid. Negative flux measurements remain negative. Invalid columns have NaN flux, infinite variance, and zero inverse variance.

Returned data include the extraction weights, trace, normalized profile where applicable, background, validity mask, and metadata. Users must distinguish conditional uncertainty (background treated as given) from uncertainty that includes the optional supplied propagated background-flux variance. Pixel covariance and uncertain profile/trace estimates are not fully propagated yet. Do not claim calibrated real-data uncertainty coverage until these contributions are supplied or validated.

## Synthetic reference products

Synthetic generation is independent test/training infrastructure. Its primary science FITS contains electron counts, a `VARIANCE` extension, and a `MASK` extension. Noiseless source/host/sky components are stored separately from network inputs. The target spectrum is the generator's input detector-total spectrum, not the output of the extraction helper. Fixed-aperture host diagnostic truth has its own explicitly different definition.

Noise is Poisson source+host+sky plus signed, zero-mean read noise. The old clipped positive noise, arbitrary extra S/N noise, and seeing-dependent flux multiplier are removed from the canonical generator. `snr` is legacy metadata, not a noise control. Seeing and galaxy widths are sampled in arcseconds; `gal_width_pix` now actually stores pixels. Source/host and sky/source ratios refer to integrated detector counts before any finite wavelength-edge sky interpolation losses. The synthetic sky template is a simplified Kast training input, not a calibrated observatory sky distribution.

The simulator still omits several real effects. Cosmic-ray rejection is currently upstream/mask-driven; supplied masks are tested. Detailed detector calibration, wavelength-dependent PSFs, extended-host complexity, and real-data validation are future curriculum work. The generator must not be confused with a forward-modeling extraction product.

## Accepted metrics

Relative flux comparison uses one wavelength-independent multiplicative normalization across the combined evaluated range. It fits no offset and performs no independent arm renormalization. Every declared wavelength bin must have finite data and nonzero reference flux; unavailable bins prevent a passing full-range claim. Binning and reference-noise rules must be declared before final evaluation. Pointwise noisy spectra should not be interpreted as noiseless calibration curves.

The current host-contamination statistic is the sum of absolute residual host flux divided by the sum of absolute true target flux, with both measured under the same extraction convention. Absolute values prevent positive and negative host residuals from cancelling. Also retain wavelength-resolved residuals when diagnosing line contamination. The accepted population gate is strictly fewer than 10% of objects above 5% contamination.

Human-reference failure rate is measured on human-extractable cases; both-failed cases are reported separately. Failed cases are not removed from the contamination/full-range summary to improve apparent results. Wrong-object extractions always fail acceptance. The benchmark reports observed counts; finite testing cannot prove a universal zero-error probability.

No absolute flux calibration score is used for release acceptance. Unit tests of count conservation and detector-noise propagation remain necessary measurement correctness checks.

## PypeIt boundary

The planned adapter will consume PypeIt's calibrated detector counts, inverse variance, slit/object masks, selected trace, profile, and background products as appropriate, and translate the extracted flux/uncertainty/masks back to its expected result containers. Axis order, bad-mask polarity, variance semantics, and aperture conventions must be verified against the chosen PypeIt version. That adapter and comparison are not implemented in this synthetic-first repair pass; there is no claim of drop-in compatibility yet.
