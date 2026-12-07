# ai_extract recovery and completion plan

Prepared 2026-12-07. Status: A–C and D cleanup/package/documentation preparation complete and locally verified; see the repair record. The owner has now approved the initial commit and created UCSC-Transients/ai_extract with a BSD 3-Clause license. The earlier hold below describes the pre-approval phase. Scientific release gates remain unmet.

Basis: [code and scientific audit](../audit_2026-12-07.md), amended by the user's extraction-only scope. First release: one selected point source per exposure, including a source on a host galaxy, for Kast. Input frames are bias corrected, trimmed, flattened, and not wavelength calibrated. This is a potential replacement for PypeIt's extraction module, not a new reduction or forward-modeling pipeline. Synthetic generation is separate training/test infrastructure. LRIS and detailed real-data work are deferred until the synthetic pipeline works.

## Accepted science requirements

- Relative flux calibration error below 5% across the entire wavelength range, after one wavelength-independent normalization. No absolute-flux-calibration acceptance metric. Retaining consistent detector flux units is still required for noise propagation and comparisons.
- Fewer than 10% of objects may have residual galaxy contamination above 5% of the true extracted target flux (definition confirmed by the user).
- Extraction failures below 2% compared with human extraction, with mutually unextractable cases identified separately.
- Zero wrong-object extractions. Target selection is explicit; ambiguous identity must fail visibly rather than switch to a brighter neighbor.
- Compare against PypeIt at the extraction interface. No source/host spectral forward inference, scene reconstruction, or instrument forward model in the extractor.

Relative-calibration evaluation will use one scalar normalization and wavelength-resolved residuals; binning/noise floors must be declared, not chosen after seeing results. No per-band rescaling or offset fit may conceal wavelength-dependent errors. Synthetic component truth will support host-contamination tests. These are release criteria, not claims already achieved.

## Ordering and checkpoints

There are two distinct gates: a small, reproducible, honest **initial public research-code commit**, and a **validated usable extraction release**. Do not wait for all model research to clean the tree. Do not publish a broken default pipeline or carry invalid historical metrics into the first commit.

The authorized implementation pass covers A–C and the cleanup/package/documentation preparation in D. Git operations were initially withheld; the subsequent owner approval authorizes the initial project commit to `UCSC-Transients/ai_extract`. Research and real-data release work remains subsequent work. After this pass, do the 1D/2D synthetic curriculum and comparisons in F before the real Kast inspection/benchmark in E. The real-data portion of F follows that benchmark contract; these letter labels are retained to preserve the original plan references.

## A. Preserve evidence and make cleanup concrete — first

- [x] Record a checksum inventory of source, documents, scientific input templates, current data CSVs, caches, checkpoints, and the saved runs used in the audit.
- [x] Preserve an external recovery archive of current generated data and experiments. Record the stale dataset/cache relationships instead of treating them as trustworthy pairs.
- [x] Collect every Markdown/document file embedded in artifact directories into the preservation manifest. Keep these documents even when their surrounding generated products are removed.
- [x] Trace active imports, configuration paths, and test fixture references. Produce an exact keep/archive/delete manifest; distinguish obsolete implementations from compatibility aliases and still-supported options.
- [x] Separate input templates and selected fixtures from reproducible generated outputs. Establish one external data/artifact root and remove dependence on the absolute `artificial_data` symlink.

**Done when:** every proposed deletion has a recorded reason, useful history is recoverable, and the minimal source/test/input dependency set is known. Start this immediately; do not postpone the inventory until model research ends.

## B. Fix execution and experimental integrity — before first commit

- [x] Repair the missing `center1d` import and the unimported `Subset` helper reference. Resolve test-module name collisions without discarding unique tests.
- [x] Choose one supported Stage 3 implementation and one versioned preprocessing path. Retain alternatives only as explicitly isolated experiments with distinct checkpoint types and names.
- [x] Add a versioned checkpoint envelope: architecture, preprocessing, input/output units, instrument/mode, dataset/split identity, configuration, and seed. Reject incompatible or absent evaluation checkpoints; explicitly validate intentional partial transfers.
- [x] Give datasets immutable identities and deterministic generation. Use explicit random generators consistently; sort and fingerprint input templates. Do not overwrite an existing dataset under reused IDs.
- [x] Invalidate the current trace cache. Rebuild only after the generator/data contract is fixed. Require full target coverage and valid schema/fingerprint before training; error on a batch with absent required supervision.
- [x] Create one disjoint train/validation/holdout manifest. Keep repeated synthetic families and real observations grouped. Assert zero overlap and preserve the same manifest across stages.
- [x] Separate learned and classical Stage 1 metrics and select each checkpoint using its actual deployment output. Preserve the classical estimator as a baseline.
- [x] Mark oracle geometry/context explicitly. Provide a deployment path that cannot read synthetic truth fields. If Stage 4/5 remain oracle-only initially, report them as such and make deployable mode reject missing prerequisites.
- [x] Correct evaluator flag forwarding, center-checkpoint handling, gate exit status, and wrapper error propagation. Include unstable/failed cases in reported denominators.
- [x] Fix background-regime annotation use/persistence and verify sampler counts.
- [x] Enforce batch size one wherever larger batches are unsupported. Remove or reject center/trace-unfreeze switches that do not update those heads.
- [x] Make the actual Stage 5 objective agree with its configured weights and checkpoint selection; count skipped flux/oversubtraction cases as failures or explicit unavailable metrics rather than success. Address bound saturation and discrete-aperture gradients before claiming aperture learning.

**Verification:** existing tests pass under the documented default command; independent regression checks cover stale-cache rejection, split disjointness, incompatible checkpoints, CLI forwarding, and metric dependence on learned predictions. Tiny deterministic generation/training/evaluation commands run from a clean installation with artifacts outside the source tree. Every stage advertised as supported has a smoke path; experimental stages must fail clearly when prerequisites are unavailable.

## C. Establish the extraction measurement contract — before first commit

- [x] Define spatial/dispersion axes, zero/one-based coordinates, units, gain conventions, pixel variance versus standard deviation, mask semantics, and output flux normalization.
- [x] Return detector-unit flux per dispersion pixel with uncertainty/inverse variance, masks, trace/profile/background information, extraction settings, and provenance. Distinguish finite-aperture flux from total-profile flux and aperture corrections.
- [x] Correct normalized-profile optimal extraction and true aperture-sum behavior. Replace the factor-of-20 uncertainty scaling with a documented variance calculation. Accept supplied variance and masks; make missing-noise assumptions explicit in output metadata.
- [x] Keep scientific extraction on native count-valued detector pixels. Neural normalization must not alter the extraction image or uncertainty model.
- [x] Generate independent reference total spectra and noiseless component images. Do not compute all acceptance truth with the extraction helper under test.
- [x] Correct simulator units and biased read-noise generation; remove or bound unjustified empirical flux scaling. Document any remaining simplified physics and the identical site sky templates.
- [x] Add small independent Gaussian/profile injections spanning flux, seeing, subpixel center, aperture width, masks, and background. Check analytical flux/noise behavior and repeated-noise coverage; avoid tests that merely repeat implementation formulas.

**Verification:** the 100-count Gaussian does not return a peak amplitude mislabeled as integrated flux; changing input noise changes output variance correctly; masks are respected; negative measurements are retained; synthetic truth is independent. These are minimum correctness checks, not full astrophysical validation.

## D. Finish repository cleanup; hold the initial GitHub commit for approval

- [x] Apply the reviewed cleanup manifest after A–C. Remove generated datasets, plots, caches, bytecode, redundant run trees, and unused code from the future checkout; keep their preserved documents and external recovery archive.
- [x] Retain only tests with useful supported behavior or independent scientific assertions. Migrate unique coverage from obsolete tests before removing them. Resolve remaining active undefined names; do not install every dependency of abandoned experiments.
- [x] Add package metadata and a tested dependency specification with runtime/development separation. Record a reproducible environment without claiming support for untested versions.
- [x] Add a root README with one clean setup, one small dataset-generation command, one training/evaluation example, one selected-object extraction example if supported, output definitions, limitations, and explicit oracle-versus-deployment status.
- [x] Update existing training documentation to the chosen architecture and actual checkpoint paths. Keep historical plans clearly labeled as historical.
- [x] Add `.gitignore` rules for datasets, observations, weights, runs, environments, caches, and operating-system files. Keep intentional small fixtures explicitly tracked.
- [x] Repository and code license selected by the owner: `UCSC-Transients/ai_extract`, BSD 3-Clause. Input hashes and known provenance remain recorded separately; original template distribution terms are not inferred from the code license. No real example files are bundled.
- [x] Configure CI for clean installation, the default tests, an active-code undefined-name check, and bounded pipeline smoke checks. Ensure no test requires `/Users/rfoley/lick` or another private absolute path.
- [x] Rebuild in an empty environment using only the proposed repository contents and declared external downloads. Check that failure paths return failure, required checkpoints load, and no generated artifacts leak into the source tree.
- [x] Owner reviewed the diagnostics and explicitly approved the initial commit. Refresh and verify the exact staged inventory before committing; retain the existing GitHub license/history.

**First-commit gate:** clean installation, green meaningful tests, working documented supported paths, compact source tree, preserved documents, complete required input provenance, no misleading deployment/performance claims. Scientific model superiority is not a prerequisite for this commit.

## E. Build and validate the selected-source Kast baseline — after synthetic curriculum

- [ ] Start with `/Users/rfoley/lick/je/fje105.fits` and `fje106.fits`, their `.ms.fits` references, and IRAF aperture database entries. Vet their processing history, count units, orientation, and reference-band interpretation.
- [ ] Add per-arm native-grid FITS adapters; handle different shapes/centers and explicit coordinate conversion. Support the first verified Kast configuration before generalizing.
- [ ] Recover detector gain/read noise and any existing masks, variance products, flats, and sky/arc geometry. When unavailable, flag estimated uncertainties and exclude those cases from claims requiring calibrated coverage.
- [ ] Establish classical selected-target localization and robust trace fitting, followed by a physically defined optimal or aperture extraction. Use a supplied target location/search region for faint objects; automatic all-object discovery is not required.
- [ ] Accept upstream sky/background and calibration products through the extraction interface; assess local empirical background sampling and masking as extraction operations. Add cosmic-ray rejection and bad-pixel handling with uncertainty propagation. Do not introduce source/host or instrument forward modeling.
- [ ] Compare count-space outputs to the human pixel-grid extractions. Inspect residual images and disagreements rather than normalizing away flux errors.
- [ ] Curate independent easy, faint, host-contaminated, curved-trace, tilted-sky, and cosmic-ray cases across nights. Preserve object/night/configuration grouping and reduction provenance.

**Gate:** a reproducible native-grid Kast extraction with interpretable outputs, a vetted human-reference comparison, and explicit failure flags. A single successful SN2002de example is a plumbing milestone, not scientific signoff.

## F. Rebuild the intended training curriculum and compare algorithms

- [x] Run an expanded diagnostic baseline before further training: 72 fresh objects across six regimes, with Stage 1–3 geometry checks and 216 Stage 4/5/fixed-baseline extraction figures. See [results and limitations](../expanded_validation_2026-12-07.md). This completes a diagnostic pass, not the training or science-release gate.
- [ ] First isolate empirical background-estimation errors using true-background controls and common fixed geometry. Compare extraction-only background estimators before spending more training on band/aperture selection; current Stage 5 fails even the coarse 50-pixel relative-flux check on all 60 host-containing cases. Native-pixel checks fail for all 72 objects; the final noise/resolution-aware acceptance definition remains unresolved.

- [ ] **1D:** independent profile families with known centers, subpixel phases, PSF widths, multiple peaks, host gradients, noise, and non-detections. Compare classical, compact 1D CNN, and existing learned heads on unseen families and target locations.
- [ ] **2D:** extend the detector simulator with realistic wavelength-dependent profiles, host spectral/spatial structure, tilt/curvature, instrument response, cosmic rays, defects, and calibration residuals. Preserve separate source/host/sky/noise truth.
- [ ] Include faint sources injected into real backgrounds, with injection families segregated from the final test set. Avoid treating a shared simulator or extractor as independent validation.
- [ ] Compare conventional extraction (including PypeIt), CNN-assisted, and ViT-assisted extraction using identical available inputs, splits, loss definitions, budgets, and multiple seeds. Supply the same selected-target coordinate/region to each method; test ambiguity and abstention explicitly rather than allowing a switch to a brighter neighbor. Measure the accepted relative-calibration, contamination, failure, and target-identity criteria, with uncertainty calibration and runtime as diagnostics.
- [ ] Test whether training nuisance estimates improves extraction beyond classical estimates. Include ablations for median subtraction, profile channels, empirical background sampling, true versus estimated geometry, and synthetic versus measured context.
- [ ] **Real data:** train/fine-tune only after the count-space reference contract is stable. Treat human reductions as noisy references; retain synthetic/injection tests to detect learned bias or spectral hallucination.

**Gate:** choose an architecture from held-out science performance, with confidence intervals and explicit hard-case results. ViT is retained only if evidence supports its cost; CNN remains a viable candidate. Oracle performance is reported separately.

## G. Validate the usable Kast release

- [ ] Use Kast headers and accompanying calibration directories when real-data work resumes. Defer LRIS discovery and implementation.
- [ ] Define supported instrument/mode combinations and train separate models or explicitly conditioned models as justified by evidence. Reject unsupported configurations clearly.
- [ ] Operationalize the accepted quantitative thresholds above before opening the final holdout, including wavelength binning, reference-noise handling, target identity, and treatment of human-unextractable cases. Do not add an absolute-flux-calibration acceptance threshold.
- [ ] Evaluate across source/host contrast and separation, S/N, seeing, trace curvature, tilt, detector defects, and cosmic-ray severity. Report insufficiently identifiable nuclear cases as uncertain rather than producing confident source spectra.
- [ ] Freeze code, preprocessing, weights, and manifests; rerun the complete benchmark and reproducibility checks. Publish model cards and benchmark limitations with any released weights.
- [ ] Deliver a documented selected-source extraction command/API, saved diagnostics, uncertainties and masks, installation instructions, and representative vetted examples.

**Release gate:** the agreed science thresholds pass on untouched Kast data for every advertised configuration, and outputs require only information available at inference. Report zero observed wrong-target extractions without claiming a finite test proves universal zero risk. LRIS is a later extension.

## H. Extend after the selected-point-source release

- [ ] All-object discovery with completeness/false-positive validation.
- [ ] Multiple overlapping point sources and explicit deblending.
- [ ] Extended-source extraction with a defined aperture/surface-brightness measurement contract.
- [ ] Additional extraction-only capabilities justified by the benchmark; forward modeling remains a separate project.
- [ ] LRIS and additional instrument modes through the same simulation and extraction benchmark process, after Kast works.

## Practical next action

Review the [repair and verification record](../repair_record_2026-12-07.md). A–C and D cleanup are implemented; retain the external recovery archive. The initial commit is now authorized; preserve the existing GitHub history and exclude generated artifacts. Defer detailed Kast-data inspection, LRIS, and full model-comparison research.

The subsequent [expanded diagnostic pass](../expanded_validation_2026-12-07.md) confirms that smoke checkpoints are not scientifically usable. Next research priorities are the background-estimator comparison above and meaningful selected-target 1D training, followed by 2D training with estimated geometry and explicit target-identity checks. Do not interpret the finite Stage 4/5 outputs as successful extractions.
