# V2 spectral analysis and batch-size comparison

## Scope and data

Generated on `adit-restructure` directly from the complete three-seed `best_lr` exports and Jonathan's batch-size archives. No training or matrix replay was run. The best-LR dataset contains seven spectral maps (NS5, PE3, PE5, exact polar, and Tikhonov λ = 10⁻⁸, 10⁻⁴, 10⁻²), seeds 24–26, 24 matrices per capture, and nine checkpoints through step 6000. The batch-size exports contain NS5, PE5, exact polar, and Tikhonov λ = 10⁻⁸ at batches 4 and 96; batch 24 reuses the best-LR runs for those same four maps. The matching maps use LR 0.005 in all three batch settings.

The V1 implementation was checked against `origin/reviewer-reproduction:scripts/reviewer_analysis.py`. Its output cutoffs are strict (`<0.8`, `<0.2`, `>1.2`). For polynomial maps, V1's post-crossing undershoot is the percentage of **all** directions with absolute signed directional projection below 0.8 and normalized input SV at or above the map-specific first-crossing cutoff. It is not conditional on being past the crossing. The cutoffs are retained exactly: NS5 0.0024808602, PE3 0.0081930740, and PE5 0.0013178231.

For V1 summaries, matrices/operators/checkpoints are equally weighted within each seed; the table then reports the mean and sample SD of the three seed-level averages. Final validation differences are paired within seed against NS5. The histograms pool the 24 matrices within each seed and use common edges covering all observed values; ECDF lines average seed ECDFs and the shading shows their range. Normalized input SV means input SV divided by the input matrix Frobenius norm. For batch captures, output norm comes from the complete output SV vector. Normalized polar error uses the saved signed projections and the residual energy `||Y||²_F − ||diag(UᵀYV)||²_F`, so energy outside the diagonal directional projections is retained.

## Findings

### V1 statistics on the longer best-LR runs

The full table, including seed variability, polar error, relative output norm, and paired final-loss differences, is in [`v1_summary.csv`](v1_summary.csv) and [`best_lr_final_loss_summary.csv`](best_lr_final_loss_summary.csv). Output-threshold columns are percentages.

| Map | Median output SV | Below 0.8 (%) | Below 0.2 (%) | Above 1.2 (%) | Post-cross undershoot (%) | Final loss (mean) | Paired Δ vs NS5 (mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NS5 | 0.810 | 42.57 | 6.81 | 1.56 | 25.21 | 3.7297 | 0.0000 |
| PE3 | 0.855 | 47.76 | 16.97 | 37.25 | 9.96 | 3.7402 | +0.0105 |
| PE5 | 0.936 | 10.92 | 4.12 | 0.00 | 0.00 | 3.7224 | −0.0074 |
| Exact polar | 1.000 | 0.00 | 0.00 | 0.00 | — | 3.7234 | −0.0064 |
| Tikh λ=10⁻⁸ | 0.998 | 2.73 | 0.39 | 0.00 | — | 3.7199 | −0.0098 |
| Tikh λ=10⁻⁴ | 0.611 | 55.03 | 19.51 | 0.00 | — | 3.7332 | +0.0035 |
| Tikh λ=10⁻² | 0.105 | 97.39 | 69.76 | 0.00 | — | 3.8328 | +0.1031 |

PE3's distribution is especially important: its median is near 0.855, yet 37% of outputs exceed 1.2 while 48% are below 0.8. A median or single attenuation threshold alone obscures that broad response. Its median output SV moves from 0.509 at step 1 to 1.111 at step 6000; its fraction below 0.8 falls from 65.7% to 36.2%, while its fraction above 1.2 rises from 23.5% to 47.7%. PE5's below-0.8 fraction falls from 28.5% to 4.2%. The normalized input spectrum changes strongly over the same period: its mean effective rank across the batch-24 best-LR captures increases from about 60 at step 1 to 139 at step 6000. This is consistent with evolving input spectra changing where each transfer map is sampled; it does not by itself establish why those directions are useful to optimization.

Final losses among NS5, PE5, exact polar, and weak Tikhonov are close in this three-seed run, but this is not an equivalence result. PE3 is slightly worse on average and strong Tikhonov is clearly worse at its selected LR. The signs of the paired final differences and their seed SDs are in the CSVs; three seeds are too few to establish small effects as zero.

Compared with the original 500-step V1 table (`results/w256_bpe_dense/orthogonalizer_comparison.csv`), the long run has a lower PE3 fraction below 0.8 (67.55% to 47.76%) and a much higher median output SV (0.453 to 0.855). Tikh λ=10⁻⁴ also moves from 80.99% to 55.03% below 0.8. NS5 and PE5 change less. Those old and new figures differ in training length and batch/training setup, so this is descriptive context, not a controlled estimate of training-time change. Within-V2 checkpoint comparisons above are the cleaner evidence for temporal evolution.

### Batch-size loss comparisons

Negative paired differences favor the comparison map over NS5. Stage means below are the mean paired gap integrated across validation checkpoints in the indicated step interval; seed-level trajectories remain available in [`batch_paired_validation.csv`](batch_paired_validation.csv) and [`batch_paired_summary.csv`](batch_paired_summary.csv).

| Batch | Map | Mean Δ, steps 100–1500 | Mean Δ, steps 1500–6000 | Δ at step 6000 | Endpoint seed signs |
|---:|---|---:|---:|---:|---|
| 4 | PE5 | +0.0063 | +0.0002 | −0.0040 | 3/3 favor PE5 |
| 4 | Exact polar | +0.0065 | +0.0005 | −0.0068 | 3/3 favor polar |
| 4 | Tikh λ=10⁻⁸ | +0.0066 | −0.0070 | −0.0057 | 3/3 favor Tikh |
| 24 | PE5 | −0.0132 | −0.0130 | −0.0074 | 3/3 favor PE5 |
| 24 | Exact polar | −0.0163 | −0.0136 | −0.0064 | 3/3 favor polar |
| 24 | Tikh λ=10⁻⁸ | −0.0152 | −0.0151 | −0.0098 | 3/3 favor Tikh |
| 96 | PE5 | −0.0154 | −0.0032 | −0.0003 | 1/3 favor PE5 |
| 96 | Exact polar | −0.0189 | −0.0041 | −0.0021 | 2/3 favor polar |
| 96 | Tikh λ=10⁻⁸ | −0.0171 | −0.0049 | −0.0029 | 2/3 favor Tikh |

This confirms the reported batch-4 reversal at the endpoint: NS5 is consistently ahead at step 100, while all three comparison methods are ahead at step 6000 in all three seeds. The gap is small by the end, and the average over the entire 1500–6000 interval is near zero for PE5 and exact polar. At batch 96, the more accurate maps are consistently ahead early; their advantage narrows markedly later and endpoint differences are small and seed-mixed. At batch 24, the three comparison methods gain a clear paired advantage over NS5 across both broad stages, despite a small NS5 lead at step 100. Relative performance therefore depends on the tested batch/training regime; the pattern is not a universal late-training benefit of greater polar accuracy.

### Batch spectra and update geometry

The input effective rank changes with both training step and batch: averaged over maps/seeds it is approximately 70.8, 59.8, and 43.9 at step 1 for batches 4, 24, and 96, respectively; by step 6000 it is 135, 139, and 141. These are native trajectories at matched steps, not matched token counts. At step 6000, output fractions below 0.8 remain distinct but broadly similar across batch sizes: NS5 is 36.8–38.2%, PE5 3.5–5.4%, exact polar 0%, and λ=10⁻⁸ Tikhonov 0.6–1.2%. NS5's V1 post-cross undershoot rises from about 14–18% at step 1 to about 30–31% late; PE5 remains at 0% under that definition.

The accuracy ordering is stable in these captures: exact polar error is near zero, weak Tikhonov is next, then PE5, then NS5. At step 6000, normalized polar error is about 0.243/0.235/0.229 for NS5 and 0.151/0.142/0.135 for PE5 at batches 4/24/96; λ=10⁻⁸ Tikhonov is 0.040/0.033/0.028. Relative output norms are also saved in the spectral summary. These differences establish that the maps prescribe different-size and different-accuracy outputs; the paired loss patterns show that these quantities alone do not rank optimization performance consistently.

## Comparability and limits

- Within a batch, methods share the same training-stream hash per seed, validation hash, validation token count, and evaluation cadence, so method-minus-NS5 curves are paired comparisons.
- Across batch sizes, the validation hashes differ. Each run evaluates 40 batches, but that is 81,920 tokens at batch 4, 491,520 at batch 24, and 1,966,080 at batch 96. All 324 exact-token matched checkpoints in [`batch_exact_token_matches.csv`](batch_exact_token_matches.csv) still have different validation hashes. Their absolute losses should not be subtracted across batch sizes or described as paired.
- At 6000 updates, the runs have seen 12.288M, 73.728M, and 294.912M training tokens for batches 4, 24, and 96. Same-step spectra/losses therefore represent very different token exposure. Available spectral checkpoint grids do not provide exact shared-token snapshots across all three sizes.
- Batch 24 comes from the best-LR export; the four shared maps happen to use LR 0.005, matching the fixed-LR batch-4/96 runs. The current comparison still changes batch, training trajectory, evaluation sample, and token exposure together.
- Batch size is not an isolated measurement of gradient noise. These data do not provide repeated minibatch gradients at identical model states, and cannot attribute the performance interaction specifically to gradient-noise variance.
- There are three training seeds. Histograms' seed bands are descriptive ranges, not confidence intervals. Spectral energy and attenuation do not identify whether a direction carries useful gradient signal.

## Figure and table inventory

| Output | Use | Suggested placement / concern addressed |
|---|---|---|
| [`output_sv_steps1_6000_compact.png`](output_sv_steps1_6000_compact.png) | Focused batch-24 comparison of NS5, PE3, and PE5 at steps 1 and 6000, with Tikhonov/exact-polar methods in a separate family panel | Strong main-text candidate for showing persistent filtering and distinct map responses; full PE3 tail retained |
| [`output_sv_step6000_compact.png`](output_sv_step6000_compact.png) | Same focused comparison at step 6000 only | More compact main-text alternative if the early/late comparison is too dense |
| [`output_hist_ecdf.png`](output_hist_ecdf.png) | Full output-SV histograms and ECDFs for all seven maps at steps 1, 60, 1500, 6000; 0.8 and 1 references | Main figure candidate; directly addresses threshold-only reporting and makes PE3 amplification visible |
| [`input_hist_ecdf.png`](input_hist_ecdf.png) | Frobenius-normalized input-SV histograms and ECDFs on the same checkpoint grid | Appendix or paired panel; shows how the spectra presented to maps evolve |
| [`v1_statistics.png`](v1_statistics.png) and [`v1_summary.csv`](v1_summary.csv) | V1 output statistics, mean and seed SD; extended with polar error and relative output norm | Main table/compact figure; continuity with V1 plus orthogonalization accuracy and magnitude |
| [`best_lr_final_loss_summary.csv`](best_lr_final_loss_summary.csv) | Final validation losses and paired differences from NS5 across seeds | Main table or appendix; not evidence of equivalence |
| [`best_lr_training_loss.png`](best_lr_training_loss.png) | Updated V1 training-loss comparison, smoothed over 25 steps | Appendix; retains the original loss view with longer runs |
| [`batch_paired_loss.png`](batch_paired_loss.png) | Paired method-minus-NS5 validation gaps across batches and seeds | Appendix/exploratory only until checkpoints are evaluated on a shared validation token set |
| [`batch_spectral_changes.png`](batch_spectral_changes.png) | Input effective rank, attenuation, polar error, and V1 post-cross undershoot by batch/checkpoint | Appendix; supports the batch comparison while exposing that native spectra differ |
| [`batch_input_hist_ecdf.png`](batch_input_hist_ecdf.png), [`batch_output_hist_ecdf.png`](batch_output_hist_ecdf.png) | Batch 4/24/96 distributions for the four shared maps | Appendix; descriptive cross-regime spectral response, matched by step but not tokens |
| [`batch_paired_summary.csv`](batch_paired_summary.csv), [`batch_stage_paired_summary.csv`](batch_stage_paired_summary.csv), [`batch_spectral_summary.csv`](batch_spectral_summary.csv) | Per-step and stage-integrated loss gaps, plus seed-resolved spectral results | Appendix/data supplement |

Reused without regeneration: [`adaptation/validation.png`](../adaptation/validation.png) for the complete best-LR validation trajectories, [`adaptation/input_distributions.png`](../adaptation/input_distributions.png) and [`adaptation/ranks_filtering.png`](../adaptation/ranks_filtering.png) for existing across-step summaries, and the unchanged theoretical [`w256_bpe_dense/transfer_curves.png`](../../w256_bpe_dense/transfer_curves.png). The old depth/operator filtering plots are not redrawn because Erica's analysis covers those axes; `ranks_filtering.png` supplies the already-computed best-LR across-step counterpart.

## Implementation and outputs

The reusable V1 definitions were inspected from the reviewer-reproduction branch. [`scripts/complete_v2_report.py`](../../../scripts/complete_v2_report.py) reads the source ZIPs directly; archive paths and output location are configurable. Minimal environment setup and the run command are in [`BATCH_ANALYSIS_SETUP.md`](../../../BATCH_ANALYSIS_SETUP.md).

The output folder also contains per-matrix V1 statistics, per-seed batch summaries, histogram bin masses, and ECDF grid values for reproducibility. The two compact output-distribution figures are generated by the same script from these pooled batch-24 captures, using shared output bins and axes; ECDF bands show the range across the three seed-level distributions.
