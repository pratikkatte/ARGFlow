# Conditional path matching on S4

## Results

**Standard SubTB had the highest mean effective sample size (ESS).** With β = 10, conditional matching reduced the event-order KL and first-event error in all five paired runs. Each conditional variant beat the baseline on ESS in only two of five runs. For this panel I would keep SubTB for importance sampling and use β = 10 for further study of local posterior accuracy.

All three policies moved closer to the estimated posterior for every seed. The [initial policy](reference_initial.csv) had full-history forward KL of 8.047 nats and first-event total variation of 0.4331 across all five seeds. The table shows means across five fitted models per column. Each model supplied 16,384 fresh histories. The arrows indicate the preferred direction. Posterior errors use an independent, approximate reference on this one observation.

| Metric | SubTB | Conditional β = 1 | Conditional β = 10 |
|---|---:|---:|---:|
| ESS ↑ | 385.9 | 336.1 | 334.4 |
| ESS / draws ↑ | 2.36% | 2.05% | 2.04% |
| Forward KL over complete histories, nats ↓ | 2.218 | 2.361 | 2.171 |
| Forward KL per valid event pair, nats ↓ | 0.01203 | 0.01396 | 0.01019 |
| Grouped first-event total variation ↓ | 0.1610 | 0.1883 | 0.1174 |
| Direct TMRCA RMSE ↓ | 0.0716 | 0.0823 | 0.0772 |
| Importance-weighted TMRCA RMSE ↓ | 0.0528 | 0.0331 | 0.0332 |
| Observed training seconds per fit ↓ | 115 | 140 | 148 |

The full-history KL difference between β = 10 and SubTB was −0.046 nats, with a descriptive paired 95% interval of [−0.101, +0.008]. A global improvement remains uncertain. Both conditional variants had lower average importance-weighted TMRCA error, but the direct estimates were worse on four seeds each. Even with β = 10, the model assigned 26.1% probability to recombination as the first event, compared with 18.4% in the reference and 23.9% with SubTB. Matching relative odds for two orders leaves the model to learn how much total probability to assign to those paths.

Rare large weights affected both ESS and weighted TMRCA. The first 8,192 draws per fit favored β = 10 on mean ESS fraction (2.80% versus 2.24%). The second 8,192 favored SubTB (4.06% versus 1.94%). One history carried 21.3% of all weight for SubTB seed 57. For β = 10 seed 17 the largest share was 12.7%. The pooled comparison is sensitive to these histories. Training times were measured with concurrent CPU jobs and can vary with load.

![Matched S4 seeds and mean performance for the three objectives](s4_comparison.png)

## What was tested

S4 contains six haplotypes, eleven segregating sites and 3,000 bases. Each model trains from scratch on the same observed panel. Training reads the observed genotypes and model rates only. The archived reference and the simulated genealogy enter evaluation separately.

Five seeds (17, 27, 37, 47, 57) pair the initial model weights across objectives. Every fit uses 2,000 updates on CPU, a shared width-32 encoder of depth two, SubTB with λ = 0.99, independent gradient clipping at 10 and Adam with cosine decay. Batch size is eight, with two paths from high-weight replay once 256 paths have accumulated. Each fit uses one CPU thread. The S4 proposal uses eight equal-width breakpoint bins where possible, unit mutation proposal weights and split scale 1. The S6 SNP heuristic is off. Network inputs, physical rates, training budget and proposal settings are the same across arms. The extra computation for conditional matching is included in training times.

The primary comparison uses [SubTB](../../configs/s4-subtb.yaml) and [ConditionalSubTB](../../configs/s4-conditional-2k.yaml) with β = 10. The [β = 1 run](../../configs/s4-conditional-beta1.yaml) is an exploratory sensitivity check added after inspecting the primary comparison. The final checkpoint was used in every case.

## Loss

For a sampled adjacent pair of events, construct the reversed order. Keep it only if both orders are legal and leave the same pending mutations and the same multiset of ancestral segments with descendant labels. Remap lineage indices and keep exact physical links. Actions on newly created lineages cannot move before the event that created them.

For each order, sum log physical event rates minus log total rates over both jumps to obtain log K. Sum both current policy log probabilities, including the exact within-bin link probability, to obtain log q. Normalize the two K values and the two q values separately. The common posterior continuation mass cancels. This gives an exact conditional target over these two orders, even when the learned continuation values are wrong.

The training loss is SubTB plus β times the average forward KL from the normalized K values to the normalized q values. The implementation tries up to eight uniformly sampled adjacent positions per path without replacement and averages over valid pairs per microbatch. If none are valid, the auxiliary term is zero. The added term trains the policy and shared encoder. It never reads the flow prediction. Sampling positions uses a separate random stream keyed by seed, update and microbatch. This is a pairwise approximation to matching entire groups of histories. It does not calibrate the total probability of reaching each endpoint.

## Evaluation

- For each frozen model, two independent evaluation streams each supply eight banks of 1,024 fresh histories in batches of eight. The second stream checks sensitivity to rare weights. Pool all 16,384 raw importance weights within a fit before computing ESS and self-normalized importance sampling (SNIS) means. The reported numbers average the five fit-level estimates. Matching random keys does not imply identical histories.
- The approximate S4 reference pools 737,280 histories from the archived E5.4 B proposal, five seeds and banks 2 through 19. Its pooled ESS is 7,278 and its largest normalized weight is 0.61%. The split-half discrepancy is 0.0340 in first-action total variation and 0.0131 in pairwise-time RMSE. See [reference_diagnostics.csv](reference_diagnostics.csv). These checks cannot exclude shared errors between the archive and the new proposals.
- First-action total variation (TV) compares 14 groups, summing all breakpoint links within each recombining lineage. It does not measure localization within a lineage. TMRCA errors compare predicted and reference posterior mean times over 15 pairs and 3,000 bases, in units of 2Ne generations. Direct estimates give each fresh draw equal weight. SNIS uses normalized importance weights. Errors against the single simulated genealogy appear separately in the CSV.
- Estimated forward KL for complete ordered histories uses the same 4,320 stratified selections from the reference for every checkpoint, preserving relative bank mass. It estimates the reference mean of log K minus log q minus estimated log evidence. The evidence cancels in paired changes. This evaluates augmented event histories, including mutation order.
- A shared 1,024-history stratified resample supplies 18,460 valid adjacent event pairs. Each occurrence has equal weight. The independent scorer checks reversibility, matching endpoints and the conditional odds for each order. This tests local agreement, which can improve even if sampling efficiency falls.
- [comparison.csv](comparison.csv) reports descriptive 95% paired Student t intervals across five seeds for each difference from SubTB. These do not cover systematic error in the reference or generalization to other observations. The direction of improvement depends on the metric. [per_seed.csv](per_seed.csv) and [banks.csv](banks.csv) retain the individual results.

## Reproduction

All seven conditional tests passed. The project suite had 135 passes, 29 skips and one failure in `test_sample.py::test_archived_bank_prefix`. Running the original code on S4 reproduced the discrepancy with the archived log probabilities (maximum absolute difference about 0.0000037). The original and updated samplers agreed on the 256 checked histories, including the log probabilities.

Use the project root with the dependencies in requirements.txt. The complete run requires the local sibling archive `../argflow_e5_4` or the prepared reference in `results/runs/s4-pairs-2k-b8/`. Only evaluation against the reference requires these data. Repeating a fit resumes the matching saved checkpoint.

```bash
python -m pytest -q test_conditional.py
python fit.py --config configs/s4-subtb.yaml --all-seeds
python fit.py --config configs/s4-conditional-2k.yaml --all-seeds
python fit.py --config configs/s4-conditional-beta1.yaml --all-seeds
```

Run `bash experiments/s4_conditional/reproduce.sh` to train and regenerate the tables, or `python -m experiments.s4_conditional.summarize` to recompute the comparison from existing evaluations. The optional plot uses `python -m experiments.s4_conditional.figure` with Matplotlib installed. Each fit saves its optimizer state, snapshots and training log in `results/runs/s4-pairs-2k-b8/train/<seed>/<variant>/`. Full weights and TMRCA means are stored under `eval/` and `repeat/` within that run. These folders are ignored by Git.
