# SNP-guided breakpoints on S6

## Finding

On one S6 observation, the proposed breakpoint rule approximately halved the mean number of decisions at update 20. Lowering the split odds as well cut it by 69%. A single history still carried almost all the importance weight in a typical evaluation bank. This is evidence for shorter trajectories. Reliable posterior sampling on S6 remains an open problem.

## What changed

A pair of SNPs can favor conflicting family trees. For example, the first groups A with B and the second groups B with C. Under the model's rooted infinite-sites assumptions, these groups cannot both be clades of a single tree. A breakpoint somewhere between those sites can help explain the data. The sites alone do not tell us exactly where to cut, which lineage to cut, or how many events took place.

The opt-in policy groups integer links according to which observed sites they separate. It keeps both tails and clips the intervals to the current lineage. For each interval it precomputes the narrowest spanning pair with overlapping, non-nested derived carrier sets. The pair can guide a particular lineage while both sites are pending and covered and that lineage carries derived material at one or both sites. This is a heuristic. Once the stored pair becomes inactive, a more distant pair does not take its place.

Given a split on a chosen lineage, the initial distribution mixes two components.

- Uniform mass over all legal links, with weight 1 minus `snp_mix`.
- Mass proportional to interval width divided by squared conflict span for eligible intervals, with weight `snp_mix`. With no active conflict, the entire distribution is uniform over links.

The network learns adjustments for each interval using its geometry and conflict features. Training and evaluation sample a physical link uniformly within the chosen interval and score that link as interval probability divided by width. The initial mixture is a starting point, with no hard exploration floor after learning. The model preserves all legal links. The separate `split_scale` multiplies proposal odds for choosing recombination. Neither setting changes the biological rates, target density, or clock. The default remains eight equal-width bins.

## S6 measurements

The panel is `S6-90326-r1-test-0000`, with 10 haplotypes, 25,000 bases and 32 SNPs. The simulated history contains 168 coalescence or recombination events plus 32 mutation decisions. Many other histories can explain these observations. The true history's length is not a posterior target. Only the observed panel enters training.

As a concrete example, SNPs near 12,278 and 12,341 carry incompatible groupings. Conditional on splitting the first haplotype at initialization, the 63 links between them receive about 35.6% of the guided mass, up from 0.25% with uniform links. Breakpoints elsewhere remain available. At initialization, switching intervals alone keeps the probability that the first action is recombination at 84.75%. Changing the proposal scale to 0.25 brings that probability down to 58.14%. This is the first state only, and subsequent probabilities depend on the history.

The table averages four evaluation banks per setting, with two frozen training seeds and two sampling keys per seed. Each bank contains 32 fresh trajectories. The keys are shared across settings. RMSE compares the unweighted mean of the sampled pairwise coalescence times to the simulated truth, averaging squared errors over pairs and genomic spans before taking the square root within each bank. Units are 2Ne. ESS is the effective sample size within each bank of 32. These are small-sample diagnostics on one observation.

| At update 20 | Mean decisions | Mean splits | TMRCA RMSE | ESS / 32 | Mean largest weight | Longest draw |
|---|---:|---:|---:|---:|---:|---:|
| Original, scale 1 | 2,097 | 1,030 | 4.77 | 1.02 | 99.15% | 5,560 |
| Original, scale 0.25 | 1,428 | 694 | 6.05 | 1.00 | 100% | 5,153 |
| SNP, scale 1 | 1,058 | 510 | 3.26 | 1.00 | 100% | 4,916 |
| SNP, scale 0.25 | 646 | 303 | 2.67 | 1.03 | 98.69% | 7,077 |

**Does the conflict signal help?** Holding the last row's trained weights, SNP intervals, features and split odds fixed, I switched off the conflict prior only at evaluation. Mean length rose from 646 to 3,700 decisions. Five of 128 unguided paths exceeded 10,000 decisions, compared with zero of 128 with guidance. This tests how much those trained checkpoints rely on the hint. A separately trained policy with zero mixing could behave differently.

**Does training help?** For the SNP rule at scale 0.25, I repeated the initialization and update 40 measurements with the same four banks used at update 20. At initialization the averages were 318 decisions, 1.67 RMSE and 1.29 effective samples per 32. At update 40 the averages were 486 decisions, 2.19 RMSE and 1.01 effective samples per 32. Training has yet to beat the starting heuristic on these measures. Every logged S6 training update triggered clipping in at least one parameter group. Short average trajectories can still have long tails.

**Failures and comparison point.** Both original-odds seed 2 runs hit the 10,000-decision training cap at update 34. One original and two SNP trajectories were unfinished out of three fresh draws per run. Both lower-odds settings completed 40 updates for both seeds. At update 40 the surviving SNP seed with scale 1 averaged 6,978 decisions in 32 fresh draws, compared with 1,557 for the surviving original baseline seed. Its longest draw took 12,619 decisions. The reduction at update 20 did not persist for that setting. I would avoid the original split odds in a longer SNP run. Update 20 was selected after observing failures, so all settings have both seeds at the comparison point. The second sampling key was added as a replication. Frozen evaluation allowed 30,000 decisions to measure long draws. No long draw was truncated, discarded or replaced.

## Small exact controls

The three-haplotype, two-link panel has a conflict across the first link. The independent state-space solver sums over histories with arbitrary extra events, using 15,144 states and a maximum scaled residual of 1.18e-13. At update 500, seed 1 and scale 1, with 2,048 fresh draws per policy, the following comparisons use the exact posterior.

| Metric | Original | SNP |
|---|---:|---:|
| Total variation of the first-action distribution | 0.3486 | 0.0337 |
| RMSE against exact mean pairwise coalescence times | 0.1102 | 0.0181 |
| Estimated reverse KL in nats | 0.4251 | 0.1172 |
| ESS fraction | 47.51% | 85.21% |

On the single-link `blocks` control the two policies produced identical accuracy and weight diagnostics. These controls check that the policy can learn on small cases. There is no exact reference for S6.

## Reproduction

Run from the repository root. Use Python 3.10 or later with the dependencies in `requirements.txt`. The CPU configuration uses SubTB, lambda 0.99, width 32, depth 2, batch 4, replay 1 after the 32-path buffer fills, and an unchanged 50,000-step learning-rate schedule. The tiny controls use batch 16, replay 4, capacity 256 and a 500-update schedule. The reference S6 baseline was trained from unmodified commit `4c6a4b1`. The pilot uses the equivalent default proposal in the updated code. Runs on different hardware or library versions can diverge.

```bash
python -m pytest -q test_snp_bins.py
python -m experiments.snp_breakpoints.pilot S6 snp25 --seed 1
python -m experiments.snp_breakpoints.pilot two_links snp
python -m experiments.snp_breakpoints.pilot blocks base
```

For the S6 grid use arms `base`, `base25`, `snp` and `snp25` and seeds 1 and 2. The suffix 25 means scale 0.25. For the exact controls use `base` and `snp` with seed 1. A cap failure returns a nonzero status after evaluating the completed snapshots. Run the following after the S6 command above to remove the guide from that frozen checkpoint. Repeat with seed 2 and both sampling keys 63021 and 984216 to reproduce the sensitivity check.

```bash
python -m experiments.snp_breakpoints.benchmark \
  results/snp-pilot/S6/snp25/1/train/1/default/step000020.pt \
  --disable-guide --master 63021
```

[results.csv](results.csv) contains each frozen bank. Rows marked `no_guide` use the trained SNP checkpoint with zero mixing only at evaluation. [training.csv](training.csv) records the S6 training steps and cap failures. Blank columns indicate unrecorded or inapplicable measurements. Timing varied with concurrent CPU jobs, so the table compares decision counts. Scoring independently reconstructs the first and highest-weight path in each bank.

## Validation

The test suite checks exact physical-link coverage, unchanged target contributions, agreement of sparse and dense scores and gradients, replay across breakpoint layouts, and independent S6 likelihood and clock reconstruction. A fresh extraction passed all eight CPU tests in `test_snp_bins.py`. CUDA was unavailable. The full local suite passed 118 tests and skipped 27. I also reproduced the two-link exact solution and the guided 500-update results from a fresh extraction. The archived bank test in `test_sample.py` failed with the same log probability difference of about 1.69e-6 on both this version and the unmodified baseline.

The separate GPU configuration in [s6-snp.yaml](../../configs/s6-snp.yaml) uses 128 paths per batch and tensor rollouts for 5,000 updates. The measurements here are from the earlier local CPU pilot. Use a fresh directory for the new code to preserve existing runs and their source hashes.
