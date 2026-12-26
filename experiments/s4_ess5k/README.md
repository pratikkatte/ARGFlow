# Can an ESS penalty improve S4 posterior sampling?

## Current adaptive ESS comparison

The [adaptive ESS profile](../../configs/s4-adaptive-ess-5k.yaml) adds a penalty on fresh policy draws to ConditionalSubTB. In each group of six fresh draws, the trainer uses the largest inverse temperature β in [0, 1] for which the weights proportional to w^(2β) have ESS at least 1.5. This is a 25% floor. Evaluation always uses the raw weights.

Run the following from the project root. The evaluation uses the cached reference under `results/runs/s4-pairs-2k-b8/` or the sibling archive in `../argflow_e5_4/`. The complete analysis needs SciPy and Matplotlib.

```bash
# Train only the adaptive variant.
python fit.py --config configs/s4-adaptive-ess-5k.yaml --all-seeds

# Train or resume all five variants, evaluate them, and plot their results.
bash experiments/s4_ess5k/reproduce.sh
python -m experiments.s4_ess5k.figure
```

The scripts save tables and figures under `results/runs/s4-ess-5k-b8/adaptive-ess-reports/`. To recompute pooled results from existing evaluation banks, run `python -m experiments.s4_ess5k.summarize subtb conditional ess prefix adaptive-ess`. The clipping diagnostic separates the lowest decile of β, where tempering was strongest.

## Archived results

The tables, figures, and findings below describe the earlier study in commit `b783a9a`. Its fifth variant used rolling rescaling. Those measurements predate adaptive ESS. The checked-in CSV and PNG files preserve that study.

**SubTB had the highest observed ESS in that S4 study.** The rolling loss gave the highest-weight histories considerably more influence and gave the best average full-history KL, first-event accuracy and direct TMRCA accuracy. Extreme importance weights still dominated some runs. No added penalty demonstrated a reliable ESS gain.

Means below use five matched seeds per setting, 32,768 fresh draws per seed, and the same approximate posterior reference. All three additions build on ConditionalSubTB. KL values are in nats. TMRCA errors are RMSE in units of 2Ne generations.

| Setting | ESS ↑ | ESS/N ↑ | Full KL ↓ | First-event TV ↓ | Pair KL ↓ | Direct TMRCA ↓ | Weighted TMRCA ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| SubTB | **845** | **2.58%** | 1.801 | 0.0935 | 0.00834 | 0.0582 | 0.0251 |
| Conditional | 752 | 2.30% | 1.676 | 0.0826 | **0.00656** | 0.0559 | **0.0247** |
| + Full paths | 630 | 1.92% | 1.758 | 0.0775 | 0.00747 | 0.0567 | 0.0256 |
| + Full paths and prefixes | 449 | 1.37% | 1.650 | 0.0653 | 0.00675 | 0.0557 | 0.0301 |
| + Rolling scale | 687 | 2.10% | **1.589** | **0.0635** | 0.00667 | **0.0525** | 0.0405 |

Rolling beat SubTB on ESS in two of five seeds. The paired change was −0.48 percentage points (descriptive 95% interval −2.65 to +1.68). Leaving out each evaluation stream in turn also favored SubTB on mean ESS. One trajectory supplied 80.3% of the sum of squared weights for rolling seed 47. No weights were removed from the main result. The rolling estimate of weighted TMRCA was also less accurate on average.

Rolling had lower estimated full KL, first-event TV and direct TMRCA error than SubTB on every seed. The full KL change was −0.212 nats (interval −0.351 to −0.074). Against the original conditional loss, the change was −0.087 nats (interval −0.194 to +0.019), so the incremental improvement is uncertain. The mean probability of recombination at the first jump was 17.84% with rolling and 16.72% with SubTB. The reference estimate was 18.44%.

![Sampling efficiency, posterior errors and training curves](s4_ess.png)

### Does the loss address the high-weight tail?

The frozen-policy comparison uses the same 3,840 fresh histories for every candidate term within a fit. Across 25 fits, the top 39 histories accounted for **91.6% of squared weight and 1.6% of equal-path SubTB loss**. The lowest 39 accounted for less than 0.1% of squared weight and 39.7% of SubTB loss. The final 256-history replay buffers show the same direction. The highest three histories averaged 70.4% of squared weight and 1.8% of SubTB loss.

The top group's share of the three policy-head gradient norms increased from 5.9% for SubTB to 19.1% for the six-draw ESS term and 74.5% with rolling rescaling. Pooling all 3,840 paths for one hypothetical step gave 95.3%. These numbers isolate each term before gradient clipping. They do not measure the final parameter update.

Actual combined policy gradients exceeded the clipping threshold in 42.6% of SubTB updates, 91.9% with the full-path penalty, and 56.5% with rolling. In the rolling fits, all 100 logged updates in the highest decile of the scale per seed were clipped. The mean of the five median retained norm fractions for those updates was 11.8%. This limits how much extra magnitude survives, even though the direction can still change. The comparison does not isolate clipping as the cause of the lower ESS.

![Influence of the top and bottom one percent on losses and preclip gradients](s4_tail.png)

## Archived study design

Each of the five methods was trained from scratch for 5,000 updates with batch size 8 on CPU. Each seed (17, 27, 37, 47, 57) shares its initial parameters across methods. All methods use a 32-wide shared encoder with two layers, λ = 0.99, the same physical jump model, uniform breakpoint bins, unit split scale, high-weight replay, independent clipping at 10 and cosine decay over 5,000 updates. The first draws fill a 256-history replay buffer. Later microbatches contain six fresh policy draws and two replayed histories. All training uses the same observed S4 panel. Neither archive probabilities nor simulated genealogies enter training. Only the step 5,000 snapshots determine the comparison.

| Setting | Balance objective | Weight on complete histories | Weight on prefixes |
|---|---|---:|---:|
| [SubTB](../../configs/s4-subtb-5k.yaml) | SubTB | 0 | 0 |
| [Conditional](../../configs/s4-conditional-5k.yaml) | SubTB + 10 × pair KL | 0 | 0 |
| [Full paths](../../configs/s4-ess-5k.yaml) | SubTB + 10 × pair KL | 1 | 0 |
| [Full paths and prefixes](../../configs/s4-prefix-5k.yaml) | SubTB + 10 × pair KL | 0.5 | 0.5 |
| Rolling scale | SubTB + 10 × pair KL | 1 × rolling scale | 0 |

The [original conditional term](../s4_conditional/README.md) compares two adjacent events only when both orders lead to equivalent remaining ancestral states. Each new arm retains this term. Comparing each new arm with Conditional isolates the effect of the additional penalty. Comparing with standard SubTB measures the combined effect. Comparing a model here with one from the earlier study also changes the learning-rate schedule.

## Why this term targets ESS

For an ordered history drawn from the current policy, define the unnormalized importance weight as its physical jump mass divided by its policy probability, including the probability of the exact breakpoint link. Write this as w = K/q. If the policy covers the target, the population ESS fraction is Z² / E_q[w²] whenever the second moment exists. The normalizer Z is independent of the proposal parameters. Differentiating the sum of K²/q over histories gives the gradient of log E_q[w²] as the negative expectation of the policy score weighted by w², divided by E_q[w²].

For a group of fresh histories of the same observation, [ess.py](../../gfn/ess.py) computes the following surrogate with ℓ = log K − log q.

```text
penalty = 0.5 × log(mean(exp(2ℓ))) − mean(ℓ)
∂penalty / ∂log qᵢ = 1/n − wᵢ² / sum(wⱼ²)
```

The first term in the derivative centers the score and has zero population expectation on fresh draws. The second is a self-normalized estimate of the second-moment gradient. Equal weights give zero penalty and zero gradient. With six fresh draws the estimate can be biased and noisy. This loss is a training surrogate. Only fresh evaluation weights determine reported ESS. The reported weights are untruncated. Only current policy draws receive gradients from the ESS term. Distinct observations are handled separately and singleton groups contribute nothing.

For prefixes ending after 1, 4, 8 and 16 actions, add the predicted log continuation at the successor to the cumulative log weight. Stop gradients through the continuation. Completed paths retain their terminal log weights at later horizons. The four penalties receive equal shares of the prefix coefficient. This allows competing actions leading to different states to be compared earlier. The prefix targets inherit errors from the learned continuation. Only complete histories have known physical weight without an estimated continuation.

### What changes when weights vary across minibatches

A 100-fold overestimate and a 100-fold underestimate have equal squared log error when the source flow is accurate. Their individual squared weights differ by a factor of 100 million. The number of times each history is sampled also matters. In the expected denominator each history contributes q × (K/q)² = K²/q. Sampling under q can miss a rare but influential history entirely. The same symmetry between complete-path log errors need not hold for the sums over all SubTB segments.

With six draws, a random batch contains a history in the top one percent with probability 1 − 0.99⁶, about 5.85%. A within-batch softmax gives the entire batch a unit positive mass, irrespective of how large its weights are. Its gradient includes a uniform centering term. Consequently the squared-weight ratio alone cannot predict the relative gradient magnitudes.

The rolling variant was added after this issue arose in the first comparison. It multiplies the complete-path penalty by the ratio of the mean squared weight in the fresh batch to the mean squared weight in the fresh batch plus the last 256 FIFO draws. This scale is detached. With six fresh draws it lies between zero and 262/6. The denominator uses recorded weights under the policy at collection, so it becomes stale as training progresses. Only histories for the same observation enter. Prioritized replay selections themselves do not set the scale. This preserves batch size eight and requires no new rollouts. It approximates how important each batch would be under a larger normalization window. It does not compute a 262-path gradient.

### Gradient and tail diagnostics

- [normalization.csv](normalization.csv) ranks the same 32,508 fresh paths per final policy after reserving 256 draws for the rolling window and four for divisibility by six. It compares the top 326 histories' share of squared weights with their share after six-draw normalization and rolling rescaling. These are positive coefficients before centering. They exclude policy derivatives.
- [gradients_mean.csv](gradients_mean.csv) and [gradients.csv](gradients.csv) rescore the 256 histories in each final FIFO buffer. They compare the top three, middle 250 and bottom three histories. The six-row counterfactual uses the final 42 complete groups in the buffer, omitting the four oldest rows.
- [fresh_gradients_mean.csv](fresh_gradients_mean.csv) and [fresh_gradients.csv](fresh_gradients.csv) repeat the analysis on fresh histories. Each frozen policy regenerates its first 4,096 evaluation draws with the original random keys and checks them against the stored weights. After 256 warmup histories, rank 3,840 draws and compare the top 39, middle 3,762 and bottom 39. The same paths are used for all candidate gradients.
- For each group the diagnostic sums the path contributions to the policy-head gradient. Norm share is the norm of this sum divided by the sum of the three group norms. Signed projection is the group's dot product with the total gradient divided by the squared norm of the total. The latter can be negative due to cancellation. These measurements isolate individual losses under a frozen policy before clipping. They exclude the shared encoder, the optimizer, and the altered sampling frequency from prioritized replay.
- [clipping.csv](clipping.csv) measures the actual rate of independent policy gradient clipping across all 5,000 optimizer steps. Gradient magnitudes and the rolling scale are available only at the logged updates (every 25 steps). The top decile analysis ranks those 200 observations separately per fit. This measures clipping on the combined gradient. It cannot establish the effect of any individual path on the subsequent Adam update.

## Evaluation

- Each final model generates 32,768 fresh histories in batches of eight, split across four independent master keys (552703, 938117, 713269, 306143). Each stream contains eight banks of 1,024 draws. Corresponding models share random keys but can follow different trajectories. The first and the highest-weight history in each bank are rescored to check physical link probabilities.
- Pool the 32,768 raw importance weights within each fit. Normalize once and take the reciprocal of the sum of squared normalized weights. Report arithmetic means over the five training seeds. The training minibatch ESS is a separate diagnostic.
- The [archived reference](../s4_conditional/reference_diagnostics.csv) combines 737,280 draws on S4 with pooled ESS 7,278. It approximates the posterior. Forward KL and the reference mass of histories underpredicted by a factor above ten use 4,320 common stratified selections. First-action total variation compares 14 groups with links summed within each recombining lineage. TMRCA RMSE compares 15 pairs over 3,000 bases in units of 2Ne generations. Direct samples receive equal weights. The weighted estimate uses self-normalized importance sampling.
- [learning.csv](learning.csv) follows the same training runs at 1,000-step intervals on 512 common stratified reference draws. Its KL estimates can differ from the larger final evaluation. [sensitivity.csv](sensitivity.csv) gives the largest contribution to the sum of squared weights and the effect of excluding each evaluation stream in turn.
- [comparison.csv](comparison.csv) and [vs_conditional.csv](vs_conditional.csv) report descriptive paired 95% Student intervals across five seeds. [per_seed.csv](per_seed.csv), [banks.csv](banks.csv) and [first_events.csv](first_events.csv) preserve individual results. The intervals omit uncertainty in the common reference and variation across observations. Multiple variants are compared on a single simulated panel. Runtime depends on concurrent CPU load.

The [held-out pair check](heldout_pairs.csv) uses all 18,460 legal swap occurrences in a fixed stratified 1,024-history reference sample.
