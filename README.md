# ARGFlow

## S6 with SubTB

The [default configuration](config.yaml) trains S6 with plain SubTB at `lam: 0.99`. Conditional KL and ESS penalties are off. ESS is logged as a sampling diagnostic. Training uses complete rollouts and replay without particle filtering. It uses seed 1, SNP-informed breakpoints, `snp_mix: 0.5`, `split_scale: 0.25` and 5,000 CUDA updates. The [S6 SubTB profile](configs/s6-snp.yaml) also offers seed 2 via `--seed 2`. Use [S4](configs/s4-subtb-5k.yaml) for a small CPU fit.

```bash
python fit.py --dry-run
python fit.py
python fit.py --config configs/s6-snp.yaml --seed 2
python fit.py --config configs/s4-subtb-5k.yaml
```

The default fit lives in `results/runs/s6-snp-quarter-subtb-5k-b128-wide24x64/train/1/subtb/`. Repeating the command resumes a matching checkpoint. Use a distinct run name to start a new fit, for example `ARGFLOW_RUN=s6-repeat python fit.py --wandb`.

## S6 pretraining on CUDA

Run `bash experiments/s6_pretrain/run_cuda.sh results/s6-smoke --smoke` on an allocated GPU to check numerical agreement, generation, training, replay and recovery. Use `bash experiments/s6_pretrain/run_cuda.sh results/s6-full` for the full run. See the [S6 pretraining guide](experiments/s6_pretrain/README.md) for standalone server-side generation, GPU memory settings and a paired comparison with training from scratch.

## SNP-informed S6 GPU training
The S6 profile targets an 80 GB A100. It uses compiled rollouts, a cap of 50,000 decisions per path and 6 GiB per compact trace. Each update starts with a 14 × 16 graph and can expand to 24 × 64 and then 32 × 128. Training saves a local metrics row every update, reports to the console and optional W&B tracker every 10 updates, and saves a recovery checkpoint every 25. Every 500 updates it saves a snapshot and evaluates 1,024 fresh histories.

### Optional adaptive ESS experiments

The optional [S6 adaptive ESS profile](configs/s6-snp-adaptive-ess.yaml) uses $L_{\mathrm{SubTB}} + 10\,L_{\mathrm{KL}} + L_{\mathrm{adaptive\ ESS}}$. The ESS term uses only fresh policy paths in each microbatch. Group paths by observation and skip groups with fewer than two draws. For a group of $N$ log importance weights $\ell_i$, use the temperature search from [Choi et al., Equation 15](https://arxiv.org/pdf/2510.11711#page=6) on **squared** weights. Choose the largest $\beta\in[0,1]$ satisfying

$$p_i(\beta)=\operatorname{softmax}(2\beta\ell)_i,\qquad \frac{1}{\sum_i p_i(\beta)^2}\geq\gamma N.$$

Hold $\beta$ fixed during backpropagation. The [loss](gfn/adaptive.py) gives a derivative of $1/N-p_i(\beta)$ with respect to each path log probability within the group. At $\beta=1$ this recovers the full second-moment gradient. Smaller values spread the gradient across more paths.

- `ess_beta` records the chosen inverse temperature. It can increase or decrease from batch to batch.
- `ess_tempered` counts effective draws for this training term. With `ess_gamma: 0.1`, its floor is 12.8 for the first 32 updates (128 fresh paths). Once the 4,096-path buffer fills, the floor is 9.6 (96 fresh paths and 32 replayed from the top decile). S4 uses $\gamma=0.25$ because only six fresh paths remain after replay starts.
- `ess_frac`, `max_weight` and independent checkpoint evaluations use the original importance weights. The training floor makes no guarantee about these metrics.

Adaptive ESS profiles are also available for [S5](configs/s5-snp-adaptive-ess.yaml) and [S4](configs/s4-adaptive-ess-5k.yaml). S4 also has [conditional KL only](configs/s4-conditional-5k.yaml), [untempered ESS](configs/s4-ess-5k.yaml) and [prefix ESS](configs/s4-prefix-5k.yaml) controls. See the [S4 comparison](experiments/s4_ess5k/README.md) for evaluation commands and historical results.

### Breakpoint proposals

Set `training.snp_bins` to true to use observed SNP positions. Set `training.snp_mix` in [0, 1) to control the initial fraction of conditional breakpoint mass guided by conflicting SNPs. Zero starts from uniform links with the new neural features. The separate `training.split_scale` controls the proposal odds for recombination events. All three leave the physical rates and target unchanged. Start a fresh fit when changing modes. For direct sparse policy calls, use `State.initial(obs, snp_bins=model.snp_bins)`.

The training log includes mean and maximum decisions on fresh policy draws. Compare weight concentration as well as path lengths. See the [CPU pilot and validation](experiments/snp_breakpoints/README.md) for the experimental settings and limits.

## Run a fit

Use Python 3.10 or later on Linux. For GPU training, use a CUDA-enabled PyTorch build compatible with the node's driver. After activating the environment, run

```bash
python -m pip install -r requirements.txt
python fit.py --dry-run
python fit.py
```

The dry run validates the observations and prints the effective settings and parameter count without creating checkpoints. The supplied config trains one seed on CUDA. Change `seeds` to run more fits. Use `training.device: cpu` for CPU training. You can also run `./fit.py` with an activated Python environment.

When the active Conda environment contains PyTorch, `fit.py` and `sample.py` prefer its packages over the per-user installation in `~/.local`. Packages installed only in the user directory remain available. This affects only those commands.

To try a few updates in a separate directory or use a different YAML file, run

```bash
python fit.py --config configs/s4-subtb-5k.yaml --stop 3 --test-dir smoke-cpu
cp config.yaml my-fit.yaml
# Edit my-fit.yaml, including the run name, before launching.
python fit.py --config my-fit.yaml
```

The default file is beside `fit.py`. A relative `--config` path starts in the directory where you run the command. Relative data and output paths start in the directory containing `fit.py`, even with an alternate config. Absolute paths work too.

## Configure training

| YAML setting | Effect |
|---|---|
| `observation` | JSONL file with one or more uniquely named observations. See [the example](data/S4/test.jsonl) for the fields and [Observation](environment/__init__.py) for validation. Fresh observations are selected uniformly. |
| `seeds`, `all_seeds` | List one or more distinct nonnegative integers. With `all_seeds: true`, training runs every listed seed in order. Set it to false for just the first seed. `--seed`, `--seed-index` or `--all-seeds` overrides the selection. |
| `output_dir`, `run`, `variant` | Choose the output root, an optional run name and a model label. A named run adds `<paths.runs>/<run>/` under the output root. |
| `training.objective` | Choose `SubTB`, `ConditionalSubTB`, `Hybrid`, `DB`, `TB` or `VI`. Use `Hybrid` to add `tb_weight` times TB to SubTB. VI needs `replay: 0` and `explore: 0`. |
| `training.conditional_weight` | Multiplier on forward KL for `ConditionalSubTB` only. Set to zero to disable the KL term. Choose `SubTB` to skip swap scoring. |
| `training.conditional_pairs` | Maximum number of adjacent positions tried per path, sampled without replacement. Illegal swaps are skipped. |
| `training.ess_weight` | Nonnegative scaling of the second-moment penalty for `SubTB` or `ConditionalSubTB`. The default sets both `ess_weight` and `ess_gamma` to zero. With this penalty enabled, use at least two fresh policy draws of the same observation per microbatch. |
| `training.ess_prefix_mix` | Fraction of the penalty assigned to prefixes at jumps 1, 4, 8 and 16. Zero uses complete paths only. Prefix estimates use the detached successor flow. |
| `training.ess_gamma` | Minimum ESS fraction of tempered squared weights. Zero disables tempering. A positive value up to 1 requires positive `ess_weight` and zero `ess_prefix_mix`. |
| `training.flow` | Choose `shared` for the state summary, `action_pool` to add legal action embeddings, `detached` to block flow gradients to the encoder, `separate` for a second encoder, or `source` for source-only predictions. |
| `training.batch`, `accum` | Each update averages gradients over `accum` microbatches of `batch` paths each. The replay and exploration counts apply to each microbatch. |
| `training.clip_mode`, `clip` | The supplied config uses `independent` with an L2 limit of 100 for each of the encoder, policy and flow parameter groups. Set `clip_mode: global` to apply one limit across the model. |
| `training.replay_mode` | `high_weight` and `uniform_fifo` start when the buffer fills and sample without replacement. Other supported modes are `reservoir`, `length`, `count`, `reward`, `diverse` and `legacy`. |
| `training.explore` | Number of fresh paths drawn from the base proposal. Exploration plus replay must fit in a batch, with at least one fresh path. |
| `training.wide_lineages`, `training.wide_intervals` | Capacity of the expanded CUDA graph. Defaults to 20 lineages and 40 intervals per lineage. Available with either equal-width or SNP-informed breakpoint bins. |
| `training.compact_traces` | Save only visited rows for tensor rescoring. Defaults to false. See [CUDA execution and memory](#cuda-execution-and-memory) for memory controls. |
| `training.decay_steps`, `min_lr_ratio` | Cosine decay runs for `steps` updates when `decay_steps` is null. Rates stay at their configured floor after decay. Set `min_lr_ratio: 1.0` for constant rates. |
| `training.log_every` | Write a local metrics row every N updates and at the final or paused update. Zero disables routine training output, the metrics file and gradient probes. |
| `training.progress_every` | Optionally limit console and W&B training reports to a positive multiple of `log_every`. Evaluation reports keep their own schedule. Use `wandb_metrics.py --every 10` to apply the same interval when following a legacy fit separately. |
| `training.probe_every` | Optional comparison of SubTB and TB gradients every N updates. Positive values add diagnostic rows to the metrics file. The default is zero. |
| `evaluation.monitor_every` | Check the updated policy every N steps in a separate process. Defaults to 1,000 when the evaluation section supplies `master`, `draws` and `batch`. Set to zero or omit the evaluation section to disable checks. |

See [config.yaml](config.yaml) for model width, depth, feature switches, learning rates, replay ranking, and logging. Training accepts other observation files and runs without the optional `evaluation` section or simulated truth.

Clipping runs after gradient accumulation and before Adam. Independent mode applies no additional global cap. The shared encoder is clipped once using the combined gradient from both heads. If the flow has its own encoder, it belongs to the flow group. Older YAML files and checkpoints without `clip_mode` retain global clipping. Changing the mode or limit requires a new fit.

### Reading the live logs

The trainer prints progress in groups that fit the terminal width. Redirected logs keep one line per progress report. Training logs live next to `latest.pt` for each seed. The S4 CPU configuration disables the optional monitor and uses separate evaluation after fitting.

| Output | What it measures |
|---|---|
| `train.jsonl` at `training.log_every` | Loss and gradients on the training batch. Weight statistics use fresh policy draws from the reported update, before its optimizer step, across all microbatches. Replay and base-proposal exploration are excluded. |
| `monitor.jsonl` at `evaluation.monitor_every` | One independent bank of `evaluation.draws` new histories from the saved, updated model. With the supplied settings this is 1,024 draws. The final multi-bank evaluation remains separate. |

- With `ConditionalSubTB`, `loss` is the combined objective. The log also reports `subtb_loss`, unscaled `conditional_kl` and the number of valid `conditional_pairs` used in the update.
- With positive `ess_weight`, `ess_loss` includes any adaptive tempering before multiplication by `ess_weight`. The logged `ess_frac` uses the fresh policy draws of that update. Compare frozen proposals with large independent banks for sampling efficiency.
- `update_seconds` measures the reported training update. With compact traces, `fresh_trace_mib` records the largest fresh trace for that update, `fresh_sparse_batches` counts microbatches that needed any sparse rescoring and `fresh_sparse_paths` counts the affected fresh paths. The console shows the microbatch count as `sparse`.
- `n` counts the fresh policy draws. `ess_frac` is ESS divided by N. `max_weight` is the largest normalized weight. Both are printed as percentages. `logw_var` is the sample variance of the ordered-path log weights, undefined for one draw. `log_z` is the log of the mean unnormalized importance weight. All weights include the exact link probability.
- `grad`, `grad_encoder`, `grad_policy` and `grad_flow` are pre-clipping L2 norms for the reported update. `clip_fraction` counts the fraction of the last `clip_updates` updates that exceeded the limit. Independent clipping counts any group and stores each group's rate separately. Global clipping checks the whole model. Probes do not reset this interval.
- `direct_tmrca_rmse` uses equally weighted histories and `snis_tmrca_rmse` uses normalized importance weights. Both measure the error of the estimated mean pairwise TMRCA over genomic spans, in units of 2Ne. Only the evaluator reads the matching simulated genealogy. Without truth both fields are null.

Training pauses for each scheduled check. The evaluator uses the checkpoint device, automatic rollouts, `evaluation.batch` and a separate random stream derived from `evaluation.master`, seed and step. Each check saves a snapshot and a recovery checkpoint, even between regular saves. Training time in `seconds` excludes evaluation. A failed evaluator reports its error and training continues. You can rescore a snapshot from the project directory with `python -m evaluation.monitor path/to/step001000.pt --draws 1024 --batch 128 --master 561210`. Repeating a step replaces its monitor row.

To disable logging and live checks together, set `training.log_every: 0` and `training.progress_every: null`. For multiple observed panels, weight statistics are kept separate by observation and the single-panel monitor is skipped. A small bank may miss rare high weights. Use the full evaluation for checkpoint comparisons.

### Weights & Biases

Tracking is optional. To start or resume a fit with live charts, install W&B in the training environment, sign in once and add `--wandb`. Keep `training.log_every` positive.

```bash
python -m pip install 'wandb>=0.27,<1'
wandb login
python fit.py --wandb
```

To attach to a fit already running without `--wandb`, run one follower in another shell. It uploads existing rows, follows new reports and exits when the fit releases its lock. Omit `--follow` for a one-time upload.

```bash
python wandb_metrics.py results/runs/s6-snp-quarter-subtb-5k-b128-wide24x64/train/1/subtb --every 10 --follow
```

The project defaults to `ARGFlow`. Set `WANDB_PROJECT` or `WANDB_ENTITY` to change the destination, or `WANDB_MODE=offline` to keep a local W&B run. Online resumes use the same run when the fit directory and original `config.json` are unchanged. Use only one follower per fit. The follower reads local JSONL files in a separate process. It sends scalar metrics and selected settings and leaves the training data, code and checkpoints on disk.

Charts use `train/step` and `eval/step` independently. Percentage charts for ESS/N, maximum weight and clipping end in `_pct`. On CUDA, `train/gpu_peak_allocated_gib` converts the existing `memory_mb` peak from MiB to GiB. New training processes also report current and peak Linux process RSS, current CUDA allocation, and current and peak PyTorch reserved memory in MiB. Peaks reset when the trainer restarts.

### Action-pooled flow

With `training.flow: action_pool`, the flow MLP receives the transformer summary, global features and three mean embeddings in coalescence, recombination and mutation order. Each legal pair and eligible site contributes once. Each splitting lineage contributes in proportion to its number of available breakpoint links, since all of its links share a candidate embedding. Empty groups contribute zero vectors. The global features retain information about how many actions are available.

This head learns the residual log continuation value from the policy's existing candidate embeddings. It does not encode successors or evaluate the continuation sum explicitly. The flow prior and zero-initialized output are unchanged. Flow gradients reach both the encoder and the policy's action embedding layer, which remains in the policy optimizer and clipping group. CUDA rollouts skip pooling when sampling without a value. At width 32, pooling adds 192 inputs to the flow MLP and 12,288 parameters. Use a fresh run name when switching heads.

### CUDA execution and memory

Set `training.rollout_backend` and `evaluation.rollout_backend` independently. The S4 CPU config uses `sparse` for both. The optional conditional loss reconstructs and scores alternative orders through the sparse interface. Omitted backends default to `auto`. CPU runs use the sparse Python environment.

| Backend | CUDA behavior |
|---|---|
| `auto` | Use the tensor backend for supported batches of at least 32 paths. Other batches use the sparse backend. |
| `tensor` | Request tensor rollout even for small CUDA batches. Unsupported settings raise an error. |
| `compiled` | Use the tensor backend and fuse operations with `torch.compile` before CUDA graph capture. Best for long runs with a stable batch size. |
| `sparse` | Use the original Python state transitions with the CUDA policy. |

Tensor rollout supports one observation, up to 16 haplotypes, 64 sites, region length through 2³¹, batch size through 512 and no base exploration. It keeps ordered genomic intervals, descendant sets, mutation masks and action probabilities on CUDA. It replays a CUDA graph for each step and checks completion every eight steps. The GPU also checks normalization and support. Inference transfers physical rates with the recorded jumps so the CPU can draw waiting times without rebuilding the path. Independent path and density checks still run afterward.

For long GPU fits, set `training.rollout_backend` to `compiled`. Inference has a separate `evaluation.rollout_backend` setting. Compilation requires a PyTorch installation with working CUDA Inductor and Triton support. The first call can take tens of seconds. Use `auto` for short jobs or when the compiler is unavailable. Evaluation reuses the captured graph across banks for each frozen model, resetting the state and random streams for every bank.

Each batch starts with room for 16 intervals per lineage and the larger of 14 lineages or the sample size plus four. On overflow, an expanded graph continues from the recorded jumps. Only frozen rows retry their exact transition. The decision cap applies to each complete path.

Compact CUDA training and replay can grow once more to 32 lineages and 128 intervals if this strictly expands the configured graph without shrinking either dimension. The larger graph is allocated on demand. For trajectory rescoring, visits that fit the configured graph still use it. Larger visits use chunks of at most 512. Physical jumps retain their original order for the loss.

If this last graph overflows and the trace still fits the memory budget, only the affected rows finish from their recorded prefixes in the sparse environment. Their complete scores replace their tensor prefixes before the loss is computed. Conditional pairs use the same sampled positions in both paths. Replacing a sparse continuation with CUDA changes subsequent random draws, so a resumed run can diverge from the old implementation at its first such overflow.

For any supported CUDA panel, set `wide_lineages` and `wide_intervals` under `training` to positive integers. Each dimension stays at least as large as its initial value. Replay uses the same limits, and monitoring and final sampling read them from the checkpoint. Older configurations and checkpoints default to 20 × 40. CPU and sparse rollouts ignore these settings.

Increase `wide_lineages` for paths with more simultaneous lineages or `wide_intervals` for more segments per lineage. Larger buffers increase the cost of pair features. A long path with few lineages and segments may only need compact traces. Changing graph dimensions can change the random draw order, so use a new run name when tuning them.

For training, the tensor backend saves pre-action states, reconstructs selected log probabilities from exact jumps and computes gradients in batches of up to `training.chunk` visited states. Replay sends recorded actions to CUDA in one batch and rebuilds their states with a transition graph. Both fresh and replayed paths use the current policy for gradients. Unsupported replay paths use the sparse validator and scorer.

For `ConditionalSubTB`, the trainer gathers sampled pre-action states from those same traces and scores the alternative event order with the dense policy. Both orders use the same physical breakpoint widths and activation checkpoint threshold. Paths without a tensor trace and swaps whose intermediate state exceeds capacity use the sparse scorer. The `fresh_sparse_batches` metric counts only fresh rollout fallback.

When `compact_traces` is omitted the trainer saves padded states. With `training.compact_traces: true`, it discards inactive rows in blocks of up to 128 steps, including during replay. It saves coordinates and descendant masks as signed 16-bit integers when both fit and restores them to 64 bits before scoring. The live state stays 64-bit. Compiled training in this mode also compiles the wider graph on demand.

`training.trace_budget_mib` limits the stored states per trace (default 1,280 MiB), capped at one quarter of device memory for compact traces and 1/48 for padded traces. Exceeding this budget switches to sparse rescoring. Temporary buffers, concatenation, model activations and replay require additional memory.

When live PyTorch allocations pass `training.activation_checkpoint_mib`, later chunks recompute activations during backward. The default threshold is the smaller of 16 GiB and one quarter of device memory. Explicit thresholds are capped at two thirds of device memory. Reduce the threshold or `training.chunk` if the gradient pass uses too much memory.

Sparse CUDA training retains differentiable rollout scores until PyTorch allocations reach the smaller of 1 GiB or one eighth of device memory. It rescores other states in chunks. Independent evaluation audits always rebuild paths using the sparse environment.

Changing backends changes the random draw order. Tensor rollout draws breakpoint links on a separate CUDA stream of random numbers seeded from the NumPy link generator. Inference still samples waiting times separately. Preserve the backend and batch size to repeat a run.

The training manifest includes the tensor environment, feature builder, policy and rollout code. Use a fresh run name for a fit after updating these sources, for example `ARGFLOW_RUN=gpu-v2 python fit.py`. Use the same name for evaluation. Keep the original checkout and configuration when resuming an earlier fit.

## Checkpoints and results

Use `output_dir` for the root and `paths` for subdirectories and filenames. The local `results` symlink redirects writes to its target and stays out of Git. Check the destination with `readlink -f results`.

For example, edit these fields in `config.yaml` to write a separate model and metrics file for each seed.

```yaml
seeds: [3, 42]
all_seeds: true
output_dir: results
run: null
variant: small
paths:
  runs: runs
  train: models
  eval: predictions
  fit: "{variant}-seed-{seed}"
  latest: resume.pt
  snapshot: "policy-{step:04d}.pt"
  history: metrics.jsonl
```

This example saves recovery checkpoints to `results/models/small-seed-3/resume.pt` and `results/models/small-seed-42/resume.pt`. Inference looks up the final model snapshot in the same directory and writes under `results/predictions/`. Run `python fit.py --dry-run` to see the resolved directories and filenames.

For a single seed, you can use `seed: 3` instead of the list and set `paths.fit` to a literal directory name. Multiple seeds require `{seed}` in the directory template. Set `paths.train` to `.` to put the fit directories directly under the output root. Each fit also stores its resolved settings in `config.json` and source and data hashes in `sources.json`.

Repeat the same command to resume. `--stop` pauses at an absolute update while keeping the configured schedule. `save_every` controls the recovery checkpoint, including optimizer, scheduler, replay and random states. `snapshot_every` controls regular model-only snapshots. Each live evaluation also saves a snapshot. Set both `training.snapshot_every` and `evaluation.monitor_every` to zero to keep just the final snapshot in addition to the recovery checkpoint.

The metrics file records the update, loss, learning rate, gradient norm, elapsed training time, fresh and replay counts, and peak GPU memory when using CUDA. Logging intervals can change on resume. Recovery uses the checkpoint's update counter independently of logging. Failure reports and the files needed to validate a fit are saved even with logging disabled.

The trainer checks the saved settings, code and observation hashes before resuming. Changes to evaluation settings are allowed. To keep a previous fit when tuning, set a new `run` name in the YAML. The optional `ARGFLOW_RUN` environment variable overrides `run`. The `--test-dir` flag replaces the training base directory and keeps the configured per-fit layout.

## Slurm

Submit from a shared checkout with the Python environment activated. Use `sbatch train.sbatch` for the same selection as `python fit.py`. To submit one array task per listed seed, use the helper below. It reads the array size from YAML. Preview the submission with `python submit_train.py --dry-run`.

```bash
job=$(python submit_train.py) &&
sbatch --dependency="afterok:${job%%;*}" evaluate.sbatch
```

The example Slurm script requests a single GPU for two hours. For S6, request an 80 GB GPU and allow enough time for the full fit, or resubmit the same command to resume from the last checkpoint. For a short test, use `sbatch --array=0 train.sbatch --stop 50 --test-dir smoke`.

## Benchmark evaluation

Use the same run name for both commands. For example, to evaluate a completed run named `s6-repeat` on a GPU, run the following from the project directory.

```bash
ARGFLOW_RUN=s6-repeat python -u evaluate_all.py --device cuda && ARGFLOW_RUN=s6-repeat python -u analyze.py
```

The scripts use the seeds, variant, paths and evaluation settings in `config.yaml`. They read the observation and training settings from each completed fit's `config.json`. The run name can be any label. All selected fits must agree on the dataset and training settings. For an observation at `data/S5/test.jsonl`, the matching genealogy belongs at `data/S5/truth/test.jsonl`. Both files must contain one record with the same name. The trainer integrates waiting times and inference samples them conditionally.

The default S6 benchmark uses 10 banks of 1,024 histories per fit. The [paired CPU study](experiments/s4_conditional/README.md) uses its own evaluator and two independent sets of eight banks. For GPU evaluation of another profile, select its settings in `config.yaml` first. A different run name alone does not change the configured seeds or variant.

After the configured fits finish, run `sbatch evaluate.sbatch` or use these commands from an interactive GPU allocation.

```bash
python3 -B -u evaluate_all.py
python3 -B -u analyze.py
```

One CUDA worker runs the policy, samples actions and rescores proposal probabilities. Tensor rollout also performs state transitions on CUDA. Conditional waiting times, independent likelihood checks, tree reconstruction and final statistics run on CPU. Each bank has separate random streams for actions, links and waiting times. Resuming after a completed bank preserves the other banks' seeds. CPU and CUDA samples differ. For CPU inference, run `python3 -B -u evaluate_all.py --device cpu --workers 2`, followed by the same analysis command. Requesting CUDA without a visible GPU fails explicitly.

Evaluation checks every seed in the YAML. Completed fits from the previous ICML release can be evaluated with new evaluation settings. Keep their training settings, code, input data and complete training directory. When changing inference settings or devices, archive existing evaluation outputs first, including the configured evaluation directory and summary CSVs. The sampler refuses to mix protocols in one directory.

The sampler checks support, likelihood and selected proposal densities. It checks S4 inputs and independent scoring code against the hashes in `reference/e51.json` and S5 inputs against `reference/s5.json`. The policy code and observation must match the training manifest. Keep the evaluation settings and code fixed when reusing saved banks. Analysis can read completed banks from the earlier S4 evaluator and accepts a change to the YAML observation path if the original run's panel reproduces the saved configuration hash.

### Pairwise TMRCA uncertainty

After sampling and scoring have finished, run just the analysis command to refresh the tables on CPU. For example, these commands reuse the saved S4 and S5 histories.

```bash
ARGFLOW_RUN=gpu-v2 python -u analyze.py
ARGFLOW_RUN=s6-repeat python -u analyze.py
```

For each bank, `analyze.py` uses equal weights for direct sampling and normalized importance weights for SNIS. For every haplotype pair and genomic position it forms equal-tailed empirical intervals at 50%, 80%, 90% and 95%. It gives each pair equal weight and weights genomic intervals by their length in base pairs.

- `coverage_50` through `coverage_95` give the fraction of true TMRCAs inside the corresponding intervals, including the endpoints.
- `width_50` through `width_95` give the mean interval widths in coalescent units (2 Ne generations).
- `tmrca_crps` is the continuous ranked probability score in the same units. Lower values indicate a better distributional prediction.

The terminal and `biology_summary.csv` show means of the individual bank scores for each estimator. `reconstruction.csv` retains one row per estimator per bank. In `per_fit.csv` and `summary.csv`, the unprefixed uncertainty columns describe SNIS and the `direct_` columns describe direct sampling. Repeated banks for one simulated genealogy measure sampling variation. Assess calibration across independent simulated genealogies.

### Output files

The run directory contains the following tables.

- `summary.csv` and `per_fit.csv` give pooled ESS fractions, weight concentration, evidence variability and individual bank summaries. Pooling uses all raw weights per seed. The headline ESS fraction is the geometric mean across seeds.
- `banks.csv` gives each bank's ESS, largest weights and timing.
- `biology_summary.csv` and `reconstruction.csv` compare direct sampling with self-normalized importance sampling, including pairwise TMRCA RMSE, rooted RF, clade Brier and recombination errors.

## Tests

```bash
python3 -B -m pytest -q -rs
```

Run the baseline tests before tuning. They check the default settings, Slurm seed assignment, recovery through the first replay step, bank reproducibility and proposal densities. On a GPU they also exercise CUDA training, resume and sampling. Without CUDA, the tests check for an explicit error. Optional parity tests use ArviZ and the local E5.4 archive when available.
