# ARGFlow

Edit [config.yaml](config.yaml) and run `python fit.py` from this directory. The trainer reads the configured observations, trains the policy, and saves checkpoints. It works independently of Slurm and the evaluation scripts.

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
python fit.py --device cpu --stop 3 --test-dir smoke-cpu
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
| `training.objective` | Choose `SubTB`, `Hybrid`, `DB`, `TB` or `VI`. Use `Hybrid` to add `tb_weight` times TB to SubTB. VI needs `replay: 0` and `explore: 0`. |
| `training.flow` | Use a shared encoder, detach its flow input, train a separate flow encoder, or predict flow only at the source with `shared`, `detached`, `separate` or `source`. |
| `training.batch`, `accum` | Each update averages gradients over `accum` microbatches of `batch` paths each. The replay and exploration counts apply to each microbatch. |
| `training.clip_mode`, `clip` | The supplied config uses `independent` with an L2 limit of 10 for each of the encoder, policy and flow parameter groups. Set `clip_mode: global` to apply one limit across the model. |
| `training.replay_mode` | `high_weight` and `uniform_fifo` start when the buffer fills and sample without replacement. Other supported modes are `reservoir`, `length`, `count`, `reward`, `diverse` and `legacy`. |
| `training.explore` | Number of fresh paths drawn from the base proposal. Exploration plus replay must fit in a batch, with at least one fresh path. |
| `training.decay_steps`, `min_lr_ratio` | Cosine decay runs for `steps` updates when `decay_steps` is null. Rates stay at their configured floor after decay. Set `min_lr_ratio: 1.0` for constant rates. |
| `training.log_every` | Report progress and write a metrics row every N updates and at the final or paused update. Zero disables routine training output, the metrics file and gradient probes. |
| `training.probe_every` | Optional comparison of SubTB and TB gradients every N updates. Positive values add diagnostic rows to the metrics file. The default is zero. |

See [config.yaml](config.yaml) for model width, depth, feature switches, learning rates, replay ranking, and logging. Training accepts other observation files and runs without the optional `evaluation` section or simulated truth.

Clipping runs after gradient accumulation and before Adam. Independent mode applies no additional global cap. The shared encoder is clipped once using the combined gradient from both heads. If the flow has its own encoder, it belongs to the flow group. Older YAML files and checkpoints without `clip_mode` retain global clipping. Changing the mode or limit requires a new fit.

Training metrics report the pre-clipping L2 norms in `grad` (whole model), `grad_encoder`, `grad_policy` and `grad_flow`. In independent mode compare each group norm to `clip`. In global mode compare `grad` to `clip`. Set `log_every: 1` to count clipping across every update.

### CUDA execution and memory

Set `training.rollout_backend` and `evaluation.rollout_backend` independently. Both default to `auto`. CPU runs use the sparse Python environment.

| Backend | CUDA behavior |
|---|---|
| `auto` | Use the tensor backend for supported batches of at least 32 paths. Other batches use the sparse backend. |
| `tensor` | Request tensor rollout even for small CUDA batches. Unsupported settings raise an error. |
| `compiled` | Use the tensor backend and fuse operations with `torch.compile` before CUDA graph capture. Best for long runs with a stable batch size. |
| `sparse` | Use the original Python state transitions with the CUDA policy. |

Tensor rollout supports one observation, up to 16 haplotypes, 64 sites, region length through 2³¹, batch size through 512 and no base exploration. It keeps ordered genomic intervals, descendant sets, mutation masks and action probabilities on CUDA. It replays a CUDA graph for each step and checks completion every eight steps. The GPU also checks normalization and support. Inference transfers physical rates with the recorded jumps so the CPU can draw waiting times without rebuilding the path. Independent path and density checks still run afterward.

For long GPU fits, set `training.rollout_backend` to `compiled`. Inference has a separate `evaluation.rollout_backend` setting. Compilation requires a PyTorch installation with working CUDA Inductor and Triton support. The first call can take tens of seconds. Use `auto` for short jobs or when the compiler is unavailable. Evaluation reuses the captured graph across banks for each frozen model, resetting the state and random streams for every bank.

Each batch starts with room for 16 intervals per lineage and the larger of 14 lineages or the sample size plus four. On overflow, a wider CUDA graph with 20 lineages and 40 intervals per lineage continues from the recorded jumps. Only frozen rows retry their exact transition. If the wider graph also overflows, the sparse environment finishes from the recorded prefixes. The decision cap applies to each complete path.

For training, the tensor backend saves pre-action states, reconstructs selected log probabilities from exact jumps and computes gradients in batches of up to `training.chunk` visited states. Replay sends recorded actions to CUDA in one batch and rebuilds their states with a transition graph. Both fresh and replayed paths use the current policy for gradients. Unsupported replay paths use the sparse validator and scorer.

Reduce `training.chunk` if the gradient pass uses too much memory. Each padded snapshot history can use up to the smaller of 1,280 MiB or 1/48 of device memory. Longer paths fall back to sparse rescoring. Once live PyTorch allocations exceed the smaller of 16 GiB or one quarter of device memory, later tensor chunks use activation checkpointing. These thresholds do not bound peak allocation during a forward or backward pass.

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

Repeat the same command to resume. `--stop` pauses at an absolute update while keeping the configured schedule. `save_every` controls the recovery checkpoint, including optimizer, scheduler, replay and random states. `snapshot_every` controls model-only snapshots. Set it to zero to keep just the final snapshot in addition to the recovery checkpoint.

The metrics file records the update, loss, learning rate, gradient norm, elapsed training time, fresh and replay counts, and peak GPU memory when using CUDA. Logging intervals can change on resume. Recovery uses the checkpoint's update counter independently of logging. Failure reports and the files needed to validate a fit are saved even with logging disabled.

The trainer checks the saved settings, code and observation hashes before resuming. Changes to evaluation settings are allowed. To keep a previous fit when tuning, set a new `run` name in the YAML. The optional `ARGFLOW_RUN` environment variable overrides `run`. The `--test-dir` flag replaces the training base directory and keeps the configured per-fit layout.

## Slurm

Submit from a shared checkout with the Python environment activated. Use `sbatch train.sbatch` for the same selection as `python fit.py`. To submit one array task per listed seed, use the helper below. It reads the array size from YAML. Preview the submission with `python submit_train.py --dry-run`.

```bash
job=$(python submit_train.py) &&
sbatch --dependency="afterok:${job%%;*}" evaluate.sbatch
```

For a short test, use `sbatch --array=0 train.sbatch --stop 50 --test-dir smoke`.

## Benchmark evaluation

Use the same run name for both commands. For example, to evaluate a completed run named `s5` on a GPU, run the following from the project directory.

```bash
ARGFLOW_RUN=s5 python -u evaluate_all.py --device cuda && ARGFLOW_RUN=s5 python -u analyze.py
```

The scripts use the seeds, variant, paths and evaluation settings in `config.yaml`. They read the observation and training settings from each completed fit's `config.json`. The run name can be any label. All selected fits must agree on the dataset and training settings. For an observation at `data/S5/test.jsonl`, the matching genealogy belongs at `data/S5/truth/test.jsonl`. Both files must contain one record with the same name. The trainer integrates waiting times and inference samples them conditionally.

The default budget is **1,024 histories per model**. For 512 per model, leave `evaluation.banks` at 2 and set `evaluation.draws` to 256. The rollout batch of 128 is independent of the training batch. Two banks retain the between-bank diagnostics, but those estimates are noisy. Use this budget for quick comparisons. Rare extreme weights can be absent, so avoid comparing these ESS estimates directly with the earlier 20 × 8,192 benchmark.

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
ARGFLOW_RUN=s5 python -u analyze.py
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
