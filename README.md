# ARGFlow · ICML GPU baseline

This branch packages the 5,000-update marginalized ARGFlow model from E5.4 B. Edit [config.yaml](config.yaml) to tune it. The training launcher, checkpoint validator and CPU evaluation all read that file.

The model trains on one simulated S4 observation with six haplotypes, 11 SNPs and 3,000 bases. It integrates waiting times during training and samples them conditionally during inference. Only the evaluation uses the simulated genealogy.

## Start on a GPU

Use Python 3.10 or later on Linux with a CUDA-enabled PyTorch build for your cluster. Run these commands in the checkout root inside your activated environment.

```bash
python3 -m pip install -r requirements.txt
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
python3 -B fit.py --dry-run
python3 -B -u fit.py --seed 17 --stop 50 --test-dir smoke
python3 -B -u fit.py --seed 17
```

The last command runs the full schedule on one GPU. Omitting the seed selects the first seed in the YAML file. The 50-update test exercises replay and writes to a separate directory. For a local CPU test use `python3 -B fit.py --device cpu --stop 50 --test-dir smoke-cpu`.

## Reference settings

| Setting | Value |
|---|---|
| Objective | Subtrajectory balance with λ = 0.99, no additional TB term |
| Encoder | Shared width-32 transformer, two layers, 42,383 total parameters |
| Optimizer | Adam, policy and encoder LR 0.001, flow LR 0.002, gradient norm clip 10 |
| Schedule | Cosine decay to 10% of each starting LR over all 5,000 updates |
| Batch | Eight fresh histories for 32 updates, then six fresh and two replayed |
| Replay | FIFO capacity 256, sample two distinct entries from the top 26 by collection-time log importance weight |
| Seeds | 17, 27, 37, 47, 57 |
| Quick evaluation | 2 banks of 512 timed histories per seed, raw weights, no trimming |

The YAML field `training.lam` controls SubTB λ. The trainer derives the decay horizon from `training.steps`. A temporary `--stop` preserves that horizon. The trajectory cap of 10,000 limits the number of actions in one history. The evaluation key includes a fixed stream identifier of 5,000 for matching across runs.

Replay starts when the FIFO fills. Eligible paths are ranked by log reward minus the log proposal probability recorded when sampled. Training rescores their actions under the current policy. The optimizer gives all eight paths equal weight.

## Train the five seeds

For a single GPU, run the fits in sequence.

```bash
for seed in 17 27 37 47 57; do
  python3 -B -u fit.py --seed "$seed" || exit 1
done
```

On Slurm, submit from a writable shared checkout with the Python environment already activated. Add the partition, GPU type and account required by your cluster. Each training task requests one GPU. The subsequent inference job requests one GPU and waits for every training task to succeed.

```bash
job=$(sbatch --parsable train.sbatch) &&
sbatch --dependency="afterok:${job%%;*}" evaluate.sbatch
```

The default array maps tasks 0–4 to the five YAML seeds in order. To limit concurrency to two GPUs, use `sbatch --array=0-4%2 train.sbatch`. If you change the seed list, set the last array index to its length minus one. For a short cluster test use `sbatch --array=0 train.sbatch --stop 50 --test-dir smoke`.

## Resume and tune

Each fit saves the model, Adam state, scheduler, replay buffer and random states to `results/train/<seed>/B/latest.pt` every 25 updates. Repeat the same command or resubmit the corresponding array task to resume. The final policy is `step005000.pt` under the default configuration. B identifies the original experiment in output paths.

Changes to the evaluation section of `config.yaml` are compatible with training recovery, including checkpoints from `c9306cc` and `7990f80`. The trainer checks the original training code, data and resolved training settings before resuming. For example, rerun `python3 fit.py --seed 17` to resume the default run. Look for the saved update number in the log.

If training settings changed, the error lists the differences. Restore the original values to resume. To train with the new settings and keep the old checkpoint, choose a new run name.

```bash
export ARGFLOW_RUN=batch128
python3 fit.py --seed 17
```

Keep the same environment variable for all seeds, resubmissions, evaluation and analysis. The example writes under `results/runs/batch128/`. Reusing that name resumes its own checkpoint. Run `unset ARGFLOW_RUN` to return to the default `results/` directory. A separate `--test-dir` still takes precedence for training smoke tests.

The original experiment ran on CPU. CUDA uses a different random stream for action selection. Timing and metrics can differ across devices. Neural evaluation and gradients run on the training device while environment transitions and feature construction use CPU work. The default disables mixed precision. Check that the smoke run succeeds before increasing the batch size or changing the precision.

## GPU inference

The default budget is **1,024 histories per model** (5,120 across five seeds). For 512 per model, leave `evaluation.banks` at 2 and set `evaluation.draws` to 256. The rollout batch of 128 is independent of the training batch. Two banks retain the between-bank diagnostics, but those estimates are noisy. Use this budget for quick comparisons. Rare extreme weights can be absent, so avoid comparing these ESS estimates directly with the earlier 20 × 8,192 benchmark.

After the configured fits finish, run `sbatch evaluate.sbatch` or use these commands from an interactive GPU allocation.

```bash
python3 -B -u evaluate_all.py
python3 -B -u analyze.py
```

One CUDA worker runs the policy, samples actions and rescores proposal probabilities. State transitions, conditional waiting times, likelihood checks, tree reconstruction and final statistics run on CPU. Each bank has separate random streams for actions, links and waiting times. Resuming after a completed bank preserves the other banks' seeds. CPU and CUDA samples differ. For CPU inference, run `python3 -B -u evaluate_all.py --device cpu --workers 2`, followed by the same analysis command. Requesting CUDA without a visible GPU fails explicitly.

For a single-seed study, set `seeds: [17]` to evaluate just that checkpoint. Completed fits from the previous ICML release can be evaluated with new evaluation settings. Keep their training settings, code, input data and complete `results/train` directory. When changing inference settings or devices, archive existing evaluation outputs first, including `results/eval` and summary CSVs. The sampler refuses to mix protocols in one directory.

The sampler checks support, likelihood and selected proposal densities. It checks S4 inputs and independent scoring code against the hashes in `reference/e51.json`. Policy code must match its own training run.

- `results/summary.csv` and `results/per_fit.csv` give pooled ESS fractions, weight concentration, evidence variability and individual bank summaries. Pooling uses all raw weights per seed. The headline ESS fraction is the geometric mean across seeds.
- `results/banks.csv` gives each bank's ESS, largest weights and timing.
- `results/biology_summary.csv` and `results/reconstruction.csv` compare direct sampling with self-normalized importance sampling, including pairwise TMRCA RMSE, rooted RF, clade Brier and recombination errors.

## Tests

```bash
python3 -B -m pytest -q -rs
```

Run the baseline tests before tuning. They check the default settings, Slurm seed assignment, recovery through the first replay step, bank reproducibility and proposal densities. On a GPU they also exercise CUDA training, resume and sampling. Without CUDA, the tests check for an explicit error. Optional parity tests use ArviZ and the local E5.4 archive when available.
