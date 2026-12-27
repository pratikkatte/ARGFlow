# S6-only pretraining and adaptation

This experiment tests whether an encoder and policy trained on independent draws from the S6 simulator improve the proposal for one fixed observation. All panels have 10 haplotypes, 25,000 bases, Ne = 10,000 and per-generation per-base mutation and recombination rates of 1e-8. There is no selection on the number of SNPs, observed conflicts or hidden trajectory length.

## Run on a CUDA server

Use the repository root and a Python 3.10+ environment with the packages in `requirements.txt` and CUDA-enabled PyTorch. Allocate one GPU. The existing [S6 adaptive ESS profile](../../configs/s6-snp-adaptive-ess.yaml) targets an 80 GB A100. Keep run directories on persistent storage when resuming across jobs.

```bash
python -m pytest -q test_s6_cache.py test_tensor_conditional.py
wandb login
bash experiments/s6_pretrain/run_cuda.sh results/s6-smoke --smoke
bash experiments/s6_pretrain/run_cuda.sh results/s6-full
```

The launcher first compares the cached action likelihood and gradients with the full menu on the allocated device. It exits on disagreement or missing CUDA. It reports median forward and backward time for a fixed batch after warm-up, with feature preparation time listed separately. Use `python -m experiments.s6_pretrain.benchmark --device cuda` to run just this check. The results describe supervised scoring. Measure the full fit separately using the logs below.

The smoke test generates 32 training and 8 validation histories, trains one epoch, fine-tunes through update 34 and reloads the checkpoint for update 35. This crosses the replay boundary at update 32. The full launcher generates 59,000 training and 5,000 validation histories, trains for 500 epochs in batches of 128 histories (230,500 optimizer steps), selects the best trained epoch by validation likelihood and fine-tunes for 5,000 updates on the reserved S6 observation. Scratch training is a separate command below. Smoke and full runs use the same deterministic simulation streams, so smoke examples are a prefix of the corresponding full split.

For an interrupted run, repeat the original command with `--resume`. Keep `--smoke` when resuming a smoke test. Use a new directory to change the simulation, model or training settings. The supervised fit restores the optimizer and shuffle stream at epoch boundaries. The target fit saves recovery checkpoints every 25 updates and restores the optimizer, replay buffer, scheduler and random streams. The training code checks recorded sources, settings and input hashes.

The launcher accepts `PYTHON`, `WORKERS` (default 4), `CACHE` (default `cpu` for full runs and `cuda` for smoke tests) and `CHUNK` (default 2048) as environment variables. Use at least one worker for the launcher. These cache and chunk settings apply to pretraining. Fine-tuning uses the CUDA profile, including a 48 GiB activation checkpoint threshold. Adjust that profile **before** starting if targeting a smaller GPU.

## Run individual stages

The standalone generator only needs Python and NumPy. It creates a new directory, checks each ordered history, and writes two JSONL files plus a manifest with seeds, counts, and SHA-256 checksums. All three filenames are ignored by Git. The generator refuses to overwrite a directory. The same inputs and software environment give identical files with different worker counts.

```bash
run=results/s6-manual
python -m experiments.s6_pretrain.generate "$run/data" --train-size 59000 --valid-size 5000 --workers 4
python -m experiments.s6_pretrain.supervised "$run/pretrain" --data-dir "$run/data" \
    --device cuda --workers 4 --cache cpu --batch 128 --chunk 2048 --epochs 500
python -m experiments.s6_pretrain.finetune "$run/warm" --initial-policy "$run/pretrain/best.pt"
```

Pretraining caches fixed simulation features once. It retains all possible event types, every candidate for the demonstrated event type, and all bins for the demonstrated candidate. These are the three normalizers required for the exact action probability. It recomputes learned embeddings and logits after every update. The batch counts complete histories. The chunk limit bounds visited states per backward pass while preserving the batch gradient.

The full run streams cached features from host RAM to CUDA. A 32-history sample suggests about 69 GiB for the full cache alone. Allow additional RAM for histories and workers, or set `CACHE=off` to recompute features.

The GPU cache has a tensor payload limit of half the free device memory at startup. Set `--cache-mib` to tighten the limit. Use `--cache cpu` to stream host features with pinned buffers or `--cache off` to recompute full menus on every pass. Use `--workers 0` on the supervised command for serial packing. Add `--wandb-project PROJECT` to that command for optional pretraining metrics if W&B is installed and configured. The launcher enables W&B for both stages by default. It logs pretraining metrics each epoch and follows fine-tuning and evaluation metrics in a separate run. Both use project `ARGFlow` unless overridden with `WANDB_PROJECT`. Set `WANDB_ENTITY` to choose a team. Online resumes reuse each stage’s run ID. Use `WANDB_MODE=offline` for local W&B runs or `WANDB_MODE=disabled` for JSONL only. Standalone fine-tuning also accepts `--wandb-project PROJECT`.

During target adaptation, the model uses conditional SubTB and adaptive ESS with 128 paths per update, including 32 replay paths once the 4,096-path FIFO fills. The conditional loss reuses tensor snapshots for legal adjacent swaps and falls back to sparse scoring when a snapshot is unavailable or a swap exceeds tensor capacity. The loss coefficients and adaptive tempering match the S6 adaptive ESS profile.

| Output under the run directory | Contents |
|---|---|
| `pretrain/settings.json` | Dataset fingerprint, seeds, cache footprint and setup time |
| `pretrain/history.jsonl` | Initial validation, epoch losses, training actions/s and peak GPU memory |
| `pretrain/best.pt`, `pretrain/latest.pt` | Selected policy and full recovery state |
| `warm/monitor.jsonl` | ESS, maximum weight, log-weight statistics and lengths over 1,024 fresh histories every 500 updates |
| `warm/performance.jsonl` | Wall time, updates/s and peak memory for each completed invocation |

## Compare with training from scratch

Use the same seed, target observation and update budget. Use `run=results/s6-full` if you used the full launcher above.

```bash
python -m experiments.s6_pretrain.finetune "$run/scratch"
python -m experiments.s6_pretrain.compare "$run"/{scratch,warm}/step{000000,000500,001000,005000}.pt \
    --master 67111 --master 67112 --master 67113 --batch 128 --draws 1024 --pool
```

Account for the extra supervised computation when comparing wall time. For a fixed observation, expected log importance weight equals log evidence minus reverse KL from the proposal to the ordered-history posterior. It can improve even when a rare draw dominates the second moment. Report pooled ESS and the largest weight separately. This is one target, so it cannot establish generalization across S6 panels.

## Historical CPU pilot results

These results used rolling ESS at commit `be4e185`. Current runs use adaptive ESS.

The 512 training panels contained 65,734 actions. The 64 validation panels contained 8,100 actions. Over four epochs (128 optimizer steps) the validation negative log likelihood fell from 6.615 to 6.374 nats per action. Epoch 4 had the lowest validation loss. The model has 42,383 parameters in both arms.

Each row combines three independent banks of 128 fresh paths on the same target. Checkpoints are frozen during sampling.

| Target updates | Initialization | Mean log weight | Variance of log weights | Mean decisions | Largest weight | ESS out of 384 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Scratch | −641.9 | 24,087 | 344 | 99.97% | 1.001 |
| 0 | Pretrained | −488.4 | 3,362 | 301 | >99.99% | 1.000 |
| 25 | Scratch | −667.6 | 43,874 | 414 | 99.91% | 1.002 |
| 25 | Pretrained | −509.6 | 22,591 | 332 | 86.68% | 1.301 |
| 50 | Scratch | −715.3 | 34,767 | 376 | 97.71% | 1.047 |
| 50 | Pretrained | −489.9 | 6,320 | 337 | 68.74% | 1.771 |

The pretrained policy produced higher mean log weights in all nine paired banks. Its step-50 mean was close to its step-zero mean. The gap widened mainly because the scratch policy got worse early in training. Both policies still had extreme weight concentration. Policy gradients were clipped on every update in both arms. This pilot measures early behavior on a single target and optimizer seed, with extra compute for pretraining.

### Independent check at update 50

I repeated the frozen evaluation with eight new streams of 128 paths each. The pretrained policy improved mean log weight and log-weight variance in all eight comparisons. Its ESS was higher in only three. The large ESS gain suggested by the smaller sample did not hold up.

| Initialization | Mean log weight | Variance of log weights | Mean decisions | Largest weight | ESS out of 1,024 |
|---|---:|---:|---:|---:|---:|
| Scratch | −712.1 | 45,397 | 380 | 99.77% | 1.005 |
| Pretrained | −488.9 | 7,321 | 350 | 95.26% | 1.099 |

The rolling ESS multiplier was below 0.000001 on 18 of 18 post-warmup updates for scratch and 17 of 18 for the pretrained arm. This records the multiplier before gradient clipping. It does not measure the optimizer's parameter change.

## Data separation

| Purpose | Random seed | Inputs |
|---|---:|---|
| Supervised training | 31001 | New simulations and their ordered events |
| Model selection | 31002 | Independent simulations and their ordered events |
| Model initialization and shuffling | 31003 | Network and permutation RNGs |
| S6 adaptation | 90326 (panel), 1 (optimizer run) | Only the observation in `data/S6/test.jsonl` |
| Sampling evaluation | 67111, 67112, 67113 | Fresh draws from each frozen policy on that observation |

The full 90326 simulation seed is excluded during supervised training and checkpoint selection. Each training example uses a separate random stream for mutation order. Within each waiting interval, mutation assignments are unordered in the simulator, so we draw a uniform permutation before the corresponding physical event. Each action is scored in the state reached by the preceding simulated actions. Recombination scores include the probability of the exact link within its bin.

The pretraining objective sums the negative log action probabilities within each complete history and averages over histories. The separate validation split selects the epoch with the lowest mean negative log probability per history. The flow head is inactive. Fine-tuning transfers the encoder and policy weights only. Both arms use the same seed for a fresh flow head, analytical flow prior, empty replay and optimizer initialization. Neither the adaptation nor the importance sampling evaluation reads the target genealogy.

## Run the CPU pilot with adaptive ESS

Run from the project root in the ARGFlow Python environment. Use a new directory for a new comparison.

```bash
run=results/runs/s6-only-replication
python -m experiments.s6_pretrain.supervised "$run/pretrain" --train-size 512 --valid-size 64 --epochs 4 --batch 16 --chunk 128
python -m experiments.s6_pretrain.finetune "$run/scratch" --pilot --stop 50
python -m experiments.s6_pretrain.finetune "$run/warm" --pilot --stop 50 --initial-policy "$run/pretrain/best.pt"
python -m experiments.s6_pretrain.compare "$run"/{scratch,warm}/step{000000,000025,000050}.pt \
    --master 67111 --master 67112 --master 67113 --batch 32 --draws 128 --pool
```

The pilot keeps the 5,000-step learning rate schedule and pauses after update 50. It uses the sparse CPU implementation, batch 8, two replay paths and a replay capacity of 256. The first 32 updates fill replay. Every update is logged. Step zero is the policy before any updates on the target panel. Removing `--pool` prints one row per independent bank. Pooling accounts for different weight sums across banks.

To reproduce the second evaluation without retraining, run

```bash
python -m experiments.s6_pretrain.compare "$run"/{scratch,warm}/step000050.pt \
    --master 68101 --master 68102 --master 68103 --master 68104 \
    --master 68105 --master 68106 --master 68107 --master 68108 \
    --batch 32 --draws 128 --pool
```

To continue an existing pilot arm, use `python -m experiments.s6_pretrain.finetune "$run/warm" --pilot --resume --stop 100` and the same command for scratch. Resume restores the saved model, optimizer, replay and RNG state. Do not pass the initialization checkpoint again.
