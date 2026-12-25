# ARGFlow E5.5 on a GPU cluster

This standalone branch runs the two 10,000-update marginalized ARGFlow fits on the simulated S4 panel. Each arm has five seeds. The shared transformer has 42,383 parameters. Arm A uses SubTB λ = 0.90 and arm B uses λ = 0.99. Both draw two of eight paths from high-weight replay after the first 32 updates. Time is integrated during training and sampled conditionally during inference.

This checkout compares steps 5,000 and 10,000 **within the same cosine schedule**. The separate 5,000-update schedule and archived results are outside this branch. The observation and simulated truth are included. Only evaluation uses truth. See [protocol.json](protocol.json) for the settings.

## Setup

Use a writable checkout on storage shared by the compute nodes. Activate a Linux Python environment with CUDA-enabled PyTorch compatible with your cluster. Run the commands below from the checkout root. Add your site's account, partition and GPU type to the submission commands as needed.

```sh
python3 -m pip install -r requirements.txt
```

On an allocated GPU node, check the environment and run the tests. The CUDA test trains one update and resumes for a second update when a GPU is visible. On CPU it checks for an explicit error if CUDA is requested. Two optional tests use ArviZ and a sibling E5.3 archive.

```sh
python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
python3 -B -m pytest -q -rs
```

## Try one GPU first

Submit one 50-update test from the login node. It covers the start of replay. Check the Slurm log for the device name, timing, warnings and completion.

```sh
sbatch --array=0 train.sbatch --stop 50 --test-dir smoke
```

For an interactive GPU allocation, the equivalent command is

```sh
python3 -B -u fit.py A 17 --device cuda --stop 50 --test-dir smoke
```

Run without the stop and test-directory options for a full fit. Direct calls to fit.py default to CPU. Training uses CUDA for the neural network and loss, with Python and CPU work for environment transitions and feature construction. CUDA uses a different random stream for actions. PyTorch prefers deterministic kernels and warns when a deterministic CUDA implementation is unavailable. Do not assume bitwise agreement with CPU, or a speedup at this small batch size.

## Run both arms and evaluate

Submit one job array with one GPU per task. The second command schedules the CPU evaluation only after all ten fits succeed. The same activated Python environment must be available inside both jobs.

```sh
job=$(sbatch --parsable train.sbatch) &&
sbatch --dependency="afterok:${job%%;*}" evaluate.sbatch
```

Use `sbatch --array=0-9%2 train.sbatch` in the first command to cap concurrency at two GPUs. The tasks alternate A and B for seeds 17, 27, 37, 47 and 57. The resource requests are starting points. Adjust time limits using the pilot on your hardware.

The trainer saves the optimizer, replay buffer and random state every 25 steps. Resubmit the same array indices in the same checkout to resume from the latest checkpoint. Keep a separate checkout for changes to code, inputs or training device. Requeue a dependent evaluation against the replacement job if a training job fails.

## Outputs

- `results/train/<seed>/<arm>/` holds training logs, configuration, checkpoints and source hashes.
- `results/mid/` and `results/eval/` contain CPU inference at 5,000 and 10,000 updates. Each checkpoint uses 20 banks of 8,192 independent proposal draws. Bank keys match between arms and stages.
- `results/summary.csv`, `results/per_fit.csv` and `results/banks.csv` report pooled ESS fractions, weight concentration, evidence variation and reconstruction diagnostics. Each fit pools all 163,840 raw weights before computing ESS. Compare the paired seeds in per_fit.csv.
- `results/reconstruction.csv` and `results/biology_summary.csv` compare direct and self-normalized importance sampling.

To run the evaluation without Slurm after all fits finish, use the following commands on a CPU node. The sampler uses 12 processes plus up to four biological scoring workers. The analysis uses six workers.

```sh
python3 -B evaluate_all.py --workers 12
python3 -B analyze.py
```

The sampler checks the inference code and simulated inputs against the hashes in `reference/e51.json`. The historical sampling script itself is excluded from that comparison. This branch records its own sampler hash with each evaluation. Training logs, banks and checkpoints are excluded from Git.
