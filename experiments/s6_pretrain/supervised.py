"""Supervised pretraining on independent S6 simulations, without reading any panel files."""
import argparse
import hashlib
import json
import math
import os
import uuid
import time
from pathlib import Path

import numpy as np
import torch

from configuration import ROOT, load_config
from environment import State
from training import network, read_checkpoint
from training.engine import atomic_save

from .cached import build_cache, cached_loss
from .generate import (MODEL_SEED, S6, TARGET_SEED, TRAIN_SEED, VALID_SEED,
                       example, load_dataset)

PROFILE = ROOT / "configs/s6-snp-adaptive-ess.yaml"
SOURCES = ("experiments/s6_pretrain/supervised.py", "experiments/s6_pretrain/cached.py",
           "experiments/s6_pretrain/generate.py", "configuration.py", "environment/__init__.py",
           "policy/__init__.py", "policy/features.py", "policy/snp.py", "simulation/hudson.py",
           "training/__init__.py", "training/engine.py")


def teacher_loss(model, batch, chunk, *, backward=False, as_tensor=False):
    """Mean path NLL. Backpropagate per chunk to bound activation memory."""
    states, columns, widths = [], [], []
    device = next(model.parameters()).device
    total = torch.zeros((), device=device, dtype=torch.float64)

    def flush():
        logp, _ = model(states)
        rows = torch.arange(len(states), device=device)
        chosen = logp[rows, torch.as_tensor(columns, device=device)]
        # An action predicting a bin assigns uniform mass to links within it.
        loss = (sum(widths) - chosen.sum()) / len(batch)
        if backward:
            loss.backward()
        total.add_(loss.detach())
        states.clear()
        columns.clear()
        widths.clear()

    for obs, actions in batch:
        state = State.initial(obs, snp_bins=model.snp_bins)
        for action in actions:
            col, width = state.selection(action)
            states.append(state)
            columns.append(col)
            widths.append(math.log(width))
            state = state.step(action)
            if len(states) == chunk:
                flush()
        if not state.terminal:
            raise ValueError("Incomplete simulated history")
    if states:
        flush()
    return total if as_tensor else total.item()


def _data(data_dir, train_size, valid_size):
    if data_dir is not None:
        train, valid, digest = load_dataset(data_dir)
        for size, rows in ((train_size, train), (valid_size, valid)):
            if size is not None and size != len(rows):
                raise ValueError("Requested split size differs from the data manifest")
        return train, valid, digest
    train_size = 59000 if train_size is None else train_size
    valid_size = 5000 if valid_size is None else valid_size
    if min(train_size, valid_size) < 1:
        raise ValueError("Expected positive split sizes")
    train = [example("train", i) for i in range(train_size)]
    valid = [example("valid", i) for i in range(valid_size)]
    # Record the actual simulated inputs, including sampled mutation orders.
    digest = hashlib.sha256()
    for obs, actions in train + valid:
        digest.update(repr((obs, actions)).encode())
    return train, valid, digest.hexdigest()


def pretrain(out, *, train_size=None, valid_size=None, epochs=500, batch=128, chunk=None,
             device="cpu", lr=1e-3, data_dir=None, workers=0, cache="auto", cache_mib=0,
             resume=False, wandb_project=None):
    """Fit or resume at an epoch boundary. Both paths use complete-history likelihoods."""
    out = Path(out)
    gpu = device == "cuda"
    if gpu and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable with PyTorch {torch.__version__}. Check the GPU allocation.")
    if chunk is None:
        chunk = 2048 if gpu else 256
    if min(epochs, batch, chunk) < 1 or min(workers, cache_mib) < 0 or not 0 < lr < math.inf:
        raise ValueError("Check sizes, workers, cache limit and learning rate")
    if cache == "auto":
        cache = "cpu" if gpu else "off"
    if cache not in ("cpu", "cuda", "off") or (cache == "cuda" and not gpu):
        raise ValueError("Use a compatible cache and training device")
    if not resume and out.exists():
        raise FileExistsError(f"Choose a new run or use --resume: {out}")
    if resume and not (out / "latest.pt").is_file():
        raise ValueError("No pretraining recovery checkpoint in this directory")
    if wandb_project:
        import wandb

    cfg = load_config(PROFILE)["training"]
    cfg.update(device=device, seed=MODEL_SEED)
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    rng = np.random.default_rng(MODEL_SEED)
    if gpu:
        print(f"Pretraining on {torch.cuda.get_device_name(0)}", flush=True)
        torch.cuda.reset_peak_memory_stats()
    model = network(cfg).to(device)
    model.flow_head.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=lr, fused=gpu)
    start = time.perf_counter()
    train, valid, digest = _data(data_dir, train_size, valid_size)
    ntrain = sum(len(a) for _, a in train)
    nvalid = sum(len(a) for _, a in valid)
    print(f"{ntrain} training actions, {nvalid} validation actions", flush=True)
    specs = dict(simulator=S6, train_seed=TRAIN_SEED, valid_seed=VALID_SEED,
                 model_seed=MODEL_SEED, excluded_seed=TARGET_SEED, dataset_sha256=digest,
                 train_size=len(train), valid_size=len(valid), batch=batch, chunk=chunk, lr=lr,
                 device=device, cache=cache, profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
                 sources={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES})
    first_epoch, step, previous_seconds = 0, 0, 0.
    best = None
    history = []
    if resume:
        saved = read_checkpoint(out / "latest.pt")
        if saved["pretrain"] != specs or saved["config"] != cfg:
            raise ValueError("Pretraining code, data or configuration changed")
        history, best, step = saved["history"], saved["best"], saved["step"]
        first_epoch = history[-1]["epoch"] + 1
        if epochs < first_epoch - 1:
            raise ValueError("Cannot rewind a saved fit")
        previous_seconds = history[-1]["seconds"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["shuffle"]
        if best is not None:
            atomic_save(best, out / "best.pt")
        if first_epoch > epochs:
            return out / "best.pt"

    cache_bytes = 0
    if cache != "off":
        rows, cache_bytes = build_cache(train + valid, cfg, chunk, torch.device(cache), workers, cache_mib)
        train, valid = rows[:len(train)], rows[len(train):]
        del rows
    if gpu:
        torch.cuda.synchronize()
    prep_seconds = time.perf_counter() - start
    if not resume:
        out.mkdir(exist_ok=False, parents=True)
    settings = dict(specs, epochs=epochs, workers=workers, cache_mib=cache_mib,
                    cache_bytes=cache_bytes, prepare_seconds=prep_seconds)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    log_path = out / "history.jsonl"
    # Recovery is authoritative if an interruption occurred during log writes.
    log_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in history))
    tracker = None
    if wandb_project:
        identity = out / "wandb_id"
        if not identity.exists():
            identity.write_text(uuid.uuid4().hex[:16])
        offline = os.environ.get("WANDB_MODE") in ("offline", "disabled", "dryrun")
        tracker = wandb.init(project=wandb_project, name=f"{out.parent.name}-{out.name}",
                             id=identity.read_text().strip(), resume=None if offline else "allow",
                             config=settings, settings=wandb.Settings(console="off", disable_git=True,
                                                                       disable_code=True))

    def objective(examples, backward):
        if cache == "off":
            return teacher_loss(model, examples, chunk, backward=backward, as_tensor=True)
        return cached_loss(model, examples, chunk, backward=backward)

    try:
        for epoch in range(first_epoch, epochs + 1):
            epoch_start = time.perf_counter()
            total = torch.zeros((), device=device, dtype=torch.float64)
            if epoch:
                model.train()
                order = rng.permutation(len(train))
                for index in range(0, len(train), batch):
                    examples = [train[i] for i in order[index:index+batch]]
                    opt.zero_grad(set_to_none=True)
                    total.add_(objective(examples, True), alpha=len(examples))
                    torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"], error_if_nonfinite=True)
                    opt.step()
                    step += 1
            # Synchronize just for epoch statistics, not for every loss or chunk.
            train_nll = total.item()
            train_seconds = time.perf_counter() - epoch_start
            model.eval()
            with torch.no_grad():
                valid_nll = objective(valid, False).item()
            row = dict(epoch=epoch, step=step, train_actions=ntrain, valid_actions=nvalid,
                       train_nll_per_action=train_nll/ntrain if epoch else None,
                       valid_nll_per_action=valid_nll*len(valid)/nvalid, valid_nll_per_path=valid_nll,
                       actions_per_second=ntrain/train_seconds if epoch else None,
                       seconds=previous_seconds + time.perf_counter()-start)
            if gpu:
                row.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            line = json.dumps(row, allow_nan=False)
            history.append(row)
            improved = epoch and (best is None or valid_nll < best["validation"]["valid_nll_per_path"])
            if improved:
                weights = {k: v.detach().to("cpu", copy=True) for k,v in model.state_dict().items()}
                best = dict(kind="s6_policy_pretrain", model=weights, config=cfg, step=step,
                            pretrain=specs, validation=row)
            atomic_save(dict(model=model.state_dict(), config=cfg, optimizer=opt.state_dict(),
                             step=step, shuffle=rng.bit_generator.state, history=history,
                             best=best, pretrain=specs), out / "latest.pt")
            if improved:
                atomic_save(best, out / "best.pt")
            with log_path.open("a") as log:
                print(line, file=log)
            print(line, flush=True)
            if tracker is not None:
                tracker.log({f"pretrain/{k}": v for k, v in row.items() if v is not None}, step=step)
    finally:
        if tracker is not None:
            tracker.finish()
    return out / "best.pt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data-dir", type=Path, help="Directory from experiments.s6_pretrain.generate")
    parser.add_argument("--train-size", type=int, help="Default 59000 or use dataset manifest")
    parser.add_argument("--valid-size", type=int, help="Default 5000 or use dataset manifest")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--chunk", type=int, help="States per pass, default 2048 CUDA, 256 CPU")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--workers", type=int, default=0, help="Parallel workers for feature preparation")
    parser.add_argument("--cache", choices=("auto", "cuda", "cpu", "off"), default="auto",
                        help="auto caches in host memory on CUDA and uses the reference scorer on CPU")
    parser.add_argument("--cache-mib", type=int, default=0, help="Optional feature cache size limit")
    parser.add_argument("--resume", action="store_true", help="Continue through --epochs total epochs")
    parser.add_argument("--wandb-project", help="Opt in to W&B tracking for pretraining")
    pretrain(**vars(parser.parse_args()))
