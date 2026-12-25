"""Load the shared ICML training and evaluation settings from config.yaml."""
import hashlib
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
CONFIG = ROOT / "config.yaml"
VARIANT = "B"  # E5.4 identifier retained in checkpoints and output paths.


def _keys(mapping, names, section):
    expected = set(names.split())
    if not isinstance(mapping, dict) or set(mapping) != expected:
        actual = set(mapping) if isinstance(mapping, dict) else set()
        raise ValueError(f"Check {section} keys. Missing {expected - actual}, unexpected {actual - expected}")


def _positive_counts(mapping, keys):
    for key in keys.split():
        if type(mapping[key]) is not int or mapping[key] < 1:
            raise ValueError(f"{key} must be a positive integer")


def load_config(path=CONFIG):
    cfg = yaml.safe_load(path.read_text())
    _keys(cfg, "observation seeds training evaluation", "config")
    if cfg["observation"] != "data/S4/test.jsonl":
        raise ValueError("This benchmark expects the S4 observation")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Use distinct nonnegative integer seeds")
    tr, ev = cfg["training"], cfg["evaluation"]
    _keys(tr, "device threads steps width depth pair_features flow_prior mutation_base amp "
          "arm lam tb_weight lr flow_lr clip batch explore replay_mode capacity replay "
          "replay_top_fraction chunk cap save_every log_every", "training")
    _keys(ev, "device master key_step banks draws batch cap paired_keys", "evaluation")
    _positive_counts(tr, "threads steps width depth batch capacity chunk cap save_every log_every")
    _positive_counts(ev, "master key_step banks draws batch cap")
    for name in ("training", "evaluation"):
        if cfg[name]["device"] not in ("cpu", "cuda"):
            raise ValueError(f"{name} device must be cpu or cuda")
    if any(type(tr[k]) is not bool for k in ("amp", "pair_features", "flow_prior")):
        raise ValueError("Use true or false for amp, pair_features and flow_prior")
    for k in ("lr", "flow_lr", "clip", "lam", "tb_weight", "replay_top_fraction"):
        if type(tr[k]) not in (float, int) or not math.isfinite(tr[k]):
            raise ValueError(f"{k} must be a finite number")
    if min(tr["lr"], tr["flow_lr"], tr["clip"]) <= 0:
        raise ValueError("Learning rates and clip must be positive")
    if any(type(tr[k]) is not int or tr[k] < 0 for k in ("replay", "explore")):
        raise ValueError("Replay and exploration counts must be nonnegative integers")
    if ev["paired_keys"] is not True or ev["banks"] < 2 or ev["draws"] < 32 or ev["draws"] % ev["batch"]:
        raise ValueError("Use paired keys, at least two banks and at least 32 draws in full batches")
    return cfg


CONFIGURED = load_config()
PLAN = dict(seeds=CONFIGURED["seeds"], observation=CONFIGURED["observation"],
            updates=CONFIGURED["training"]["steps"], arms={VARIANT: CONFIGURED["training"]},
            stages={"final": "End of cosine schedule"}, evaluation=CONFIGURED["evaluation"])


def training_settings(seed, device=None, out=None):
    """Construct the same effective settings for a fresh fit and for evaluation."""
    if seed not in PLAN["seeds"]:
        raise ValueError(f"Seed {seed} is not listed in config.yaml")
    settings = CONFIGURED["training"].copy()
    if device is not None:
        settings["device"] = device
    return dict(settings, seed=seed, data=PLAN["observation"], variant=VARIANT,
                out=str(out or Path("results/train") / str(seed) / VARIANT),
                decay_steps=settings["steps"], hybrid_flow="shared")


def check_training_sources(stamp):
    """Check completed fits, including the original ICML loader from c9306cc.

    The YAML also holds inference settings. The sampler checks every resolved
    training option against both the checkpoint and config.json and records
    the current YAML hash separately for evaluation.
    """
    previous_loader = "e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a"
    if not stamp or "config.yaml" not in stamp:
        raise ValueError("Missing training source hashes")
    for name, digest in stamp.items():
        if name == "config.yaml" or (name == "configuration.py" and digest == previous_loader):
            continue
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source changed at {name}")
