"""Read and validate ARGFlow launch settings without importing PyTorch."""
import hashlib
import math
import os
from pathlib import Path
import re
import site
import sys

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.yaml"

# Defaults for options absent from older YAML files and checkpoints.
ROLLOUT_BACKENDS = ("auto", "sparse", "tensor", "compiled")
DEFAULT_ROLLOUT_BACKEND = "auto"
TRACE_DEFAULTS = dict(compact_traces=False, trace_budget_mib=1280, activation_checkpoint_mib=None,
                      wide_lineages=20, wide_intervals=40)
CONDITIONAL_DEFAULTS = dict(conditional_weight=10., conditional_pairs=8,
                            ess_weight=0., ess_prefix_mix=0., ess_gamma=0.)
TRAINING_DEFAULTS = dict(snp_bins=False, snp_mix=0.5, objective="SubTB", flow="shared", accum=1, split_scale=1., clip_mode="global",
                         rollout_backend=DEFAULT_ROLLOUT_BACKEND, **TRACE_DEFAULTS, **CONDITIONAL_DEFAULTS,
                         decay_steps=None, min_lr_ratio=.1, snapshot_every=500, probe_every=0,
                         progress_every=None)
LOG_SETTINGS = ("log_every", "probe_every", "progress_every")
RETIRED_SETTINGS = ("ess_window", "replay_gamma")
TRAINING_KEYS = ("device threads steps width depth pair_features flow_prior mutation_base amp "
                 "lam tb_weight lr flow_lr clip batch explore replay_mode capacity replay "
                 "replay_top_fraction chunk cap save_every log_every")
LEGACY_FILES = dict(latest="latest.pt", snapshot="step{step:06d}.pt", history="train.jsonl")
LEGACY_PATHS = dict(runs="runs", train="train", eval="eval", fit="{seed}/{variant}", **LEGACY_FILES)


def prefer_conda_packages():
    """Keep a user-site Torch from shadowing the interpreter's Conda build."""
    user = site.getusersitepackages()
    if user not in sys.path or not (Path(sys.prefix) / "conda-meta").is_dir():
        return
    index = sys.path.index(user)
    for directory in site.getsitepackages([sys.prefix]):
        if directory in sys.path[index + 1:] and (Path(directory) / "torch/__init__.py").is_file():
            # Preserve user-only packages and the priority of project imports.
            sys.path.remove(directory)
            sys.path.insert(index, directory)
            break


def _keys(mapping, names, section, optional=()):
    required = set(names.split())
    actual = set(mapping) if isinstance(mapping, dict) else set()
    missing, unexpected = required - actual, actual - required - set(optional)
    if missing or unexpected:
        raise ValueError(f"Check {section} keys. Missing {missing}, unexpected {unexpected}")


def _counts(mapping, keys, minimum=1):
    for key in keys.split():
        if type(mapping[key]) is not int or mapping[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")


def _name(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"{field} must be a single directory name, e.g. batch128")
    return value


def fit_directory(base, paths, seed, variant):
    """Use the same per-fit layout for checkpoints, sampling and analysis."""
    return Path(base) / paths["fit"].format(seed=seed, variant=variant)


def _paths(cfg):
    paths = cfg.get("paths", {})
    if not isinstance(paths, dict) or paths.keys() - LEGACY_PATHS.keys():
        raise ValueError(f"Expected paths with keys from {', '.join(LEGACY_PATHS)}")
    paths = {**LEGACY_PATHS, **paths}
    for key, value in paths.items():
        if not isinstance(value, str) or not value.strip() or Path(value).is_absolute() or ".." in Path(value).parts:
            raise ValueError(f"paths.{key} must be a relative path under output_dir")
    template = paths["fit"]
    remainder = template.replace("{seed}", "").replace("{variant}", "")
    if "{" in remainder or "}" in remainder or Path(template) == Path("."):
        raise ValueError("paths.fit must name a folder and can use {seed} and {variant}")
    if len(cfg["seeds"]) > 1 and "{seed}" not in template:
        raise ValueError("paths.fit must include {seed} to separate multiple seeds")
    if Path(paths["train"]) == Path(paths["eval"]):
        raise ValueError("Use separate training and evaluation directories")
    # Keep all checkpoint files inside their locked fit directory. Only the
    # snapshot filename varies by update, with optional zero padding.
    snapshot = paths["snapshot"]
    if not re.fullmatch(r"[^/{}]*\{step(?::0?[1-9][0-9]?d)?\}[^/{}]*", snapshot):
        raise ValueError("paths.snapshot needs a single {step} or {step:06d} placeholder")
    prefix, suffix = re.split(r"\{step[^}]*\}", snapshot)
    snapshot_pattern = re.escape(prefix) + "[0-9]+" + re.escape(suffix)
    for key in ("latest", "history"):
        name = _name(paths[key], f"paths.{key}")
        if name in ("config.json", "sources.json", "failure.json") or re.fullmatch(snapshot_pattern, name):
            raise ValueError(f"paths.{key} conflicts with another training file")
    if paths["latest"] == paths["history"]:
        raise ValueError("Choose distinct filenames for paths.latest and paths.history")
    return paths


def configure(options):
    """Return the effective training settings used by launch, resume and sampling."""
    for key in RETIRED_SETTINGS:
        if key in options:
            raise ValueError(f"{key} is retired. Use ess_gamma and high_weight replay for a new fit.")
    cfg = {**TRAINING_DEFAULTS, **options}
    if cfg["decay_steps"] is None:
        cfg["decay_steps"] = cfg["steps"]
    _counts(cfg, "threads steps decay_steps width depth batch accum chunk cap save_every trace_budget_mib")
    _counts(cfg, "wide_lineages wide_intervals conditional_pairs")
    if cfg["activation_checkpoint_mib"] is not None:
        _counts(cfg, "activation_checkpoint_mib")
    _counts(cfg, "capacity replay explore snapshot_every log_every probe_every", minimum=0)
    if cfg["progress_every"] is not None:
        _counts(cfg, "progress_every")
        if not cfg["log_every"] or cfg["progress_every"] % cfg["log_every"]:
            raise ValueError("progress_every requires a positive log_every that divides it")
    if cfg["width"] < 2:
        raise ValueError("width must be at least two")
    for key in ("amp", "pair_features", "flow_prior", "snp_bins", "compact_traces"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"Use true or false for {key}")
    for key, choices in {
        "device": ("cpu", "cuda"),
        "clip_mode": ("independent", "global"),
        "rollout_backend": ROLLOUT_BACKENDS,
        "flow": ("shared", "action_pool", "detached", "separate", "source"),
        "mutation_base": ("unit", "physical"),
        "objective": ("SubTB", "ConditionalSubTB", "Hybrid", "DB", "TB", "VI"),
        "replay_mode": ("high_weight", "uniform_fifo", "reservoir", "length", "count",
                        "reward", "diverse", "legacy"),
    }.items():
        if cfg[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
    for key in ("lr", "flow_lr", "clip", "snp_mix", "split_scale", "min_lr_ratio", "lam",
                "tb_weight", "conditional_weight", "ess_weight", "ess_prefix_mix", "replay_top_fraction",
                "ess_gamma"):
        if type(cfg[key]) not in (float, int) or not math.isfinite(cfg[key]):
            raise ValueError(f"{key} must be a finite number")
    if min(cfg[k] for k in ("lr", "flow_lr", "clip", "split_scale")) <= 0:
        raise ValueError("Learning rates, clip and split_scale must be positive")
    if not 0 <= cfg["snp_mix"] < 1:
        raise ValueError("snp_mix must be in [0, 1)")
    if not 0 <= cfg["lam"] <= 1 or not 0 <= cfg["min_lr_ratio"] <= 1:
        raise ValueError("lam and min_lr_ratio must be in [0, 1]")
    if cfg["conditional_weight"] < 0:
        raise ValueError("conditional_weight must be nonnegative")
    if cfg["ess_weight"] < 0 or not 0 <= cfg["ess_prefix_mix"] <= 1:
        raise ValueError("Use nonnegative ess_weight and ess_prefix_mix in [0, 1]")
    if cfg["ess_prefix_mix"] and not cfg["ess_weight"]:
        raise ValueError("ess_prefix_mix requires a positive ess_weight")
    if not 0 <= cfg["ess_gamma"] <= 1:
        raise ValueError("ess_gamma must be in [0, 1]")
    if cfg["ess_gamma"] and (not cfg["ess_weight"] or cfg["ess_prefix_mix"]):
        raise ValueError("ess_gamma needs positive ess_weight and zero ess_prefix_mix")
    if cfg["ess_weight"]:
        if cfg["objective"] not in ("SubTB", "ConditionalSubTB"):
            raise ValueError("ess_weight requires SubTB or ConditionalSubTB")
        if cfg["batch"] - cfg["replay"] - cfg["explore"] < 2:
            raise ValueError("ess_weight requires at least two fresh policy draws per microbatch")
    if cfg["tb_weight"] < 0 or (cfg["tb_weight"] and cfg["objective"] != "Hybrid"):
        raise ValueError("Use objective: Hybrid for a nonnegative additional tb_weight")
    if cfg["objective"] == "VI" and (cfg["explore"] or cfg["replay"]):
        raise ValueError("VI requires on-policy paths. Set explore and replay to 0")
    if not 0 < cfg["replay_top_fraction"] <= 1:
        raise ValueError("replay_top_fraction must be in (0, 1]")
    if cfg["replay"] >= cfg["batch"] or cfg["explore"] + cfg["replay"] > cfg["batch"]:
        raise ValueError("Replay must leave a fresh path and room for explore within batch")
    eligible = cfg["capacity"]
    if cfg["replay_mode"] == "high_weight":
        eligible = math.ceil(cfg["replay_top_fraction"] * eligible)
    if cfg["replay"] and (not eligible or
            (cfg["replay_mode"] in ("high_weight", "uniform_fifo") and cfg["replay"] > eligible)):
        raise ValueError("Not enough eligible paths for replay. Check capacity and replay_top_fraction")
    return cfg


def load_config(path=CONFIG):
    return parse_config(Path(path).read_bytes())


def parse_config(source):
    """Load a fit independently of the optional benchmark evaluation section."""
    import yaml

    try:
        cfg = yaml.safe_load(source)
    except yaml.YAMLError as exc:
        raise ValueError(str(exc)) from exc
    if isinstance(cfg, dict) and "seed" in cfg:
        if "seeds" in cfg:
            raise ValueError("Specify either seed or seeds")
        cfg["seeds"] = [cfg.pop("seed")]
    _keys(cfg, "observation seeds training", "config",
          ("output_dir", "paths", "run", "variant", "all_seeds", "evaluation"))
    cfg.setdefault("output_dir", "results")
    cfg.setdefault("variant", "B")
    cfg.setdefault("all_seeds", False)
    for key in ("observation", "output_dir"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must be a nonempty path")
        cfg[key] = str(Path(cfg[key]).expanduser())
    _name(cfg["variant"], "variant")
    cfg["run"] = os.environ.get("ARGFLOW_RUN") or cfg.get("run")
    if cfg["run"] is not None:
        _name(cfg["run"], "run")
    seeds = cfg["seeds"]
    if (not isinstance(seeds, list) or not seeds
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Use distinct nonnegative integer seeds")
    if type(cfg["all_seeds"]) is not bool:
        raise ValueError("all_seeds must be true or false")
    cfg["paths"] = _paths(cfg)
    tr = cfg["training"]
    # Older files used an experiment code for the default shared SubTB model.
    if isinstance(tr, dict) and tr.get("arm") == "G2":
        del tr["arm"]
    _keys(tr, TRAINING_KEYS, "training", TRAINING_DEFAULTS)
    cfg["training"] = configure(tr)
    if isinstance(cfg.get("evaluation"), dict):
        ev = cfg["evaluation"]
        ev.setdefault("rollout_backend", DEFAULT_ROLLOUT_BACKEND)
        has_bank = {"master", "draws", "batch"}.issubset(ev)
        ev.setdefault("monitor_every", 1000 if has_bank else 0)
        _counts(ev, "monitor_every", minimum=0)
        if ev["monitor_every"]:
            if not has_bank:
                raise ValueError("Checkpoint monitoring needs evaluation master, draws and batch")
            _counts(ev, "master draws batch")
            if "monitor.jsonl" in cfg["paths"].values():
                raise ValueError("monitor.jsonl is reserved for checkpoint evaluation")
    return cfg


def output_directory(cfg):
    out = Path(cfg["output_dir"])
    return out / cfg["paths"]["runs"] / cfg["run"] if cfg["run"] else out


def training_settings(seed, device=None, out=None, *, config=None, train_dir=None):
    """Build a fit for a single seed without mutating the loaded YAML."""
    cfg = load_config() if config is None else config
    if seed not in cfg["seeds"]:
        raise ValueError(f"Seed {seed} is not in the configured seeds")
    variant, paths = cfg["variant"], cfg["paths"]
    if out is None:
        base = train_dir if train_dir is not None else output_directory(cfg) / paths["train"]
        out = fit_directory(base, paths, seed, variant)
    return dict(cfg["training"], seed=seed, data=cfg["observation"], variant=variant,
                files={k: paths[k] for k in LEGACY_FILES},
                out=str(out), device=device or cfg["training"]["device"])


def evaluation_plan():
    """Validate the additional requirements of the paired S4 evaluation only."""
    cfg = load_config()
    ev = cfg.get("evaluation")
    _keys(ev, "device rollout_backend master key_step banks draws batch cap paired_keys", "evaluation",
          optional=("monitor_every",))
    _counts(ev, "master key_step banks draws batch cap")
    if ev["device"] not in ("cpu", "cuda"):
        raise ValueError("evaluation device must be cpu or cuda")
    if ev["rollout_backend"] not in ROLLOUT_BACKENDS:
        raise ValueError(f"evaluation.rollout_backend must be one of {', '.join(ROLLOUT_BACKENDS)}")
    if ev["paired_keys"] is not True or ev["banks"] < 2 or ev["draws"] < 32 or ev["draws"] % ev["batch"]:
        raise ValueError("Use paired keys, at least two banks and at least 32 draws in full batches")
    return ROOT / output_directory(cfg), dict(
        seeds=cfg["seeds"], paths=cfg["paths"], observation=cfg["observation"], updates=cfg["training"]["steps"],
        arms={cfg["variant"]: cfg["training"]}, stages={"final": "End of training"}, evaluation=ev)


def normalize_checkpoint(recorded):
    """Translate historical checkpoints for comparison without rewriting their metadata."""
    recorded = {"progress_every": None, "snp_bins": False, "snp_mix": 0.5,
                "files": LEGACY_FILES, "rollout_backend": DEFAULT_ROLLOUT_BACKEND,
                "clip_mode": TRAINING_DEFAULTS["clip_mode"], **TRACE_DEFAULTS, **CONDITIONAL_DEFAULTS, **recorded}
    # The first adaptive ESS checkpoints stored the disabled options of
    # two retired experiments. Never reinterpret enabled options on resume.
    for key in RETIRED_SETTINGS:
        if recorded.pop(key, 0) != 0:
            raise ValueError(f"Checkpoint uses retired setting {key}. Use its original checkout.")
    if "arm" not in recorded:
        return recorded
    old = dict(recorded)
    for key, value in dict(arm="G2", hybrid_flow="shared", flow_penalty=0.,
                           policy_penalty=0., curriculum=0, wandb=False).items():
        if old.pop(key, None) != value:
            raise ValueError(f"Unsupported legacy checkpoint setting {key}")
    return {**TRAINING_DEFAULTS, **old}


def wide_shape(settings):
    """Use the same expanded graph for training, replay and checkpoint evaluation."""
    return tuple(settings.get(k, TRACE_DEFAULTS[k]) for k in ("wide_lineages", "wide_intervals"))


def training_identity(settings):
    """Logging frequency can change without invalidating a fit."""
    return {k: v for k, v in normalize_checkpoint(settings).items() if k not in LOG_SETTINGS}


# Earlier launchers and the original fixed-settings engine are compatible
# after comparing the effective settings and validating the remaining sources.
COMPATIBLE_SOURCES = {
    "fit.py": {
        "f207f145d927392af751a3e6d8ba0f807c2bd55c5079733ccdfcea39909aa9a4",
        "7d8905a56c871e3cf946de3a465db16c03408a737d3a3b9db9c92908b0d502a2",
        "0dfdc36185ef676d6aa50471cd2ba30c6e697fa940338e53761253a95e2d2b8b",
        "269b0705056ae2f16b9b4cc6b9a9d873df19b90ca630596fa51794033d4c79e1",
        "ed8377a471ea114d7b7945fb588ebf0c62a16ceb958c6a90c818d4da1e93566f",
        "20ef21cdad20141c1957ac5d245be284061f72521234d43062ad778c0be73112",
        "106f40940fed52deef4fe6f02e9f6e94615f0d07bf86934b79b12b528fec6c22",
        "4f40642c2d3ee7e7b876f91dfc100db102cc42221e4728562c1de2a4b7689c17",
        "35a0348572b11936e1dbe24bfc5a3086a27d442113f75930a91806a8a0c60389",
        "bf72ed539f66ae4c5317e285f7b187be8e3e1bed4e88d1f65322b004659de487",
        "6080fa8647200faa7252799f1bd617ea5675cf9b0933910fca903aaf5a9ce8f7",
        "45f4e1bc149536bc19cbe1949662b335ece035935b706fc90c086d435dd27234",
        "977f887c6cd314ce6783c967e7c8cb2afd9eaef8fdee943c003b2cdb9bc00e81",
    },
    "configuration.py": {
        "0f4f8861ce804d90df5d6964f43da5637b64e01b6944daa0704a9d2154a60196",
        "d30e86576719dfc503f6d37cfd4804a99c11c5e1eff38ed0a3e8c1702199a6d4",
        "431b1b29ae8ed5b5da7e65aba29f98bd04fed534cf7f8defbe42375f51779624",
        "5c1075833188667cf24c880389d24d058080e03615fb1506e49babbcfd5c2845",
        "e1a61af4ff700260c61c95729119969082c276bacf65c108da4df1b1ec580f56",
        "7eb2bc1742954b3e0ae63847c27851002dd906d0791aeaa3ec7f955b48b7ba93",
        "358bb23bd8f8b7a7ce5d8f4f01fc32bd322d60a1ea000c517d5e63ea04898eb4",
        "a0c3fbdba5de47d8cc7888ce55a58b32d86bf69f25f7145933745df0fb5a1bb7",
        "c91421a585932c6e2174f3fd2b956f8364984e5b14f4ccc38ae9868a3cd907fc",
        "cab277a6d4d86bbec678af419b93e731d0e0d17185bd663d90c66bf12e07dbd1",
        "e01d7170fedf382d304f17de204611f174210c4ebd61c632e57cf50521a49c54",
        "b0c0367d040455c18a73ba145f01aa27b85b56543f82412c8701b3ada3cc36fe",
        "5f28b458f7e620ba0c363b46e8aa25634f31e3abf650a949ed23a387a9ab39f5",
        "e09b4ff2fe8c10234bf7204820092ff508b54a0aa95c15c265006be790716b9a",
        "26274140461a0b28500138a17ee9a1a455fe57df7915d88e74cca51f6782f158",
        "014b2266553f8afa09aec5b1afa9060aa9af9e307dcf98faf2e88cea4fe3f661",
    },
    # Trace collection is optional. Existing SubTB runs use the same scorer,
    # and changed auxiliary losses still have independent source checks.
    "training/tensor_rollout.py": {
        "05d6306f237500eb2a4d9ad3e63468bc316495375c2c3466e181ebda8a9367fc",
        "c71bef607d7c56f302f08827e467579d630f1d420dece4fe39a0713e6b8fae61",
    },
    # The conditional KL and sampling of pair positions are unchanged.
    "gfn/conditional.py": {
        "6311a20a49d77b57afa8abd733c777ea165c03464068363371762024f03e1cbf",
    },
    "gfn/tempering.py": {
        "cc56f62b88c445b8c4a2c3d95a3ceb23908b283e41c870b73ff5e114de3d60f2",
    },
    "training/replay.py": {
        "dbd01156028c710dad71246630533fc4aea48b2f78beedd921b9e6c0bf68e0bb",
    },
    "training/engine.py": {
        "1594350976946aad295fc442e65f2f711740aac9fa03bd0ffc95a117be5e970a",
        "5db7666c2b29b88baaa3ac3f9034790f6c79849e300690923ff9bc876ffb8216",
        "2265c2a337d75429813a1930148c40b53f16f2c51b2dc3baa7704408dc5af8f9",
        "c1c0bf2c6d9ab2075ea89c9eee5b79566de08f006eb8dbb748616d102a6176b8",
        "e49894db6568a8d5d17437fb0835af702b084e8af800374911fbcf0f4b6476c2",
        "d6a894f74c902908a130c38e0a47abb29ca9498a9a10bfb94e97fbc0d673a4d8",
        "182b5fe79d9f0b600090b7c09eea7772f5ed4cb1413fd6de5cdf63703b1a6545",
        "a8c3f13a302fac2750469506cbae3c9643db07e7420cc817082f098eb3ebec30",
        "667ac80ba8a2bdcf914a4f3d7e6097c8d9d3321819b0f8168ed4dd20734aac95",
        "9322d6ceb39fed172dc9a611da32df9b5a772bbe9870a62d03b28f98bab3ff7b",
        "b4148ab4f4be7be1f7608d2871e4ce40bae830e33725acd4a5c6333d9e507d88",
        "528f4cee19e55bf80a4986280f606a4037ad119fc783a14f4b79c36522e9fca7",
        "820a8d0e627bd1f5a7c820cbffa25220d31b8099f6296f54b647e721ee6567ee",
    },
}


def check_training_sources(stamp):
    """Check code and observations. Resolved settings are checked separately."""
    if not stamp or "config.yaml" not in stamp:
        raise ValueError("Missing training source hashes")
    for name, digest in stamp.items():
        if name == "config.yaml" or digest in COMPATIBLE_SOURCES.get(name, ()):
            continue
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training source changed at {name}")
