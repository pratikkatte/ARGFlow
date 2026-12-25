"""File locations and checked table output for the ICML experiment."""
import hashlib
import json
import numpy as np
import pandas as pd
import yaml

from configuration import CONFIG, ROOT, fit_directory
from evaluation.run import evaluation_plan

OUT, PLAN = evaluation_plan()
SEEDS, STAGES = PLAN["seeds"], list(PLAN["stages"])
ARMS = list(PLAN["arms"])
N = PLAN["evaluation"]["draws"]
REPS = PLAN["evaluation"]["banks"]
T = PLAN["updates"]


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analysis_sources(spec):
    """Accept a different active panel without relaxing checks on the rest of the YAML."""
    engines = spec["engines"]
    expected = {"config.yaml": sha(CONFIG)}
    if engines["config.yaml"] != expected["config.yaml"]:
        # Reconstruct only the observation scalar. Preserve all other settings and comments.
        raw = CONFIG.read_bytes().decode()
        node = next(v for k, v in yaml.compose(raw).value if k.value == "observation")
        start, end = node.start_mark.index, node.end_mark.index
        saved = raw[:start] + raw[start:end].replace(node.value, PLAN["observation"]) + raw[end:]
        expected["config.yaml"] = hashlib.sha256(saved.encode()).hexdigest()

    # Before run-specific panel selection, this sampler and scorer only used S4.
    # These hashes are for reading finished banks, never for resuming sampling.
    legacy = "1a405c26a849571a38a9c2a5781118e67a01b116485cf45a006e44f7bce6cd5b"
    if (engines.get("sample.py") == legacy and "evaluation/run.py" not in engines
            and PLAN["observation"] == "data/S4/test.jsonl"):
        expected["sample.py"] = legacy
        expected["bio_scale.py"] = "d5f37bf709252dfcc0b446d70a10b997cf029eaafa7c4c9fca855cc21e0aac7e"
    for name, digest in engines.items():
        if (expected.get(name) or sha(ROOT / name)) != digest:
            raise ValueError(f"Sampler source changed {name}")
    return expected


def folder(kind,seed,a,stage):
    if stage != "final":
        raise ValueError("Only the final checkpoint is evaluated")
    paths = PLAN["paths"]
    return fit_directory(OUT / paths[kind], paths, seed, a)


def save(name, rows, allow_na=False):
    df = pd.DataFrame(rows)
    if df.empty or (not allow_na and df.isna().any().any()) or np.isinf(df.select_dtypes("number")).any().any():
        raise ValueError("Invalid table "+name)
    tmp = OUT/(name+".tmp")
    df.to_csv(tmp,index=False)
    tmp.replace(OUT/(name+".csv"))
    return df
