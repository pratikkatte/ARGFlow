"""File locations and checked table output for the ICML experiment."""
import hashlib
import json
import numpy as np
import pandas as pd

from configuration import ROOT, evaluation_plan, fit_directory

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
