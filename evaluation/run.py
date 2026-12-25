"""Resolve one evaluation panel from the training records of the selected run."""
import hashlib
import json
from pathlib import Path

from configuration import (ROOT, evaluation_plan as configured_plan, fit_directory,
                           normalize_checkpoint, training_identity)


def evaluation_plan():
    """Use YAML for fit selection and inference, and completed fits for model settings."""
    out, plan = configured_plan()
    paths = plan["paths"]
    arm, = plan["arms"]
    saved = None
    for seed in plan["seeds"]:
        fit = fit_directory(out / paths["train"], paths, seed, arm)
        if not (fit / "sources.json").is_file():
            continue  # A fit may still be pending when --wait or --ready is used.
        model = normalize_checkpoint(json.loads((fit / "config.json").read_text()))
        if model["seed"] != seed or model["variant"] != arm:
            raise ValueError(f"Training seed or variant differs from the selected fit in {fit}")
        training = {k: model[k] for k in plan["arms"][arm]}
        identity = (model["data"], training_identity(training))
        if saved is not None and identity != saved:
            raise ValueError(f"Inconsistent observations or training settings across fits in {out}")
        saved = identity
        plan["observation"] = model["data"]
        plan["arms"][arm] = training
        plan["updates"] = training["steps"]

    obs = Path(plan["observation"])
    plan["truth"] = str(obs.parent / "truth" / obs.name)
    return out, plan


def validate_inputs(obs, truth):
    """Require a single paired genealogy and retain the frozen benchmark checks."""
    for path in (obs, truth):
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation input {path}")
    try:
        panel, actual = (json.loads(p.read_bytes()) for p in (obs, truth))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Expected one observation in {obs} and one genealogy in {truth}") from exc
    if not panel.get("name") or actual.get("name") != panel["name"]:
        raise ValueError(f"Observation and truth names differ in {obs} and {truth}")
    references = {ROOT / "data/S4/test.jsonl": "e51.json", ROOT / "data/S5/test.jsonl": "s5.json"}
    reference = references.get(obs.resolve())
    if reference:
        expected = json.loads((ROOT / "reference" / reference).read_text())
        for key, path in (("observation", obs), ("truth", truth)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[key]:
                raise ValueError(f"Input mismatch for {path} against {reference}")
    return panel, actual
