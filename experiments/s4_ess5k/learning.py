"""Learning curves on a single fixed subset. Final metrics use the larger reference."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from environment import read_data
from experiments.s4_conditional import reference_eval as ref
from experiments.s4_ess5k.evaluate import RUN

HERE = Path(__file__).resolve().parent
ARMS = ('subtb','conditional','ess','prefix','rolling')
STEPS = (0, 1000, 2000, 3000, 4000, 5000)
DRAWS = 512


def learning_curve(wait=False, arms=ARMS):
    reference = json.loads((ref.OUT/'reference.json').read_text())
    obs, = read_data(ref.ROOT/ref.PANEL)
    mass = np.sum(reference['first'], axis=0)
    target = mass / mass.sum()
    histories, weights, _ = ref.reference_paths(obs)
    u = (np.arange(DRAWS) + np.random.default_rng(370163).random(DRAWS)) / DRAWS
    fixed = [histories[i] for i in np.searchsorted(weights.cumsum(), u)]
    logp = np.array([p.log_reward for p in fixed]) - reference['log_z']
    rows = []
    for arm in arms:
        for step in STEPS:
            for seed in ref.SEEDS:
                path = RUN/'train'/str(seed)/arm/f'step{step:06d}.pt'
                if wait:
                    deadline = time.monotonic() + 900
                    while not path.is_file() and time.monotonic() < deadline:
                        time.sleep(5)
                if not path.is_file():
                    raise FileNotFoundError(path)
                # All heads begin with zero logits. Still check each actual fit.
                info, first, q = ref.score(path, obs, reference['labels'], fixed)
                assert (seed, arm, step) == (info['seed'], info['variant'], info['step'])
                rows.append(dict(**info, draws=DRAWS, forward_kl_nats=np.mean(logp-q),
                                 first_action_tv=np.abs(first-target).sum()/2))
            segment = rows[-len(ref.SEEDS):]
            print(arm, step, {m: round(float(np.mean([r[m] for r in segment])), 5)
                              for m in ('forward_kl_nats','first_action_tv')}, flush=True)
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="wait up to 15 minutes per snapshot")
    ref.write(HERE/'learning.csv', learning_curve(parser.parse_args().wait))
