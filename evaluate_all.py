"""Sample each final policy on the requested device and score trees on CPU."""
import argparse
import fcntl
import subprocess
import sys
import time

from configuration import ROOT, fit_directory
from evaluation.run import evaluation_plan, validate_inputs

OUT, PLAN = evaluation_plan()


def ready(wait):
    paths = PLAN['paths']
    fits = [fit_directory(OUT / paths['train'], paths, seed, arm)
            for seed in PLAN['seeds'] for arm in PLAN['arms']]
    checkpoint = paths['snapshot'].format(step=PLAN['updates'])
    while True:
        for path in fits:
            if (path / 'failure.json').exists():
                raise RuntimeError(f"Training failed in {path}")
        missing = [path for path in fits
                   if not (path / checkpoint).is_file() or not (path / 'sources.json').is_file()]
        if not missing:
            return
        if not wait:
            raise FileNotFoundError(f"Missing {checkpoint} or sources.json in {missing[0]}")
        time.sleep(5)


def launch(script, *args):
    # This parent reports job progress. Keep child tracebacks and warnings on stderr.
    return subprocess.Popen([sys.executable, '-B', '-u', script + '.py', *args],
                            stdout=subprocess.DEVNULL, cwd=ROOT)


def run(workers, wait, device):
    ready(wait)
    panel, _ = validate_inputs(ROOT / PLAN['observation'], ROOT / PLAN['truth'])
    spec = PLAN['evaluation']
    print(time.ctime(), 'Inference for', panel['name'], 'on', device, 'with', spec['banks'] * spec['draws'],
          'histories per model', flush=True)
    scorer = launch('bio_scale', '--workers', '2', '--wait')
    try:
        with launch('sample', '--workers', str(workers), '--device', device) as sampler:
            if sampler.wait():
                raise RuntimeError(f"Sampling failed with exit code {sampler.returncode}")
        if scorer.wait():
            raise RuntimeError(f"Scoring failed with exit code {scorer.returncode}")
    finally:
        if scorer.poll() is None:
            scorer.terminate()
            scorer.wait()
    print(time.ctime(), 'All evaluations complete', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda','cpu'), default=PLAN['evaluation']['device'])
    parser.add_argument('--workers', type=int, default=2, help='CPU sampling workers. CUDA uses one process.')
    parser.add_argument('--wait', action='store_true', help='Wait for all final checkpoints')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'evaluate.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.workers, args.wait, args.device)
