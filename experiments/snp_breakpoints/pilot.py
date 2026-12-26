"""Recreate a CPU comparison from the repository root, one arm and seed per call."""
import argparse
from pathlib import Path
import subprocess
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = {'S6': 'data/S6/test.jsonl', 'two_links': 'experiments/snp_breakpoints/two_links.jsonl',
        'blocks': 'experiments/short_panels/blocks.jsonl'}
ARMS = {'base': (False, 1.), 'base25': (False, .25),
        'snp': (True, 1.), 'snp25': (True, .25)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel', choices=DATA)
    p.add_argument('arm', choices=ARMS)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--out', type=Path, default=ROOT/'results'/'snp-pilot')
    args = p.parse_args()
    enabled, scale = ARMS[args.arm]
    small = args.panel != 'S6'
    root = args.out.resolve()/args.panel/args.arm/str(args.seed)
    root.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((HERE/'cpu.yaml').read_text())
    cfg.update(observation=DATA[args.panel], seeds=[args.seed])
    cfg['training'].update(snp_bins=enabled, split_scale=scale)
    if small:
        cfg['training'].update(steps=500,decay_steps=500,batch=16,replay=4,capacity=256,
                               save_every=250,snapshot_every=250,log_every=50)
    config = root/'fit.yaml'
    content = yaml.safe_dump(cfg,sort_keys=False)
    if config.exists() and config.read_text() != content:
        raise RuntimeError('Use a fresh --out for a different configuration')
    config.write_text(content)
    result = subprocess.run([sys.executable, '-B', 'fit.py', '--config', str(config),
                             '--test-dir', str(root/'train')], cwd=ROOT)
    # If a run hits the cap, score completed snapshots only and preserve the exit code.
    checkpoints = root/'train'/str(args.seed)/cfg['variant']
    for step in ([0,500] if small else [0,20,40]):
        snapshot = checkpoints/f'step{step:06d}.pt'
        if not snapshot.is_file():
            continue
        replicated = not small and (step == 20 or args.arm == 'snp25')
        for master in ([63021, 984216] if replicated else [63021]):
            command = [sys.executable, '-B', '-m', 'experiments.snp_breakpoints.benchmark',
                       str(snapshot), '--draws', '2048' if small else '32',
                       '--batch', '64' if small else '16', '--master', str(master)]
            value = subprocess.check_output(command, cwd=ROOT, text=True)
            suffix = '' if master == 63021 else '-replication'
            (root/f'scores-{step}{suffix}.jsonl').write_text(value)
            print(value, end='')
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
