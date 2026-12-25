"""Cluster launcher and input checks independent of earlier experiment archives."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

import sample


def test_slurm_array(tmp_path):
    # Capture the actual argv for every task without submitting jobs.
    stub = tmp_path / "python3"
    stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    stub.chmod(0o755)
    env = dict(os.environ, PATH=str(tmp_path) + os.pathsep + os.environ['PATH'],
               SLURM_SUBMIT_DIR=str(sample.ROOT))
    for task, (seed, arm) in enumerate((s, a) for s in sample.SEEDS for a in sample.ARMS):
        env['SLURM_ARRAY_TASK_ID'] = str(task)
        args = subprocess.check_output(
            ['bash', 'train.sbatch', '--stop', '50'], env=env, cwd=sample.ROOT, text=True)
        assert args.splitlines() == ['-B', '-u', 'fit.py', arm, str(seed),
                                    '--stop', '50', '--device', 'cuda']
    env['SLURM_ARRAY_TASK_ID'] = '10'
    assert subprocess.run(['bash', 'train.sbatch'], env=env, cwd=sample.ROOT).returncode != 0


def test_frozen_inputs():
    ref = json.loads((sample.ROOT / 'reference/e51.json').read_text())
    assert sample.sha(sample.OBS) == ref['observation']
    assert sample.sha(sample.TRUTH) == ref['truth']
    for name, digest in ref['engines'].items():
        if name != 'sample.py':
            assert sample.sha(sample.ROOT / name) == digest


def test_cuda_launch(tmp_path):
    cmd = [sys.executable, '-B', 'fit.py', 'A', '17', '--device', 'cuda',
           '--test-dir', str(tmp_path), '--stop']
    run = subprocess.run(cmd + ['1'], cwd=sample.ROOT, capture_output=True, text=True)
    ck = tmp_path / '17/A/latest.pt'
    if not torch.cuda.is_available():
        assert run.returncode and 'CUDA requested but unavailable' in run.stderr
        assert not ck.exists()
        return
    assert run.returncode == 0, run.stderr
    subprocess.run(cmd + ['2'], cwd=sample.ROOT, check=True)
    saved = sample.read_checkpoint(ck)
    assert saved['step'] == 2 and saved['config']['device'] == 'cuda'
    assert saved['history'][-1]['memory_mb'] > 0
    assert saved['cuda_rng'] is not None
