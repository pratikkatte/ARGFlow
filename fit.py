"""Isolated training process. Never load simulated ancestry or reference labels."""
import os
import sys
import fcntl
import hashlib
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path


def restrict_data(root):
    data = Path('data').resolve()
    allowed = (data/'S4/test.jsonl').resolve()
    def guard(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        p = Path(os.fsdecode(args[0])).resolve()
        if p == (root.parent / (root.name + ".inputs.json")).resolve(): return
        if ('truth' in p.parts or 'diagnostics' in p.parts or 'argflow_e5_1' in p.parts
            or 'argflow_e5_4' in p.parts or 'argflow_e5_3' in p.parts or 'argflow_e5_2' in p.parts or 'argflow_e5_5000' in p.parts or (Path('results').absolute() in p.parents and root.absolute() not in p.parents)
            or (data in p.parents and p != allowed)):
            raise PermissionError(f'Forbidden training input {p}')
    sys.addaudithook(guard)


def fit(root,arm,seed,stop,device):
    import json
    import torch
    import time
    from training import read_checkpoint
    from training.engine import train,configure
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    settings=json.loads(Path('e5_config.json').read_text())['training']
    if device is not None:
        settings['device']=device
    cuda = settings['device']=='cuda'
    if cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable. Check the GPU allocation and PyTorch build.')
    # Some CUDA builds have no deterministic floating-point cumsum for SubTB.
    # Prefer deterministic kernels and surface any CUDA exceptions as warnings.
    torch.use_deterministic_algorithms(True, warn_only=cuda)
    print('Training on',torch.cuda.get_device_name(0) if cuda else 'CPU', 'with PyTorch', torch.__version__, flush=True)
    settings.update(out=str(root),seed=seed,variant=arm,**json.loads(Path('protocol.json').read_text())['arms'][arm])
    sources={name:hashlib.sha256(Path(name).read_bytes()).hexdigest()
             for name in ['fit.py','training/engine.py','training/paths.py','training/replay.py',
                          'training/__init__.py','policy/__init__.py','policy/features.py','environment/__init__.py',
                          'likelihood/history.py','gfn/interventions.py','gfn/objectives.py','e5_config.json',
                          'protocol.json',settings['data']]}
    stamp=root/'sources.json'
    launch=root.parent/(arm+'.inputs.json')
    if launch.exists() and json.loads(launch.read_text())!=sources:
        raise ValueError('Inputs changed since launch')
    if not launch.exists():
        launch.write_text(json.dumps(sources,indent=2))
    if settings['data']!='data/S4/test.jsonl': raise ValueError('Observation file changed')
    path=root/'latest.pt'
    if not 0<stop<=settings['steps']: raise ValueError('Bad stopping update')
    resume=path.exists()
    if resume:
        if stamp.exists() and json.loads(stamp.read_text())!=sources:
            raise ValueError('Changed sources since checkpoint')
        old=read_checkpoint(path)
        if any(old['config'][k]!=v for k,v in configure(settings).items()):
            raise ValueError('Checkpoint and requested experiment settings differ')
    if not resume and root.exists():
        raise RuntimeError('Incomplete existing output without checkpoint')
    if (root/'failure.json').exists():
        (root/'failure.json').rename(root/f'failure_{time.time_ns()}.json')
    try:
        _,history=train({} if resume else settings,resume=path if resume else None,stop=stop)
    except BaseException as exc:
        if root.is_dir() and not (root/'failure.json').exists():
            (root/'failure.json').write_text(json.dumps(dict(reason=repr(exc))))
        raise
    stamp.write_text(json.dumps(sources,indent=2))
    print(f"{len(history)} updates, {history[-1]['seconds']:.2f}s training, "
          f"{history[-1]['updates_per_s']:.3f} updates/s, peak RSS {history[-1]['peak_mib']:.1f} MiB")


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('arm',choices=list('AB'))
    parser.add_argument('seed',type=int)
    parser.add_argument('--device',choices=('cpu','cuda'),help='Override the training device in e5_config.json')
    parser.add_argument('--stop',type=int,default=10000)
    parser.add_argument('--test-dir',type=Path)
    args=parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    import json
    if args.seed not in json.loads(Path('protocol.json').read_text())['seeds']:
        raise ValueError('Unregistered seed')
    root=(args.test_dir or Path('results/train'))/str(args.seed)/args.arm
    root.parent.mkdir(parents=True,exist_ok=True)
    with (root.parent/(args.arm+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        restrict_data(root)
        fit(root,args.arm,args.seed,args.stop,args.device)
