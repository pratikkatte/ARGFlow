"""Draw timed ARGs with a frozen policy on one GPU or CPU workers."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import heapq
import json
import math
import multiprocessing
import time

from configuration import (ROOT, fit_directory, training_settings as configured_training_settings,
                           check_training_sources, prefer_conda_packages, training_identity, wide_shape)
from evaluation.run import evaluation_plan, validate_inputs

if __name__ == '__main__':
    prefer_conda_packages()

import numpy as np
import torch

from checks import path_check
from environment import read_data
from training import load_policy, read_checkpoint, network
from training.engine import configure
from training.paths import rollout, rescore, CapExceeded
from training.tensor_rollout import make_runner

OUT, PLAN = evaluation_plan()
PATHS = PLAN['paths']
TRAIN = OUT/PATHS['train']
EVAL = OUT/PATHS['eval']
OBS = ROOT/PLAN['observation']
TRUTH = ROOT/PLAN['truth']
SEEDS, ARMS = PLAN['seeds'], list(PLAN['arms'])
STEP = PLAN['updates']
EVAL_SPEC = PLAN['evaluation']
DRAWS, COUNT = EVAL_SPEC['draws'], EVAL_SPEC['banks']
MASTER, BATCH, CAP = EVAL_SPEC['master'], EVAL_SPEC['batch'], EVAL_SPEC['cap']
STRIDE = 16
DEVICE = EVAL_SPEC['device']


def key(seed, rep):
    # Keep the stream identifier independent of the training schedule.
    return [MASTER, seed, EVAL_SPEC['key_step'], rep]


def cuda_seed(seed, rep):
    """Third child of the bank stream, independent of NumPy paths and times."""
    stream = np.random.SeedSequence(key(seed, rep), spawn_key=(2,))
    return int(stream.generate_state(1, dtype=np.uint64)[0])


def checkpoint(seed, arm):
    return fit_directory(TRAIN, PATHS, seed, arm) / PATHS['snapshot'].format(step=STEP)


def eval_dir(seed, arm):
    return fit_directory(EVAL, PATHS, seed, arm)


def training_settings(seed, device=None):
    settings = configured_training_settings(seed)
    settings.update(PLAN['arms'][settings['variant']], data=PLAN['observation'])
    if device is not None:
        settings['device'] = device
    return settings


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def protocol(seed, arm, device=DEVICE):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError('Unregistered training run')
    old = json.loads((ROOT/'reference/e51.json').read_text())
    validate_inputs(OBS, TRUTH)
    ck = checkpoint(seed, arm)
    launch = ck.parent.with_name(ck.parent.name + '.inputs.json')
    stamp = json.loads(launch.read_text())
    if json.loads((ck.parent/'sources.json').read_text())!=stamp:
        raise ValueError('Training provenance mismatch')
    check_training_sources(stamp)
    if stamp.get(PLAN['observation']) != sha(OBS):
        raise ValueError(f'Observation differs from the training manifest for {ck}')
    # Tuned policies must match their own training code. Independent
    # scoring code is checked against the frozen benchmark implementation.
    sources = {k: sha(ROOT/k) for k in old['engines']}
    for path, digest in sources.items():
        if path != 'sample.py' and digest != stamp.get(path, old['engines'][path]):
            raise ValueError(f'Inference code mismatch at {path}')
    sources.update({name: sha(ROOT/name) for name in ('config.yaml', 'configuration.py', 'evaluation/run.py')})
    # Validate the training device separately from the inference device.
    recorded = json.loads((ck.parent/'config.json').read_text())
    if recorded['device'] not in ('cpu','cuda'):
        raise ValueError('Unexpected training device')
    expected = configure(training_settings(seed, device=recorded['device']))
    model = network(expected)
    expected.update(initialized_from=None, parameters=sum(p.numel() for p in model.parameters()))
    d = read_checkpoint(ck)
    if (d['step'] != STEP or expected['steps'] != STEP or d['config'] != recorded
            or training_identity(recorded) != training_identity(expected)):
        raise ValueError(f'Checkpoint and registered configuration differ for {seed}/{arm}')
    model.load_state_dict(d['model'])
    if not EVAL_SPEC['paired_keys'] or DRAWS % BATCH:
        raise ValueError('Expected paired full batches')
    return dict(stage='final', step=STEP, seed=seed, arm=arm, checkpoint=sha(ck), observation=sha(OBS), truth=sha(TRUTH),
                device=device, cuda_version=torch.version.cuda if device=='cuda' else None,
                model=d['config'], torch=str(torch.__version__), numpy=np.__version__,
                engines=sources, training_sources=stamp, keys=[key(seed,i) for i in range(COUNT)],
                prefixes=[DRAWS], batch=BATCH, cap=CAP, rescore_batch_stride=STRIDE,
                rollout_backend=EVAL_SPEC['rollout_backend'],
                top_count=math.ceil(DRAWS/100))


def setup(device):
    global obs, models
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=device=='cuda')
    torch.manual_seed(MASTER)
    obs, = read_data(OBS)
    models = {}


def menu_valid(inputs, output):
    """Keep the support check on the policy device until the rollout ends."""
    rows = output[0].detach()
    sizes = [s.menu_size for s in inputs[0]]
    if rows.shape != (len(sizes), max(sizes)) or min(sizes) == 0:
        raise ArithmeticError('Invalid menu dimensions')
    lengths = torch.tensor(sizes, dtype=torch.long).to(rows.device, non_blocking=True)
    valid = torch.arange(rows.shape[1], device=rows.device) < lengths[:, None]
    return ((torch.isfinite(rows) == valid).all()
            & ((rows.exp().sum(1) - 1.).abs() <= 1.e-10).all())


@torch.no_grad()
def audit_q(model, paths, info):
    """Independently rebuild states, selected actions and breakpoint bin widths."""
    chunk = 512 if next(model.parameters()).is_cuda else 64
    q, _, _, mask, _, _ = rescore(model, paths, chunk=chunk)
    rebuilt = (q*mask).sum(1).cpu().numpy()
    sampled = np.array([p.log_behavior for p in paths])
    np.testing.assert_allclose(rebuilt, sampled, atol=1e-5, rtol=2e-6, equal_nan=False)
    info['max_logq_error'] = max(info['max_logq_error'], float(abs(rebuilt-sampled).max()))
    info['rescored'] += len(paths)


def regular(draw):
    return (draw // BATCH) % STRIDE == 0


def validate_marker(record, seed, arm, rep, digest, dst, device):
    """Only reuse completed banks with matching streams, audits and content."""
    top = record['top_draws']
    expected = sum(BATCH for i in range(0, DRAWS, BATCH) if regular(i))
    if (record['seed'] != seed or record['arm'] != arm or record['rep'] != rep
            or record['checkpoint'] != digest or record['key'] != key(seed, rep)
            or record.get('device') != device or record.get('batch') != BATCH
            or record.get('cuda_seed') != (cuda_seed(seed, rep) if device=='cuda' else None)
            or record['checked'] != DRAWS or record['menu_rows'] <= 0
            or len(top) != record['top_checked'] or len(set(top)) != math.ceil(DRAWS/100)
            or any(i < 0 or i >= DRAWS for i in top)
            or record['regular_checked'] != expected
            or record['rescored'] != expected + sum(not regular(i) for i in top)
            or record['sha256'] != sha(dst)):
        raise ValueError(f'Invalid bank {dst}')


def run_bank(seed, arm, rep, digest, device=DEVICE):
    out = eval_dir(seed, arm)
    marker = out/'banks'/f'bank_{rep:02d}.json'
    dst = marker.with_suffix('.jsonl.gz')
    if marker.exists():
        record = json.loads(marker.read_text())
        validate_marker(record, seed, arm, rep, digest, dst, device)
        return record
    backend = EVAL_SPEC['rollout_backend']
    model_key = (seed, arm, digest, device, obs, BATCH, backend)
    if model_key not in models:
        ck = checkpoint(seed, arm)
        if sha(ck) != digest:
            raise ValueError('Checkpoint changed')
        # Interleaved seeds can retain many private graph pools. Reclaim
        # older models if the worker already holds a quarter of device memory.
        if device == 'cuda':
            limit = torch.cuda.get_device_properties(device).total_memory // 4
            while models and torch.cuda.memory_allocated(device) >= limit:
                del models[next(iter(models))]
        model, settings = load_policy(ck, device=device)
        model.requires_grad_(False)
        # Keep the captured rollout across banks. Each draw restores the
        # initial state, and each bank seeds its own random streams below.
        models[model_key] = model, make_runner(model, [obs], BATCH, backend, wide_shape=wide_shape(settings))
    model, runner = models[model_key]
    # Preserve the two NumPy streams for breakpoint links and times. CUDA
    # rollout uses Torch for actions, so reseed it per bank after model load.
    links, times = np.random.SeedSequence(key(seed, rep)).spawn(2)
    path_rng, time_rng = np.random.default_rng(links), np.random.default_rng(times)
    action_seed = None
    if device == 'cuda':
        action_seed = cuda_seed(seed, rep)
        torch.cuda.manual_seed(action_seed)
    tmp = dst.with_suffix('.gz.partial')
    start = time.time()
    sampled = 0.
    info = dict(seed=seed, arm=arm, checkpoint=digest, rep=rep, key=key(seed, rep), checked=0,
                device=device, batch=BATCH, cuda_seed=action_seed,
                menu_rows=0, menu_check_seconds=0., masked_intervals=0, max_logq_error=0.,
                max_target_error=0., rescored=0, regular_checked=0, top_checked=0, start=start)
    top = []
    n_top = math.ceil(DRAWS/100)

    def menu_hook(module, inputs, output):
        t = time.perf_counter()
        menu_checks.append(menu_valid(inputs, output))
        info['menu_rows'] += len(inputs[0])
        info['menu_check_seconds'] += time.perf_counter()-t

    try:
        with gzip.open(tmp, 'wt', compresslevel=2) as stream:
            for off in range(0, DRAWS, BATCH):
                menu_checks = []
                previous_audit = info['menu_check_seconds']
                hook = model.register_forward_hook(menu_hook)
                t = time.perf_counter()
                try:
                    clocks = []
                    paths = rollout(model, [obs]*BATCH, path_rng, CAP, 'unit', runner=runner,
                                    clock_rates=clocks)
                    if runner is not None:
                        # The CUDA graph validates every legal slot before sampling.
                        info['menu_rows'] += runner.menu_rows
                    if (runner is None and not menu_checks) or (menu_checks and not torch.stack(menu_checks).all().item()):
                        raise ArithmeticError('Invalid neural support')
                    if clocks:
                        events = [p.timed_from_rates(time_rng, rates)
                                  for p, rates in zip(paths, clocks, strict=True)]
                    else:
                        events = [p.timed(time_rng) for p in paths]
                finally:
                    hook.remove()
                sampled += time.perf_counter()-t - (info['menu_check_seconds']-previous_audit)
                if len(paths) != BATCH:
                    raise ValueError('Incomplete batch')
                if regular(off):
                    audit_q(model, paths, info)
                    info['regular_checked'] += len(paths)
                for j, (p,e) in enumerate(zip(paths,events)):
                    _, masked, error = path_check(p,e)
                    info['checked'] += 1
                    info['masked_intervals'] += masked
                    info['max_target_error'] = max(info['max_target_error'], error)
                    draw = off+j
                    logw = p.log_reward-p.log_behavior
                    # Keep the earliest draw in a tie. Store only the upper 1% in memory.
                    item = (logw, -draw, p)
                    if len(top) < n_top:
                        heapq.heappush(top, item)
                    elif item > top[0]:
                        heapq.heapreplace(top, item)
                    row = dict(draw=draw, logw=logw, log_reward=p.log_reward, log_q=p.log_behavior,
                               jumps=p.size, events=e, batch_end_seconds=sampled)
                    print(json.dumps(row, separators=(',',':'), allow_nan=False), file=stream)

        top.sort(reverse=True)
        extra = [p for _,neg_i,p in top if not regular(-neg_i)]
        for off in range(0, len(extra), BATCH):
            audit_q(model, extra[off:off+BATCH], info)
        info.update(top_checked=len(top), top_draws=[-neg_i for _,neg_i,_ in top], sample_seconds=sampled,
                    sha256=sha(tmp), seconds=time.time()-start, finished=time.time())
        validate_marker(info, seed, arm, rep, digest, tmp, device)
        tmp.replace(dst)
        write(marker, info)
        return info
    except BaseException as exc:
        info.update(sample_seconds=sampled, seconds=time.time()-start)
        error = dict(error=repr(exc), info=info)
        if isinstance(exc, CapExceeded):
            error['details'] = exc.details
        write(out/'failures'/f'{rep}_{time.time_ns()}.json', error)
        raise


def ready_checkpoints(seeds=SEEDS, arms=ARMS):
    return [(s,a) for s in seeds for a in arms if checkpoint(s,a).is_file()
            and (checkpoint(s,a).parent/'sources.json').is_file()]


def evaluate(workers, pairs, limit=COUNT, device=DEVICE):
    """Evaluate registered (seed, arm) pairs, interleaved at each bank index."""
    if device not in ('cpu', 'cuda') or workers < 1:
        raise ValueError('Expected a valid device and a positive worker count')
    if device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable. Check your allocation or use --device cpu.')
        # A single process owns this GPU. The rollout batch supplies parallelism.
        workers = 1
        print('GPU inference on', torch.cuda.get_device_name(0), flush=True)
    else:
        print('CPU inference with', workers, 'workers', flush=True)
    with ExitStack() as stack:
        specs = {}
        for seed,arm in dict.fromkeys(pairs):
            spec = protocol(seed, arm, device)
            out = eval_dir(seed, arm)
            for name in ('banks','failures'):
                (out/name).mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(open(out/'sampler.lock','a'))
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            path = out/'protocol.json'
            if path.exists():
                if json.loads(path.read_text()) != spec:
                    raise ValueError(f'Protocol drift at {path}. Move previous evaluation outputs aside before changing settings.')
            else:
                write(path, spec)
            specs[seed,arm] = spec
        if not specs:
            print('No complete checkpoints available', flush=True)
            return
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=setup, initargs=(device,)) as pool:
            jobs = [pool.submit(run_bank,s,a,i,spec['checkpoint'],device)
                    for i in range(limit) for (s,a),spec in specs.items()]
            for job in as_completed(jobs):
                job.result()
        print(f'Verified {len(jobs)} banks', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--device', choices=('cpu','cuda'), default=DEVICE)
    parser.add_argument('--workers', type=int, default=2, help='CPU sampling workers. CUDA uses one process.')
    parser.add_argument('--ready', action='store_true', help='Limit run to completed fits available at startup')
    parser.add_argument('--limit',type=int,choices=range(1,COUNT+1),default=COUNT)
    args = parser.parse_args()
    pairs = (ready_checkpoints(args.seeds, args.arms) if args.ready
             else [(s,a) for s in args.seeds for a in args.arms])
    evaluate(args.workers, pairs, args.limit, device=args.device)
