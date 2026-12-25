"""E5.5 frozen-policy evaluation. Run with python3 -B sample.py --workers 12."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'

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
from pathlib import Path
import time

import numpy as np
import torch

from checks import path_check
from environment import read_data
from training import load_policy, read_checkpoint
from training.engine import configure
from training.paths import rollout, rescore, CapExceeded

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT/'results/train'
STAGE = os.environ.get('ARGFLOW_STAGE','final')
if STAGE not in ('mid','final'): raise ValueError('Bad evaluation stage')
EVAL = ROOT/'results'/('mid' if STAGE=='mid' else 'eval')
PLAN = json.loads((ROOT/'protocol.json').read_text())
OBS = ROOT/PLAN['observation']
TRUTH = ROOT/'data/S4/truth/test.jsonl'
SEEDS, ARMS = PLAN['seeds'], list(PLAN['arms'])
STEP = 5000 if STAGE=='mid' else PLAN['updates']
EVAL_SPEC = PLAN['evaluation']
DRAWS, COUNT = EVAL_SPEC['draws'], EVAL_SPEC['banks']
MASTER, BATCH, CAP = EVAL_SPEC['master'], EVAL_SPEC['batch'], EVAL_SPEC['cap']
STRIDE = 16


def key(seed, rep):
    # Common random numbers across arms, independent streams across banks and seeds.
    return [MASTER, seed, EVAL_SPEC['key_step'], rep]


def checkpoint(seed, arm):
    return TRAIN/str(seed)/arm/f'step{STEP:06d}.pt'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def protocol(seed, arm):
    if seed not in SEEDS or arm not in ARMS:
        raise ValueError('Unregistered training run')
    old = json.loads((ROOT/'reference/e51.json').read_text())
    sources = {k: sha(ROOT/k) for k in old['engines'] if k != 'sample.py'}
    if any(old['engines'][k] != v for k,v in sources.items()):
        raise ValueError('Inference code mismatch')
    if (sha(OBS),sha(TRUTH)) != (old['observation'],old['truth']):
        raise ValueError('Input mismatch')
    ck = checkpoint(seed, arm)
    launch = ck.parent.parent/(arm+'.inputs.json')
    stamp = json.loads(launch.read_text())
    if STAGE=='final' and json.loads((ck.parent/'sources.json').read_text())!=stamp:
        raise ValueError('Training provenance mismatch')
    if not stamp or any(sha(ROOT/k) != v for k,v in stamp.items()):
        raise ValueError('Training sources changed')
    cfg = json.loads((ROOT/'e5_config.json').read_text())['training']
    # Fits may have been launched with --device on an allocated GPU. Keep the
    # reference inference stream on CPU, including when loading a CUDA fit.
    recorded = json.loads((ck.parent/'config.json').read_text())
    if recorded['device'] not in ('cpu','cuda'):
        raise ValueError('Unexpected training device')
    cfg['device'] = recorded['device']
    cfg.update(seed=seed, variant=arm, out=str(ck.parent.relative_to(ROOT)), **PLAN['arms'][arm])
    expected = dict(configure(cfg), initialized_from=None, parameters=old['model']['parameters'])
    d = read_checkpoint(ck)
    if d['step'] != STEP or expected['steps'] != 10000 or d['config'] != expected or recorded != expected:
        raise ValueError(f'Checkpoint and registered configuration differ for {seed}/{arm}')
    if MASTER != 561210: raise ValueError('Must match E5.3 bank streams')
    if not EVAL_SPEC['paired_keys'] or DRAWS % BATCH:
        raise ValueError('Expected paired full batches')
    sources['sample.py'] = sha(ROOT/'sample.py')
    return dict(stage=STAGE, step=STEP, seed=seed, arm=arm, checkpoint=sha(ck), observation=sha(OBS), truth=sha(TRUTH),
                model=d['config'], torch=str(torch.__version__), numpy=np.__version__,
                engines=sources, training_sources=stamp, keys=[key(seed,i) for i in range(COUNT)],
                prefixes=[DRAWS], batch=BATCH, cap=CAP, rescore_batch_stride=STRIDE,
                top_count=math.ceil(DRAWS/100))


def setup():
    global obs, models
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(MASTER)
    obs, = read_data(OBS)
    models = {}


def verify_menu(module, inputs, output):
    """Audit every neural row at rollout time, including rows reused from cache."""
    rows = output[0].numpy()
    sizes = np.fromiter((len(s.menu) for s in inputs[0]), dtype=np.int64)
    if rows.shape != (len(sizes), sizes.max()) or sizes.min() == 0:
        raise ArithmeticError('Invalid menu dimensions')
    valid = np.arange(rows.shape[1]) < sizes[:,None]
    if (not np.array_equal(np.isfinite(rows), valid)
            or not np.all(np.abs(np.exp(rows).sum(axis=1)-1.) <= 1.e-10)):
        raise ArithmeticError('Invalid neural support')


@torch.no_grad()
def audit_q(model, paths, info):
    """Independently rebuild states, selected actions and breakpoint bin widths."""
    q, _, _, mask, _, _ = rescore(model, paths, chunk=64)
    rebuilt = (q*mask).sum(1).numpy()
    sampled = np.array([p.log_behavior for p in paths])
    np.testing.assert_allclose(rebuilt, sampled, atol=1e-5, rtol=2e-6, equal_nan=False)
    info['max_logq_error'] = max(info['max_logq_error'], float(abs(rebuilt-sampled).max()))
    info['rescored'] += len(paths)


def regular(draw):
    return (draw // BATCH) % STRIDE == 0


def validate_marker(record, seed, arm, rep, digest, dst):
    """Only reuse completed banks with matching streams, audits and content."""
    top = record['top_draws']
    expected = sum(BATCH for i in range(0, DRAWS, BATCH) if regular(i))
    if (record['seed'] != seed or record['arm'] != arm or record['rep'] != rep
            or record['checkpoint'] != digest or record['key'] != key(seed, rep)
            or record['checked'] != DRAWS or record['menu_rows'] <= 0
            or len(top) != record['top_checked'] or len(set(top)) != math.ceil(DRAWS/100)
            or any(i < 0 or i >= DRAWS for i in top)
            or record['regular_checked'] != expected
            or record['rescored'] != expected + sum(not regular(i) for i in top)
            or record['sha256'] != sha(dst)):
        raise ValueError(f'Invalid bank {dst}')


def run_bank(seed, arm, rep, digest):
    out = EVAL/str(seed)/arm
    marker = out/'banks'/f'bank_{rep:02d}.json'
    dst = marker.with_suffix('.jsonl.gz')
    if marker.exists():
        record = json.loads(marker.read_text())
        validate_marker(record, seed, arm, rep, digest, dst)
        return record
    if (seed, arm, digest) not in models:
        ck = checkpoint(seed, arm)
        if sha(ck) != digest:
            raise ValueError('Checkpoint changed')
        models[seed, arm, digest] = load_policy(ck)[0].requires_grad_(False)
    model = models[seed, arm, digest]
    path_rng, time_rng = map(np.random.default_rng, np.random.SeedSequence(key(seed, rep)).spawn(2))
    tmp = dst.with_suffix('.gz.partial')
    progress = out/'progress'/f'{rep:02d}.json'
    start = time.time()
    sampled = 0.
    info = dict(seed=seed, arm=arm, checkpoint=digest, rep=rep, key=key(seed, rep), checked=0,
                menu_rows=0, menu_check_seconds=0., masked_intervals=0, max_logq_error=0.,
                max_target_error=0., rescored=0, regular_checked=0, top_checked=0, start=start)
    top = []
    n_top = math.ceil(DRAWS/100)

    def menu_hook(module, inputs, output):
        t = time.perf_counter()
        verify_menu(module, inputs, output)
        info['menu_rows'] += len(inputs[0])
        info['menu_check_seconds'] += time.perf_counter()-t

    try:
        with gzip.open(tmp, 'wt', compresslevel=2) as stream:
            for off in range(0, DRAWS, BATCH):
                previous_audit = info['menu_check_seconds']
                hook = model.register_forward_hook(menu_hook)
                t = time.perf_counter()
                try:
                    paths = rollout(model, [obs]*BATCH, path_rng, CAP, 'unit')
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
                if (off+BATCH)%256 == 0 or off == 0:
                    info.update(sample_seconds=sampled, seconds=time.time()-start)
                    write(progress, info)

        top.sort(reverse=True)
        extra = [p for _,neg_i,p in top if not regular(-neg_i)]
        for off in range(0, len(extra), BATCH):
            audit_q(model, extra[off:off+BATCH], info)
        info.update(top_checked=len(top), top_draws=[-neg_i for _,neg_i,_ in top], sample_seconds=sampled,
                    sha256=sha(tmp), seconds=time.time()-start, finished=time.time())
        validate_marker(info, seed, arm, rep, digest, tmp)
        tmp.replace(dst)
        write(progress, info)
        write(marker, info)
        return info
    except BaseException as exc:
        error = dict(error=repr(exc), info=info)
        if isinstance(exc, CapExceeded):
            error['details'] = exc.details
        write(out/'failures'/f'{rep}_{time.time_ns()}.json', error)
        raise


def ready_checkpoints(seeds=SEEDS, arms=ARMS):
    return [(s,a) for s in seeds for a in arms if checkpoint(s,a).is_file()
            and (STAGE=='mid' or (checkpoint(s,a).parent/'sources.json').is_file())]


def evaluate(workers, pairs, limit=COUNT):
    """Evaluate registered (seed, arm) pairs, interleaved at each bank index."""
    with ExitStack() as stack:
        specs = {}
        for seed,arm in dict.fromkeys(pairs):
            spec = protocol(seed, arm)
            out = EVAL/str(seed)/arm
            for name in ('banks','progress','failures'):
                (out/name).mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(open(out/'sampler.lock','a'))
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            path = out/'protocol.json'
            if path.exists() and json.loads(path.read_text()) != spec:
                raise ValueError(f'Protocol drift at {path}')
            write(path, spec)
            specs[seed,arm] = spec
            print(seed, arm, 'frozen model', spec['checkpoint'], 'workers', workers, 'start', time.ctime(), flush=True)
        if not specs:
            print('No complete checkpoints available', flush=True)
            return
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                 initializer=setup) as pool:
            jobs = [pool.submit(run_bank,s,a,i,spec['checkpoint'])
                    for i in range(limit) for (s,a),spec in specs.items()]
            for job in as_completed(jobs):
                a = job.result()
                print(time.ctime(), a['seed'], a['arm'], 'bank', a['rep'], 'checked', a['checked'],
                      'rescored', a['rescored'], 'seconds', round(a['seconds'],2), flush=True)
        print('All requested banks verified', time.ctime(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=SEEDS)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--ready', action='store_true', help='Limit run to completed fits available at startup')
    parser.add_argument('--limit',type=int,choices=range(1,COUNT+1),default=COUNT)
    args = parser.parse_args()
    pairs = (ready_checkpoints(args.seeds, args.arms) if args.ready
             else [(s,a) for s in args.seeds for a in args.arms])
    evaluate(args.workers, pairs, args.limit)
