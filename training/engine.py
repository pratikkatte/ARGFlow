"""Conditional CwR training. No graph, evidence, truth or oracle in ordinary runs."""
import hashlib
import io
import json
import math
import time
import random
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import torch
from configuration import LOG_SETTINGS, configure, normalize_checkpoint, wide_shape
from environment import read_data
from gfn.objectives import objective
from training import network,read_checkpoint
from training.metrics import ClipWindow, policy_summary, progress_text
from training.paths import rollout,rescore,CapExceeded,RolloutScores
from training.replay import Replay
from training.tensor_rollout import make_runner


def _memory_metrics(device, status=Path('/proc/self/status')):
    """Sample process RSS and PyTorch allocator counters without synchronizing CUDA."""
    metrics = {}
    if device.type == 'cuda':
        # Preserve memory_mb as the peak allocation since this fit started.
        metrics.update(memory_mb=torch.cuda.max_memory_allocated(device) / 2**20,
                       gpu_allocated_mib=torch.cuda.memory_allocated(device) / 2**20,
                       gpu_reserved_mib=torch.cuda.memory_reserved(device) / 2**20,
                       gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20)
    try:
        lines = status.read_bytes().splitlines()
    except OSError:
        return metrics  # Linux procfs may be unavailable or restricted.
    names = {b'VmRSS:': 'host_rss_mib', b'VmHWM:': 'host_peak_rss_mib'}
    for line in lines:
        fields = line.split()
        if len(fields) == 3 and fields[0] in names and fields[1].isdigit() and fields[2] == b'kB':
            metrics[names[fields[0]]] = int(fields[1]) / 1024
    return metrics


@torch.no_grad()
def clip_gradients(model, groups, mode, limit, *, measure_groups=True):
    """Clip accumulated gradients and return the pre-clip total and group L2 norms."""
    if mode not in ('independent', 'global'):
        raise ValueError(f'Unknown clipping mode: {mode}')
    norms = {}
    if mode == 'independent' or measure_groups:
        for name, params in groups.items():
            active = [p for p in params if p.grad is not None]
            if not active:
                # Unused heads (e.g. flow for VI) have no gradient on this update.
                norms[name] = next(model.parameters()).new_zeros(())
            elif mode == 'independent':
                norms[name] = torch.nn.utils.clip_grad_norm_(active, limit, error_if_nonfinite=True)
            else:
                norms[name] = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in active]))
    if mode == 'global':
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
    else:
        total = torch.linalg.vector_norm(torch.stack(list(norms.values())))
    return total, norms


def probe_gradients(sub,tb,params):
    # autograd.grad leaves accumulated parameter gradients untouched.
    flat=[p for group in params.values() for p in group]
    def get(loss):
        g=torch.autograd.grad(loss,flat,retain_graph=True,allow_unused=True)
        return torch.cat([torch.zeros_like(p).flatten().double() if x is None else x.detach().flatten().double()
                          for x,p in zip(g,flat)])
    return torch.stack((get(sub),get(tb)))


def probe_stats(gradients,params):
    """Measure norms and cosine similarity after averaging microbatch gradients."""
    result={}
    def measure(pair,label):
        a,b=pair
        na,nb=a.norm().item(),b.norm().item()
        result['norm_sub_'+label]=na
        result['norm_tb_'+label]=nb
        result['cos_'+label]=(a.dot(b).item()/(na*nb)) if na and nb else None
    measure(gradients,'all')
    k=0
    for key,group in params.items():
        end=k+sum(p.numel() for p in group)
        measure(gradients[:,k:end],key)
        k=end
    return result


def checkpoint_step(saved):
    """The scheduler advances every update, even if no metrics are logged."""
    step = saved['step']
    if step < 0 or saved['scheduler']['last_epoch'] != step:
        raise ValueError('Checkpoint step and scheduler disagree')
    previous = 0
    for row in saved['history']:
        if not previous < row['step'] <= step:
            raise ValueError('Checkpoint history has inconsistent update numbers')
        previous = row['step']
    return step


def open_history(path, history):
    """Recover missing rows or discard uncheckpointed rows after an interruption."""
    if history or path.exists():
        expected = ''.join(json.dumps(row, allow_nan=False) + '\n' for row in history)
        if not path.exists() or path.read_bytes() != expected.encode():
            path.write_text(expected)
    return path.open('a')


def atomic_save(obj,path):
    tmp=path.with_name('.'+path.name+'.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def _initialize_policy(model, cfg, path):
    """Transfer only the encoder and action heads, before creating the rollout runner."""
    raw = Path(path).read_bytes()
    source = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if not isinstance(source, dict) or source.get('kind') != 's6_policy_pretrain':
        raise ValueError('Expected an s6_policy_pretrain checkpoint')
    # Breakpoint bins have the same output shape under two different parameterizations.
    keys = ('width', 'depth', 'pair_features', 'mutation_base', 'split_scale', 'snp_bins', 'snp_mix')
    changed = [key for key in keys if source['config'].get(key) != cfg[key]]
    if changed:
        raise ValueError(f'Incompatible initial policy settings: {", ".join(changed)}')
    policy = {k: v for k, v in source['model'].items() if not k.startswith('flow')}
    state = model.state_dict()
    if policy.keys() != {k for k in state if not k.startswith('flow')}:
        raise ValueError('Incompatible initial policy parameters')
    for key, tensor in policy.items():
        if (tensor.shape != state[key].shape or tensor.dtype != state[key].dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError(f'Invalid initial policy parameter: {key}')
    model.load_state_dict({**state, **policy})
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), step=source['step'])


def train(options,resume=None,stop=None,*,monitor_every=0,on_monitor=None,initial_policy=None):
    if initial_policy is not None and resume is not None:
        raise ValueError('initial_policy cannot be combined with resume')
    if resume:
        saved=read_checkpoint(resume)
        if options.keys() - set(LOG_SETTINGS):
            raise ValueError('Only logging intervals can be changed on resume')
        recorded = saved['config']
        cfg = configure({**normalize_checkpoint(recorded), **options})
    else:
        cfg=configure(options)
        recorded=cfg
    conditional = cfg['objective'] == 'ConditionalSubTB'
    if conditional:
        from gfn.conditional import conditional_loss
    if cfg['ess_gamma']:
        from gfn.adaptive import adaptive_loss
    elif cfg['ess_weight']:
        from gfn.ess import ess_loss
    kind = 'SubTB' if conditional else cfg['objective']
    device=torch.device(cfg['device'])
    gpu=device.type=='cuda'
    if gpu and not torch.cuda.is_available(): raise RuntimeError('Requested CUDA is unavailable')
    if gpu:
        torch.cuda.set_device(device.index or 0)
        torch.cuda.reset_peak_memory_stats()
    if stop is not None and stop<1: raise ValueError('Stop must be a positive update')
    torch.set_num_threads(cfg['threads'])
    seed=cfg['seed']
    random.seed(seed);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    observations=read_data(cfg['data'])
    obs_map={o.name:o for o in observations}
    dataset=[o.to_dict() for o in observations]
    model=network(cfg).to(device)
    if initial_policy is not None:
        cfg['initialized_from'] = _initialize_policy(model, cfg, initial_policy)
    runner=make_runner(model, observations, cfg['batch'], cfg['rollout_backend'], cfg['explore'],
                       wide_shape=wide_shape(cfg),
                       compact_traces=cfg['compact_traces'], trace_budget_mib=cfg['trace_budget_mib'],
                       activation_checkpoint_mib=cfg['activation_checkpoint_mib'])
    parameters={'encoder':[],'policy':[],'flow':[]}
    for name,p in model.named_parameters():
        group='encoder' if name.startswith('encoder.') else 'flow' if name.startswith('flow') else 'policy'
        parameters[group].append(p)
    opt=torch.optim.Adam([dict(params=v,lr=cfg['flow_lr'] if k=='flow' else cfg['lr'])
                          for k,v in parameters.items() if v])
    horizon=cfg['decay_steps']
    floor=cfg['min_lr_ratio']
    def lr_ratio(i):
        return (1+floor)/2+(1-floor)/2*math.cos(math.pi*min(i,horizon)/horizon)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lr_ratio)
    out=Path(cfg['out'])
    files=cfg['files']
    recovery=out/files['latest']
    replay = Replay(cfg['capacity'], cfg['replay_mode'], cfg['replay_top_fraction'])
    interval = cfg['log_every']
    progress = cfg['progress_every'] or interval
    clips = ClipWindow(cfg, device, saved.get('clip_window') if resume else None) if interval else None
    if not interval or len(observations) != 1:
        if interval and monitor_every:
            print("Checkpoint evaluation needs a single observation. Logging each observation separately.",
                  flush=True)
        monitor_every = 0
    history=[]
    step=0
    elapsed=0.
    if resume:
        if dataset!=saved['observations']: raise ValueError('Training observations changed')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        step=checkpoint_step(saved)
        history=saved['history']
        elapsed=saved.get('seconds', history[-1]['seconds'] if history else 0.)
        rng.bit_generator.state=saved['rng']
        replay.restore(saved['replay'],obs_map)
        torch.set_rng_state(saved['torch_rng'])
        random.setstate(saved['python_rng'])
        if gpu: torch.cuda.set_rng_state(saved['cuda_rng'])
        if recovery.exists() and not recovery.samefile(resume) and read_checkpoint(recovery)['step'] > step:
            raise ValueError('A newer training state exists')
    else:
        out.mkdir(parents=True,exist_ok=False)
        if initial_policy is None:
            cfg['initialized_from']=None
        cfg['parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
    def save(step, *, monitor=False):
        every=cfg['snapshot_every']
        snapshot=monitor or step==cfg['steps'] or (every and (step%every==0 or step==end))
        latest=monitor or step%cfg['save_every']==0 or step==end
        if not (snapshot or latest): return
        snap=dict(config=recorded,model=model.state_dict(),step=step)
        if snapshot:
            atomic_save(snap,out/files['snapshot'].format(step=step))
        if not latest: return
        atomic_save(dict(**snap,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                         clip_window=clips.state() if clips else None,
                         history=history,seconds=elapsed,replay=replay.state(),rng=rng.bit_generator.state,
                         observations=dataset,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
                         cuda_rng=torch.cuda.get_rng_state() if gpu else None),recovery)
    end=min(stop or cfg['steps'],cfg['steps'])
    if not resume:
        save(0)
    if end < step:
        raise ValueError('Stop precedes current update')

    stream = open_history(out / files['history'], history) if interval else nullcontext()
    with stream as log:
        for it in range(step + 1, end + 1):
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            fresh, losses = [], []
            replayed = 0
            sparse_batches = sparse_paths = trace_bytes = 0
            probe = interval and cfg['probe_every'] and it % cfg['probe_every'] == 0
            probes = None
            aux_losses, ess_losses, pair_count = [], [], 0
            beta_sum = tempered_ess_sum = 0.
            for micro in range(cfg['accum']):
                reused = replay.draw(cfg['replay'], rng)
                replayed += len(reused)
                chosen = [observations[j] for j in rng.integers(len(dataset), size=cfg['batch']-len(reused))]
                scores = RolloutScores(device) if gpu else None
                try:
                    paths = rollout(model, chosen, rng, cfg['cap'], cfg['mutation_base'], cfg['explore'],
                                    scores=scores, runner=runner)
                except CapExceeded as exc:
                    (out / 'failure.json').write_text(json.dumps(dict(step=it, **exc.details)))
                    raise
                fresh.extend(paths)
                if runner is not None and runner.compact_traces:
                    if scores.trace is None:
                        sparse_batches += 1
                        sparse_paths += len(paths)
                    else:
                        sparse_batches += bool(scores.trace.sparse_rows)
                        sparse_paths += len(scores.trace.sparse_rows)
                        trace_bytes = max(trace_bytes, sum(x.nbytes for x in scores.trace.fields))
                batch = paths + reused
                traces = []
                if conditional and scores is not None and scores.trace is not None:
                    # Keep both tensor traces just until the alternate orders are scored.
                    q, k, v, mask, groups, _ = scores.trace.rescore(batch, cfg['chunk'], traces=traces)
                else:
                    q, k, v, mask, groups, _ = rescore(model, batch, chunk=cfg['chunk'], scores=scores)
                del scores
                # Only fresh policy draws have comparable behavior scores.
                n_policy = len(paths) - cfg['explore']
                if n_policy:
                    with torch.no_grad():
                        checked = (q[:n_policy] * mask[:n_policy]).sum(1)
                        sampled = checked.new_tensor([p.log_behavior for p in paths[:n_policy]])
                        if not torch.allclose(checked, sampled, rtol=2e-6, atol=1e-5):
                            diff = (checked - sampled).abs().max().item()
                            raise ArithmeticError(f'Inconsistent policy replay, max log q difference {diff}')

                loss = objective(q, k, v, mask, kind, cfg['lam'], cfg['tb_weight'], groups)
                if probe:
                    tb = loss if cfg['objective'] == 'TB' else objective(q, k, v, mask, 'TB')
                    sub = loss if kind == 'SubTB' else objective(q, k, v, mask, 'SubTB', cfg['lam'])
                    grads = probe_gradients(sub, tb, parameters)
                    probes = grads if probes is None else probes.add_(grads)
                if conditional:
                    # Reconstruct this auxiliary stream on resume without changing rollout RNG.
                    aux, count = conditional_loss(
                        model, batch, q, k, pairs=cfg['conditional_pairs'],
                        chunk=cfg['chunk'], rng=np.random.default_rng([seed, it, micro]), traces=traces)
                    del traces
                    aux_losses.append(aux.detach())
                    pair_count += count
                    loss = loss + cfg['conditional_weight'] * aux
                if cfg['ess_weight']:
                    if cfg['ess_gamma']:
                        penalty, beta, effective = adaptive_loss(q, k, mask, paths[:n_policy],
                                                                  cfg['ess_gamma'])
                        beta_sum += beta
                        tempered_ess_sum += effective
                    else:
                        penalty = ess_loss(q, k, v, mask, groups, n_policy, cfg['ess_prefix_mix'])
                    ess_losses.append(penalty.detach())
                    loss = loss + cfg['ess_weight'] * penalty
                losses.append(loss.detach())
                (loss / cfg['accum']).backward()

            report = interval and (it % interval == 0 or it == end)
            norm, raw = clip_gradients(model, parameters, cfg['clip_mode'], cfg['clip'],
                                       measure_groups=report or probe)
            if clips:
                clips.add(norm, raw)
            mean_loss = torch.stack(losses).mean().item()
            if not math.isfinite(mean_loss):
                raise FloatingPointError('Invalid loss')
            lr = opt.param_groups[0]['lr']
            opt.step()
            scheduler.step()
            if cfg['replay']:
                replay.add(fresh, rng)
            update_seconds = time.perf_counter() - start
            elapsed += update_seconds

            if report or probe:
                row = dict(step=it, loss=mean_loss, lr=lr, grad=norm.item(), seconds=elapsed,
                           fresh=len(fresh), replayed=replayed, update_seconds=update_seconds)
                if conditional or ess_losses:
                    row['subtb_loss'] = mean_loss
                if ess_losses:
                    if cfg['ess_gamma']:
                        row['ess_beta'] = beta_sum / len(ess_losses)
                        row['ess_tempered'] = tempered_ess_sum / len(ess_losses)
                    row['ess_loss'] = torch.stack(ess_losses).mean().item()
                    row['subtb_loss'] -= cfg['ess_weight'] * row['ess_loss']
                if conditional:
                    kl = torch.stack(aux_losses).mean().item()
                    row.update(conditional_kl=kl, conditional_pairs=pair_count)
                    row['subtb_loss'] -= cfg['conditional_weight'] * kl
                row.update(policy_summary(fresh))
                row.update(clips.summary(reset=report))
                row.update({'grad_'+name: value.item() for name, value in raw.items()})
                row.update(_memory_metrics(device))
                if runner is not None and runner.compact_traces:
                    row.update(fresh_trace_mib=trace_bytes / 2**20, fresh_sparse_batches=sparse_batches,
                               fresh_sparse_paths=sparse_paths)
                if probe:
                    row.update(probe_stats(probes / cfg['accum'], parameters))
                history.append(row)
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                if report and (it % progress == 0 or it == end):
                    print(progress_text(cfg, row), flush=True)
            due = bool(monitor_every and it % monitor_every == 0)
            save(it, monitor=due)
            if due:
                on_monitor(out/files['snapshot'].format(step=it))
    return model, history
