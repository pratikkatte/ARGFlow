"""Conditional CwR training. No graph, evidence, truth or oracle in ordinary runs."""
import json
import math
import time
import random
import resource
import sys
from pathlib import Path
import numpy as np
import torch
from environment import read_data
from gfn.objectives import objective
from training import network,read_checkpoint
from training.paths import rollout,rescore,CapExceeded
from training.replay import Replay

ARMS={'G1':('TB','source'),'G2':('SubTB','shared'),'G3':('SubTB','separate'),
      'G4':('SubTB','detached'),'G5':('DB','shared'),'G6':('Hybrid','shared'),
      'VI':('VI','source'),'oracle-db':('DB','shared'),'oracle-sub':('SubTB','shared')}
DEFAULT=dict(variant='A',flow_penalty=0.,policy_penalty=0.,arm='G1',data='data/S0.jsonl',out='results/demo',steps=240,seed=7,width=32,depth=2,
             device='cpu',threads=1,amp=False,flow_prior=True,mutation_base='unit',pair_features=True,
             batch=16,accum=1,lr=.001,flow_lr=.002,clip=10.,lam=.9,tb_weight=.25,
             chunk=512,save_every=60,cap=10000,explore=0,replay=0,capacity=1024,
             replay_mode='diverse',curriculum=0,log_every=25,wandb=False,hybrid_flow='separate',split_scale=1.,decay_steps=None)


def configure(options):
    unknown=set(options)-set(DEFAULT)
    if unknown: raise ValueError(f'Unknown keys {unknown}')
    cfg={**DEFAULT,**options}
    cfg['objective'],cfg['flow']=ARMS[cfg['arm']]
    if cfg['arm']=='G6':
        cfg['flow']=cfg['hybrid_flow']
        if cfg['flow']=='source': raise ValueError('Hybrid requires interior continuation')
    if cfg['arm']=='VI' and (cfg['replay'] or cfg['explore']):
        raise ValueError('Score-function VI requires fresh on-policy draws')
    if not (cfg['replay']>=0 and cfg['explore']>=0 and cfg['batch']>cfg['replay']+cfg['explore']):
        raise ValueError('At least one fresh policy path required')
    if any(cfg[k]<1 for k in ['steps','accum','cap','chunk','save_every','log_every','threads']):
        raise ValueError('Expected positive counts')
    if cfg['replay_mode'] not in ('legacy','reservoir','length','count','reward','diverse','high_weight','uniform_fifo'):
        raise ValueError('Unknown replay mode')
    if cfg['curriculum']<0 or not 0<=cfg['lam']<=1:
        raise ValueError('Invalid curriculum period or lambda')
    if cfg['replay'] and cfg['capacity']<1: raise ValueError('Empty replay capacity')
    if cfg['tb_weight']<0 or cfg['clip']<=0: raise ValueError('Invalid loss or gradient clipping')
    if cfg['variant'] not in ('A','B') or cfg['accum']!=1:
        raise ValueError('Unknown experiment or accumulation')
    if cfg['policy_penalty'] and (cfg['replay'] or cfg['explore']):
        raise ValueError('Refinement requires on-policy paths')
    expected={'A':('SubTB',.90,0.),'B':('SubTB',.99,0.)}
    if (cfg['objective'],cfg['lam'],cfg['tb_weight'])!=expected[cfg['variant']]:
        raise ValueError('Wrong factorial cell')
    if (cfg['flow'],cfg['replay_mode'],cfg['capacity'],cfg['replay'],cfg['batch'])!=('shared','high_weight',256,2,8):
        raise ValueError('Architecture or replay mismatch')
    if (cfg['steps'],cfg['decay_steps'])!=(10000,10000): raise ValueError('Wrong schedule')
    return cfg


def probe_gradients(sub,tb,params):
    # autograd.grad leaves accumulated parameter gradients untouched.
    groups=list(params)
    flat=[p for key in groups for p in params[key]]
    def get(loss):
        g=torch.autograd.grad(loss,flat,retain_graph=True,allow_unused=True)
        return [torch.zeros_like(p).flatten().double() if x is None else x.detach().flatten().double()
                for x,p in zip(g,flat)]
    x,y=get(sub),get(tb)
    result={}
    def measure(i,j,label):
        a,b=torch.cat(x[i:j]),torch.cat(y[i:j])
        na,nb=a.norm().item(),b.norm().item()
        result['norm_sub_'+label]=na
        result['norm_tb_'+label]=nb
        result['cos_'+label]=(a.dot(b).item()/(na*nb)) if na and nb else None
    measure(0,len(x),'all')
    k=0
    for key in groups:
        end=k+len(params[key])
        measure(k,end,key)
        k=end
    return result


def atomic_save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)


def train(options,resume=None,init=None,stop=None):
    if resume and init: raise ValueError('Use either resume or fresh optimizer adaptation')
    if resume:
        saved=read_checkpoint(resume)
        if options: raise ValueError('Resume restores all settings including device and schedule')
        cfg=saved['config']
    else: cfg=configure(options)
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
    if cfg['curriculum']: observations.sort(key=lambda o:(o.n,o.m,o.length))
    obs_map={o.name:o for o in observations}
    dataset=[o.to_dict() for o in observations]
    oracle=None
    if init or cfg['flow']!='shared' or cfg['arm'] not in ('G2','G6'):
        raise ValueError('E5.5 requires a shared encoder from scratch')
    model=network(cfg).to(device)
    if model.flow_encoder is not None or sum(p.numel() for p in model.parameters())!=42383:
        raise ValueError('Unexpected model size or encoder')
    if init:
        start_ck=read_checkpoint(init)
        start_ck['config'].setdefault('split_scale',1.)
        if any(start_ck['config'][k]!=cfg[k] for k in
               ('arm','flow','width','depth','pair_features','flow_prior','mutation_base','split_scale')):
            raise ValueError('Adaptation requires identical architecture and arm')
        model.load_state_dict(start_ck['model'])
    parameters={'encoder':[],'policy':[],'flow':[]}
    for name,p in model.named_parameters():
        group='encoder' if name.startswith('encoder.') else 'flow' if name.startswith('flow') else 'policy'
        if group=='flow' and (oracle or cfg['arm']=='VI'): p.requires_grad_(False)
        else: parameters[group].append(p)
    opt=torch.optim.Adam([dict(params=v,lr=cfg['flow_lr'] if k=='flow' else cfg['lr'])
                          for k,v in parameters.items() if v])
    horizon=cfg['decay_steps'] or cfg['steps']
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda i: .55+.45*math.cos(math.pi*min(i,horizon)/horizon))
    out=Path(cfg['out'])
    replay=Replay(cfg['capacity'],cfg['replay_mode'])
    history=[]
    if resume:
        if dataset!=saved['observations']: raise ValueError('Training observations changed')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        history=saved['history']
        rng.bit_generator.state=saved['rng']
        replay.restore(saved['replay'],obs_map)
        torch.set_rng_state(saved['torch_rng'])
        random.setstate(saved['python_rng'])
        if gpu: torch.cuda.set_rng_state(saved['cuda_rng'])
        if (out/'latest.pt').exists() and len(read_checkpoint(out/'latest.pt')['history'])>len(history):
            raise ValueError('A newer training state exists')
    else:
        out.mkdir(parents=True,exist_ok=False)
        cfg['initialized_from']=str(init) if init else None
        cfg['parameters']=sum(p.numel() for p in model.parameters() if p.requires_grad)
        (out/'config.json').write_text(json.dumps(cfg,indent=2))
    handle=None
    if cfg['wandb']:
        import wandb
        handle=wandb.init(project='argflow-scalable',config=cfg,dir=str(out.resolve()))
    def save():
        snap=dict(config=cfg,model=model.state_dict(),step=len(history))
        if len(history)%500==0 or len(history)==end:
            atomic_save(snap,out/f'step{len(history):06d}.pt')
        atomic_save(dict(**snap,optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                         history=history,replay=replay.state(),rng=rng.bit_generator.state,
                         observations=dataset,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),
                         cuda_rng=torch.cuda.get_rng_state() if gpu else None),out/'latest.pt')
    end=min(stop or cfg['steps'],cfg['steps'])
    if not resume: save()
    if end<len(history): raise ValueError('Stop precedes current update')
    elapsed=history[-1]['seconds'] if history else 0.
    with (out/'train.jsonl').open('w') as stream:
        for row in history: print(json.dumps(row),file=stream)
        for it in range(len(history)+1,end+1):
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            max_q_diff=0.
            fresh=[];old=[];unique=0;losses=[];times=[0.,0.,0.]
            for _ in range(cfg['accum']):
                reused=replay.draw(cfg['replay'],rng)
                pool=len(dataset)
                if cfg['curriculum']:
                    pool=min(pool,1+int((pool-1)*(it-1)/cfg['curriculum']))
                chosen=[observations[j] for j in rng.integers(pool,size=cfg['batch']-len(reused))]
                tick=time.perf_counter()
                try:
                    paths=rollout(model,chosen,rng,cfg['cap'],cfg['mutation_base'],cfg['explore'])
                except CapExceeded as e:
                    (out/'failure.json').write_text(json.dumps(dict(step=it,**e.details)))
                    raise
                times[0]+=time.perf_counter()-tick
                tick=time.perf_counter()
                fresh.extend(paths);old.extend(reused)
                q,k,v,mask,groups,num=rescore(model,paths+reused,oracle,cfg['chunk'])
                # Sampling and rescoring see different padding and batch sizes.
                with torch.no_grad():
                    checked=(q[:len(paths)]*mask[:len(paths)]).sum(1)
                    sampled=checked.new_tensor([path.log_behavior for path in paths])
                    diff=(checked-sampled).abs()
                    max_q_diff=max(max_q_diff,diff.max().item())
                    if not torch.allclose(checked,sampled,rtol=2e-6,atol=1e-5):
                        raise ArithmeticError(f'Inconsistent policy replay, max log q difference {max_q_diff}')
                unique+=num
                loss=objective(q,k,v,mask,cfg['objective'],cfg['lam'],cfg['tb_weight'],groups)
                # Keep the production objective and its reduction order unchanged.
                tb=objective(q,k,v,mask,'TB')
                sub=loss if cfg['objective']=='SubTB' else objective(q,k,v,mask,'SubTB',cfg['lam'])
                if not torch.allclose(loss.detach(),sub.detach()+cfg['tb_weight']*tb.detach(),rtol=1e-11,atol=1e-12):
                    raise ArithmeticError('Loss decomposition failed')
                current=((k.detach()-q.detach())*mask).sum(1)
                stats_extra=dict(subtb=sub.item(),tb=tb.item(),logw_var=current.var().item(),
                    fresh_logw_var=current[:len(paths)].var().item(),log_z=v[0,0].item())
                if it in (1,33) or it%50==0:
                    stats_extra.update(probe_gradients(sub,tb,parameters))
                if reused:
                    stats_extra['replay_logw_at_draw']=sum(p.log_reward-p.log_behavior for p in reused)/len(reused)
                    stats_extra['replay_logw_now']=((k.detach()-q.detach())*mask).sum(1)[len(paths):].mean().item()
                    stats_extra['buffer_logw_mean']=sum(p.log_reward-p.log_behavior for p in replay.items)/len(replay.items)
                times[1]+=time.perf_counter()-tick
                tick=time.perf_counter()
                losses.append(loss.detach())
                (loss/cfg['accum']).backward()
                times[2]+=time.perf_counter()-tick
            norms={}
            for name,params in parameters.items():
                gs=[p.grad.detach().norm() for p in params if p.grad is not None]
                if gs: norms[name]=torch.stack(gs).norm()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip'],error_if_nonfinite=True)
            lr=opt.param_groups[0]['lr']
            opt.step();scheduler.step()
            if cfg['replay']: replay.add(fresh,rng)
            stats=torch.stack([torch.stack(losses).mean(),norm,*norms.values()]).tolist()
            if not all(map(math.isfinite,stats)): raise FloatingPointError('Invalid update')
            duration=time.perf_counter()-start
            elapsed+=duration
            all_paths=fresh+old
            row=dict(step=it,seconds=elapsed,loss=stats[0],grad=stats[1],lr=lr,
                     rollout_s=times[0],rescore_s=times[1],backward_s=times[2],
                     fresh=len(fresh),replayed=len(old),encoded=unique,updates_s=1/duration,
                     paths_s=len(fresh)/duration,jumps=sum(p.size for p in all_paths),
                     longest=max(p.size for p in all_paths),memory_mb=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
            row.update(stats_extra)
            row.update({'grad_'+k:x for k,x in zip(norms,stats[2:])})
            for key,seq in [('fresh',fresh),('replay',old)]:
                if seq:
                    row[key+'_length']=sum(p.size for p in seq)/len(seq)
                    row[key+'_reward']=sum(p.log_reward for p in seq)/len(seq)
                    row[key+'_recomb']=sum(p.count for p in seq)/len(seq)
                    row[key+'_orders']=len({tuple(a.i for a in p.actions if a.kind=='M') for p in seq})
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak=rss/(2**20 if sys.platform=='darwin' else 1024)
            row.update(peak_mib=max(peak,history[-1]['peak_mib'] if history else 0.),
                       updates_per_s=it/elapsed, lengths=[p.size for p in all_paths],
                       logq_max_error=max_q_diff)
            history.append(row)
            print(json.dumps(row,allow_nan=False),file=stream,flush=True)
            if handle: handle.log(row)
            if it%cfg['log_every']==0 or it==end:
                print(out,it,round(elapsed,2),'s',round(row['loss'],5),'loss',row['longest'],'max jumps',flush=True)
            if it%cfg['save_every']==0 or it==end: save()
    if handle: handle.finish()
    return model,history
