"""Only states reached by the current batch are encoded."""
import math
import numpy as np
import torch
from environment import Action,State
from likelihood.history import Episode


class CapExceeded(RuntimeError):
    def __init__(self,observations,active,paths,cap):
        self.details=dict(cap=cap,active=active,names=[o.name for o in observations],
                          actions=[[(a.kind,a.i,a.j) for a in p] for p in paths])
        super().__init__(f'{len(active)} of {len(paths)} paths unfinished after {cap} jumps')


def base_logp(s,mode):
    """Compatible proposal with all valid physical rates, unit or physical mutation weight."""
    h=np.array([a.size*(1. if a.kind=='M' and mode=='unit' else s.rate_of(a)) for a in s.menu])
    return np.log(h)-math.log(h.sum())


@torch.no_grad()
def rollout(model,observations,rng,cap=10000,proposal='unit',explore=0):
    """One batched neural call per active depth. Cache only within this rollout."""
    states=[State.initial(o) for o in observations]
    actions=[[] for _ in states]
    reward=[0.]*len(states)
    behavior=[0.]*len(states)
    active=list(range(len(states)))
    cache={}
    cached_actions=0
    device=next(model.parameters()).device if model is not None else torch.device('cpu')
    is_prior=[model is None or i>=len(states)-explore for i in active]
    for _ in range(cap):
        if not active: break
        network=list(dict.fromkeys(states[i] for i in active if not is_prior[i] and states[i] not in cache))
        if network:
            lp,_=model(network)
            if device.type=='cuda':
                # One host transfer per depth for action choice and the sampled mass.
                idx={s:k for k,s in enumerate(network)}
                ids=[i for i in active if not is_prior[i]]
                rows=lp[torch.tensor([idx[states[i]] for i in ids],device=device)]
                j=(rows-torch.empty_like(rows).exponential_().log()).argmax(1)
                draws=torch.stack([j.double(),rows.gather(1,j[:,None]).flatten()],1).cpu().tolist()
                picked=dict(zip(ids,draws))
            else:
                for s,z in zip(network,lp.numpy()):
                    cache[s]=z[:len(s.menu)].copy()
                    cached_actions+=len(s.menu)
        later=[]
        for i in active:
            s=states[i]
            if device.type=='cuda' and not is_prior[i]:
                j,val=picked[i]
                j=int(j)
            else:
                z=base_logp(s,proposal) if is_prior[i] else cache[s]
                j=int(np.argmax(z+rng.gumbel(size=len(z))))
                val=float(z[j])
            a=s.menu[j]
            if not math.isfinite(val): raise FloatingPointError('Nonfinite action score')
            behavior[i]+=val-math.log(a.size)
            if a.kind=='R':
                a=Action('R',a.i,int(rng.integers(a.j,a.stop)) if a.size>1 else a.j)
            reward[i]+=s.log_weight(a)
            actions[i].append(a)
            states[i]=s.step(a)
            if not states[i].terminal: later.append(i)
        # Bound retained CPU menus independent of trajectory length.
        if cached_actions>8192:
            cache.clear()
            cached_actions=0
        active=later
    if active: raise CapExceeded(observations,active,actions,cap)
    return [Episode(o,tuple(a),w,p,'proposal' if x else 'policy')
            for o,a,w,p,x in zip(observations,actions,reward,behavior,is_prior)]


def rescore(model,batch,oracle=None,chunk=512):
    """Rebuild all paths. Deduplicate identical states within a gradient step."""
    table={}
    shape=(len(batch),max(p.size for p in batch))
    idx=np.zeros(shape,np.int64)
    sel=np.zeros(shape,np.int64)
    width=np.zeros(shape)
    weight=np.zeros(shape)
    valid=np.zeros(shape,bool)
    labels={}
    shed=sum(p.size for p in batch)>chunk
    groups=[]
    for i,p in enumerate(batch):
        groups.append(labels.setdefault(p.obs,len(labels)))
        s=State.initial(p.obs)
        for j,a in enumerate(p.actions):
            idx[i,j]=table.setdefault(s,len(table))
            k=s.index(a)
            sel[i,j]=k
            width[i,j]=math.log(s.menu[k].size)
            weight[i,j]=s.log_weight(a)
            valid[i,j]=True
            nxt=s.step(a)
            if shed: s.drop_candidates()
            s=nxt
        if not s.terminal or not math.isclose(weight[i].sum(),p.log_reward,abs_tol=1e-9):
            raise ValueError('Incomplete replay or inconsistent reward')
    device=next(model.parameters()).device
    def tensor(x): return torch.as_tensor(x,device=device)
    states=list(table)
    # Gather only selected actions, avoiding global padding across chunks.
    qflat=[];vflat=[];positions=[]
    for start in range(0,len(states),chunk):
        subset=states[start:start+chunk]
        rows=np.flatnonzero(valid.ravel() & (idx.ravel()>=start) & (idx.ravel()<start+chunk))
        si=tensor(idx.ravel()[rows]-start)
        choices=tensor(sel.ravel()[rows])
        def selected(rows_arg,cols_arg,subset=subset):
            try:
                lp,v=model(subset)
                return lp[rows_arg,cols_arg],v[rows_arg]
            finally:
                if shed:
                    for state in subset: state.drop_candidates()
        if len(states)>chunk and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            q,v=checkpoint(selected,si,choices,use_reentrant=False)
        else: q,v=selected(si,choices)
        qflat.append(q);vflat.append(v);positions.append(rows)
    indices=tensor(np.concatenate(positions))
    def restore(chunks):
        values=torch.cat(chunks)
        return values.new_zeros(idx.size).scatter(0,indices,values).reshape(shape)
    q=restore(qflat)-tensor(width)
    v=restore(vflat) if oracle is None else tensor(np.array([oracle(s) for s in states],dtype=float)[idx])
    return q,tensor(weight),v,tensor(valid),tensor(groups),len(states)
