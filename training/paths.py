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


class RolloutScores:
    """Differentiable policy rows for one CUDA training microbatch only.

    Keep the forward graph while the CUDA allocator is below a soft limit.
    Replay, exploration and uncached states still use chunked rescoring.
    """
    def __init__(self, device, limit=None):
        self.device = device
        if limit is None:
            total = torch.cuda.get_device_properties(device).total_memory
            limit = min(1 << 30, total // 8)
        self.limit = limit
        self.index = {}
        self.menus = []
        self.values = []
        self.trace = None
        self.n_actions = self.n_states = 0

    def evaluate(self, model, states):
        if torch.cuda.memory_allocated(self.device) >= self.limit:
            return model(states)[0]
        with torch.enable_grad():
            lp, v = model(states)
            self.menus.append(lp.flatten())
            self.values.append(v)
        for row, state in enumerate(states):
            self.index[state] = (self.n_actions + row * lp.shape[1], self.n_states + row)
        self.n_actions += lp.numel()
        self.n_states += len(states)
        return lp.detach()


@torch.no_grad()
def rollout(model,observations,rng,cap=10000,proposal='unit',explore=0,*,scores=None,
            runner=None,_prefix=None,clock_rates=None):
    """Optionally collect exact per-jump clock rates for complete tensor draws."""
    if runner is not None:
        if explore or runner.model is not model or any(o != runner.obs for o in observations):
            raise ValueError('Tensor runner does not match rollout')
        return runner.draw(len(observations),rng,cap,scores,clock_rates=clock_rates)
    states=[State.initial(o) for o in observations]
    actions=[[] for _ in states]
    reward=[0.]*len(states)
    behavior=[0.]*len(states)
    active=list(range(len(states)))
    cache={}
    cached_actions=0
    device=next(model.parameters()).device if model is not None else torch.device('cpu')
    is_prior=[model is None or i>=len(states)-explore for i in active]
    if _prefix is not None:
        for i,p in enumerate(_prefix):
            actions[i]=list(p.actions)
            behavior[i]=p.log_behavior
            reward[i]=p.log_reward
            for a in p.actions:
                states[i]=states[i].step(a)
        active=[i for i in active if not states[i].terminal]
    for depth in range(cap):
        if not active: break
        if _prefix is not None:
            # Overflow can freeze rows at different depths within one window.
            waiting=[i for i in active if len(actions[i])>depth]
            active=[i for i in active if len(actions[i])<=depth]
        ids=[i for i in active if not is_prior[i]]
        network=list(dict.fromkeys(states[i] for i in ids if states[i] not in cache))
        if network:
            if scores is not None:
                lp=scores.evaluate(model,network)
            else:
                lp,_=model(network)
            if device.type=='cuda':
                # One host transfer per depth for action choice and the sampled mass.
                rows=lp
                if len(ids)!=len(network):
                    idx={s:k for k,s in enumerate(network)}
                    indices=torch.tensor([idx[states[i]] for i in ids])
                    rows=lp[indices.to(device,non_blocking=True)]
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
            a=s.action_at(j)
            if not math.isfinite(val): raise FloatingPointError('Nonfinite action score')
            behavior[i]+=val-math.log(a.size)
            if a.kind=='R':
                a=Action('R',a.i,int(rng.integers(a.j,a.stop)) if a.size>1 else a.j)
            reward[i]+=s.log_weight(a)
            actions[i].append(a)
            states[i]=s.step(a)
            if not states[i].terminal: later.append(i)
        if scores is not None:
            for s in network: s.drop_candidates()
        # Bound retained CPU menus independent of trajectory length.
        if cached_actions>8192:
            cache.clear()
            cached_actions=0
        active=later if _prefix is None else later+waiting
    if active: raise CapExceeded(observations,active,actions,cap)
    return [Episode(o,tuple(a),w,p,'proposal' if x else 'policy')
            for o,a,w,p,x in zip(observations,actions,reward,behavior,is_prior)]


def rescore(model,batch,oracle=None,chunk=512,*,scores=None):
    """Return on-device trajectories and the number of scored states.

    Sparse rescoring deduplicates equal states. Tensor traces retain visits.
    """
    if scores is not None and scores.trace is not None and oracle is None:
        if scores.trace.runner.model is not model:
            raise ValueError('Tensor trace belongs to a different policy')
        return scores.trace.rescore(batch,chunk)
    table={}
    shape=(len(batch),max(p.size for p in batch))
    idx=np.zeros(shape,np.int64)
    cached_rows, cached_choices = [], []
    cached = scores.index if scores is not None and oracle is None else {}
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
            k,size=s.selection(a)
            hit=cached.get(s)
            if hit is None:
                idx[i,j]=table.setdefault(s,len(table))
                sel[i,j]=k
            else:
                idx[i,j]=-1
                cached_rows.append(i*shape[1]+j)
                cached_choices.append((hit[0]+k,hit[1]))
            width[i,j]=math.log(size)
            weight[i,j]=s.log_weight(a)
            valid[i,j]=True
            nxt=s.step(a)
            if shed: s.drop_candidates()
            s=nxt
        if not s.terminal or not math.isclose(weight[i].sum(),p.log_reward,abs_tol=1e-9):
            raise ValueError('Incomplete replay or inconsistent reward')
    device=next(model.parameters()).device
    def tensor(x): return torch.as_tensor(x).to(device,non_blocking=True)
    states=list(table)
    # Gather only selected actions, avoiding global padding across chunks.
    qflat=[];vflat=[];positions=[]
    if cached_rows:
        # Recover the selected columns independently from the actions, including
        # exact breakpoint links. No graph enters replay or a saved checkpoint.
        actions,values=tensor(np.asarray(cached_choices,np.int64)).unbind(1)
        qflat.append(torch.cat(scores.menus)[actions])
        vflat.append(torch.cat(scores.values)[values])
        positions.append(np.asarray(cached_rows,np.int64))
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
    return q,tensor(weight),v,tensor(valid),tensor(groups),len(states)+len(cached)
