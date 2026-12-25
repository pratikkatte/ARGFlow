"""Fail closed on any incompatible, truncated or incorrectly scored path."""
import math
import numpy as np
import torch

from environment import Action, State
from evaluation.audit import visible_density
from likelihood.history import timed_joint
from training.paths import rescore


def path_check(path,events,base=None):
    obs = path.obs
    labels = [j for e in events for j in e['mutations']]
    if sorted(labels)!=list(range(obs.m)):
        raise ValueError('Each observed SNP must be assigned once')
    state = State.initial(obs)
    actions = []
    ordered = gamma = lp = 0.
    masked = 0
    for event in events:
        k = len(state.lineages)
        links = sum(line[-1][1]-line[0][0]-1 for line in state.lineages)
        physical = k*(k-1)/2+obs.rho*links
        exposure = sum(b-a for line in state.lineages for a,b,x in line if x!=obs.full)
        rate = physical + obs.kappa*exposure
        if physical!=state.hazard or rate!=state.rate:
            raise ArithmeticError('Physical clock differs')
        masked += int(sum(a.kind=='C' for a in state.menu)<k*(k-1)//2)
        m = len(event['mutations'])
        a = Action(event['kind'],event['i'],event['j'])
        dt = event['dt']
        if a.kind not in ('C','R') or not 0 < dt < math.inf:
            raise ValueError('Invalid event')
        # An ordered sequence has no m! reward multiplier.
        ordered += math.log(1. if a.kind=='C' else obs.rho)
        ordered += m*math.log(obs.kappa)-(m+1)*math.log(rate)
        gamma += (m+1)*math.log(rate)-rate*dt+m*math.log(dt)-math.lgamma(m+1)
        for choice in [Action('M',j) for j in event['mutations']]+[a]:
            if state.terminal: raise ValueError('Action after terminal state')
            if base:
                u = 1. if base=='unit' else obs.kappa
                mass = sum(b.kind=='C' for b in state.menu)+obs.rho*links+u*len(state.eligible)
                lp += math.log({'R':obs.rho,'C':1.,'M':u}[choice.kind])-math.log(mass)
            state=state.step(choice)
            actions.append(choice)
    if tuple(actions)!=path.actions or not state.terminal:
        raise ValueError('Invalid ordered history')
    visible, augmented=timed_joint(obs,events)
    errors=[abs(path.log_reward-ordered),abs(ordered+gamma-augmented),
            abs(visible-visible_density(obs,events))]
    if not np.isfinite(errors).all() or max(errors)>1e-7:
        raise ArithmeticError(f'Inconsistent target or clock {errors}')
    return lp,masked,max(errors)


@torch.no_grad()
def validate_batch(model,paths,events,proposal='unit'):
    if len(events)!=len(paths) or not len(paths):
        raise ValueError('Expected one event list per path')
    checks=[path_check(p,e,None if model is not None else proposal)
            for p,e in zip(paths,events)]
    minimum=0.
    if model is None:
        rebuilt=np.array([row[0] for row in checks])
    else:
        def support(module,inputs,output):
            nonlocal minimum
            lp=output[0].detach().numpy()
            for s,row in zip(inputs[0],lp):
                legal=row[:len(s.menu)]
                if not np.isfinite(legal).all() or abs(np.exp(legal).sum()-1.)>1e-10:
                    raise ArithmeticError('Missing support on a visited state')
                minimum=min(minimum,float(legal.min()))
        handle=model.register_forward_hook(support)
        try:
            q,_,_,mask,_,_=rescore(model,paths,chunk=64)
            rebuilt=(q*mask).sum(1).numpy()
        finally:
            handle.remove()
    sampled=np.array([p.log_behavior for p in paths])
    np.testing.assert_allclose(rebuilt,sampled,rtol=2e-6,atol=1e-5)
    return dict(checked=len(paths), masked_intervals=sum(c[1] for c in checks),
                max_target_error=max(c[2] for c in checks),
                max_logq_error=float(np.max(abs(rebuilt-sampled))),
                min_neural_menu_logp=minimum if model is not None else None)
