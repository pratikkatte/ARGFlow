"""Chronological ordered histories. Retain all physical events including invisible ones."""
import math
from dataclasses import dataclass,asdict
from environment import State,Observation,Action,bits


@dataclass(frozen=True)
class Episode:
    obs: Observation
    actions: tuple
    log_reward: float
    log_behavior: float
    source: str = 'policy'

    @property
    def count(self): return sum(a.kind=='R' for a in self.actions)

    @property
    def size(self): return len(self.actions)

    def timed(self,rng):
        s=State.initial(self.obs)
        rates=[]
        for a in self.actions:
            rates.append(s.rate)
            s=s.step(a)
        if not s.terminal: raise ValueError('Incomplete path')
        return self.timed_from_rates(rng,rates)

    def timed_from_rates(self,rng,rates):
        """Sample durations from a validated path's pre-action physical rates."""
        assigned=[]
        out=[]
        for a,rate in zip(self.actions,rates,strict=True):
            if a.kind=='M':
                assigned.append(a.i)
            else:
                dt=float(rng.gamma(len(assigned)+1,1/rate))
                out.append(dict(kind=a.kind,i=a.i,j=a.j,mutations=assigned,dt=dt))
                assigned=[]
        if assigned: raise ValueError('Incomplete path')
        return out

    def packed(self):
        return dict(name=self.obs.name,actions=[(a.kind,a.i,a.j) for a in self.actions],
                    log_reward=self.log_reward,log_behavior=self.log_behavior,source=self.source)

    @classmethod
    def unpack(cls,d,observations):
        return cls(observations[d['name']],tuple(Action(*a) for a in d['actions']),
                   d['log_reward'],d['log_behavior'],d['source'])


def integrated(h,kappa,m,rate):
    """Log K for one unordered subset (sum over all orderings)."""
    return math.log(h)+(m*math.log(kappa) if m else 0)+math.lgamma(m+1)-(m+1)*math.log(rate)


def timed_joint(obs,events):
    """Direct visible log p(Y,G) and ordered augmented log p(Y,G,assignment,order).

    Compute exposure and compatible branch spans separately from assignment labels.
    """
    s=State.initial(obs)
    spans=[0.]*obs.m
    joint=extra=0.
    for event in events:
        dt=event['dt']
        if not 0<dt<math.inf: raise ValueError('Invalid duration')
        for material in s.material:
            for site in bits(material.matches): spans[site]+=dt
        a=Action(event['kind'],event['i'],event['j'])
        if a.kind not in ('C','R'): raise ValueError('Expected physical event')
        joint+=math.log(s.rate_of(a))-s.rate*dt
        m=len(event['mutations'])
        extra+=m*math.log(dt)-math.lgamma(m+1)
        for j in event['mutations']: s=s.step(Action('M',j))
        s=s.step(a)
    if not s.terminal: raise ValueError('Unfinished history')
    if obs.m: joint+=obs.m*math.log(obs.kappa)
    return joint+sum(map(math.log,spans)),joint+extra
