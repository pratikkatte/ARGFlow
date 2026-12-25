"""Unweighted off-policy batches for balance objectives only."""
from collections import defaultdict
import math
from likelihood.history import Episode


class Replay:
    def __init__(self, capacity, mode, top_fraction=0.10):
        self.top_fraction=top_fraction
        self.items=[]
        self.seen=0
        self.elite={}
        self.capacity=capacity
        self.mode=mode

    def add(self,episodes,rng):
        for p in episodes:
            self.seen+=1
            if not self.capacity: continue
            if self.mode in ('high_weight','uniform_fifo'):
                self.items.append(p)
                if len(self.items)>self.capacity: self.items.pop(0)
                continue
            if len(self.items)<self.capacity: self.items.append(p)
            else:
                j=int(rng.integers(self.seen))
                if j<self.capacity: self.items[j]=p
            if self.mode=='legacy':
                self.elite[p.obs,p.actions]=p
                if len(self.elite)>4:
                    del self.elite[min(self.elite,key=lambda k:self.elite[k].log_reward)]

    def draw(self,count,rng):
        if not self.items or not count: return []
        if self.mode in ('high_weight','uniform_fifo'):
            if len(self.items)<self.capacity: return []
            if self.mode=='uniform_fifo':
                return [self.items[int(i)] for i in rng.choice(len(self.items),size=count,replace=False)]
            count_high=math.ceil(self.top_fraction*self.capacity)
            top=sorted(self.items,key=lambda p:p.log_reward-p.log_behavior,reverse=True)[:count_high]
            return [top[int(i)] for i in rng.choice(len(top),size=count,replace=False)]
        groups=defaultdict(list)
        for p in self.items:
            if self.mode=='length': key=p.size
            elif self.mode=='count': key=p.count
            elif self.mode=='reward': key=int(p.log_reward//5)
            elif self.mode=='diverse':
                key=(p.obs.name,p.count,tuple(a.i for a in p.actions if a.kind=='M'))
            elif self.mode in ('legacy','reservoir'): key=0
            else: raise ValueError(self.mode)
            groups[key].append(p)
        strata=list(groups.values())
        result=[]
        for _ in range(count):
            group=(list(self.elite.values()) if self.elite and rng.random()<.5
                   else strata[int(rng.integers(len(strata)))])
            result.append(group[int(rng.integers(len(group)))])
        return result

    def state(self):
        return dict(seen=self.seen,items=[p.packed() for p in self.items],
                    elite=[p.packed() for p in self.elite.values()])

    def restore(self,state,observations):
        self.seen=state['seen']
        self.items=[Episode.unpack(p,observations) for p in state['items']]
        for row in state['elite']:
            p=Episode.unpack(row,observations)
            self.elite[p.obs,p.actions]=p
