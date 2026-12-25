"""Sparse Hudson CwR. Integer links, continuous labelled SNP positions, time in 2Ne."""
from dataclasses import dataclass, asdict
from functools import cached_property
from bisect import bisect_left
from itertools import combinations
from typing import Tuple
import json
import math

Lineage = Tuple[Tuple[int, int, int], ...]


@dataclass(frozen=True)
class Observation:
    name: str
    length: int
    ne: float
    mu: float
    r: float
    positions: tuple
    genotypes: tuple

    def __post_init__(self):
        object.__setattr__(self, 'positions', tuple(self.positions))
        object.__setattr__(self, 'genotypes', tuple(tuple(x) for x in self.genotypes))
        if not isinstance(self.length, int) or self.length < 1 or self.n < 2:
            raise ValueError('Need positive integer length and at least two haplotypes')
        if not (self.ne > 0 and self.mu >= 0 and self.r >= 0 and
                math.isfinite(self.ne+self.mu+self.r+self.kappa+self.rho)):
            raise ValueError('Invalid rates')
        if any(len(row) != self.m or any(x not in (0, 1) for x in row) for row in self.genotypes):
            raise ValueError('Expected phased binary rows on all sites')
        if any(not 0 <= x < self.length for x in self.positions) or any(
                a >= b for a,b in zip(self.positions,self.positions[1:])):
            raise ValueError('Expected strictly increasing SNP positions inside the region')
        if self.m and self.kappa == 0:
            raise ValueError('SNPs impossible with zero mutation rate')
        by_block = {}
        for x,t in zip(self.positions,self.targets):
            if t in (0,self.full):
                raise ValueError('Only segregating sites are supported')
            block = by_block.setdefault(int(x) if self.rho else 0,set())
            if any(t & u and t & u not in (t,u) for u in block):
                raise ValueError('Crossing clades with no recombination link have zero evidence')
            block.add(t)
        object.__setattr__(self,'_key',hash((self.name,self.length,self.ne,self.mu,
                                             self.r,self.positions,self.genotypes)))

    def __hash__(self):
        return self._key

    @property
    def n(self): return len(self.genotypes)

    @property
    def m(self): return len(self.positions)

    @property
    def full(self): return (1 << self.n)-1

    @property
    def kappa(self): return 2*self.ne*self.mu

    @property
    def rho(self): return 2*self.ne*self.r  # per link

    @cached_property
    def targets(self):
        return tuple(sum(int(row[j]) << i for i,row in enumerate(self.genotypes))
                     for j in range(self.m))

    def to_dict(self): return asdict(self)

    @classmethod
    def from_dict(cls,d): return cls(**d)


def read_data(path):
    with open(path) as f:
        rows = [Observation.from_dict(json.loads(x)) for x in f if x.strip()]
    if not rows or len(set(o.name for o in rows)) != len(rows):
        raise ValueError('Expected one or more uniquely named observations')
    return rows


@dataclass(frozen=True)
class Action:
    kind: str
    i: int
    j: int = -1
    stop: int = -1    # exclusive bin end for R menu entries only

    @property
    def size(self):
        return self.stop-self.j if self.kind == 'R' and self.stop != -1 else 1


def join(x,y):
    """Union interval partitions, preserving gaps, without a length-sized array."""
    i=j=0
    result=[]
    endpoints=sorted({p for line in (x,y) for a,b,_ in line for p in (a,b)})
    for l,r in zip(endpoints,endpoints[1:]):
        while i<len(x) and x[i][1]<=l: i+=1
        while j<len(y) and y[j][1]<=l: j+=1
        u=x[i][2] if i<len(x) and x[i][0]<=l else 0
        v=y[j][2] if j<len(y) and y[j][0]<=l else 0
        if u&v: raise ValueError('Overlapping descendants')
        w=u|v
        if not w: continue
        if result and result[-1][1:]==(l,w):
            l=result.pop()[0]
        result.append((l,r,w))
    return tuple(result)


def split(x,p):
    return (tuple((a,min(p,b),w) for a,b,w in x if a<p),
            tuple((max(a,p),b,w) for a,b,w in x if b>p))


def bits(mask):
    while mask:
        bit=mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


@dataclass(frozen=True)
class Material:
    segments: Lineage
    proper: int
    inside: int
    outside: int
    matches: int
    links: int

    @staticmethod
    def build(obs,line):
        proper=inside=outside=matches=0
        for l,r,w in line:
            if w!=obs.full: proper+=r-l
            for j in range(bisect_left(obs.positions,l),bisect_left(obs.positions,r)):
                t=obs.targets[j]
                if w&t: inside |= 1<<j
                if w&~t: outside |= 1<<j
                if w==t: matches |= 1<<j
        return Material(line,proper,inside,outside,matches,line[-1][1]-line[0][0]-1)


@dataclass(frozen=True)
class State:
    obs: Observation
    lineages: Tuple[Lineage,...]
    pending: int

    @classmethod
    def initial(cls,obs):
        return cls(obs,tuple(((0,obs.length,1<<i),) for i in range(obs.n)),(1<<obs.m)-1)

    @cached_property
    def material(self):
        return tuple(Material.build(self.obs,x) for x in self.lineages)

    @cached_property
    def exposure(self):
        return sum(x.proper for x in self.material)

    @cached_property
    def hazard(self):
        n=len(self.lineages)
        return n*(n-1)/2+self.obs.rho*sum(x.links for x in self.material)

    @cached_property
    def rate(self):
        return self.hazard+self.obs.kappa*self.exposure

    @property
    def terminal(self):
        if self.exposure: return False
        if self.pending: raise ValueError('Local ancestry complete with unplaced SNPs')
        return True

    @cached_property
    def eligible(self):
        mask=0
        for x in self.material: mask |= x.matches
        return tuple(bits(mask & self.pending))

    def compatible(self,i,j):
        x,y=self.material[i],self.material[j]
        return not (self.pending & ((x.inside & y.outside)|(y.inside & x.outside)))

    @cached_property
    def menu(self):
        if self.terminal: return ()
        out=[Action('C',i,j) for i,j in combinations(range(len(self.lineages)),2)
             if self.compatible(i,j)]
        if self.obs.rho:
            for i,x in enumerate(self.material):
                first=x.segments[0][0]+1
                k=min(x.links,8)
                for j in range(k):
                    out.append(Action('R',i,first+j*x.links//k,first+(j+1)*x.links//k))
        out.extend(Action('M',i) for i in self.eligible)
        if not out: raise ValueError('Zero support state')
        return tuple(out)

    @cached_property
    def _indices(self):
        return {a:i for i,a in enumerate(self.menu)}

    def drop_candidates(self):
        """Release reproducible transient caches without changing the state."""
        self.__dict__.pop('_indices',None)
        self.__dict__.pop('menu',None)

    def index(self,a):
        if a.kind=='R' and a.stop==-1 and 0<=a.i<len(self.lineages):
            if not isinstance(a.j,int): raise ValueError('Link must be an integer')
            x=self.material[a.i]
            first=x.segments[0][0]+1
            if not first<=a.j<first+x.links: raise ValueError('Link outside span')
            k=min(x.links,8)
            t=((a.j-first+1)*k-1)//x.links
            a=Action('R',a.i,first+t*x.links//k,first+(t+1)*x.links//k)
        if a not in self._indices: raise ValueError(f'Unsupported action {a}')
        return self._indices[a]

    def rate_of(self,a):
        return 1. if a.kind=='C' else self.obs.rho if a.kind=='R' else self.obs.kappa

    def log_weight(self,a):
        """Integrated mass of one specified jump, never a sum over a bin."""
        self.index(a)
        return math.log(self.rate_of(a))-math.log(self.rate)

    def step(self,a):
        self.index(a)
        x=self.lineages
        i,j=a.i,a.j
        if a.kind=='M':
            new=State(self.obs,x,self.pending^(1<<i))
            object.__setattr__(new,'material',self.material)
            return new
        if a.kind=='C':
            extra=(join(x[i],x[j]),)
            kept=self.material[:i]+self.material[i+1:j]+self.material[j+1:]
        else:
            if a.stop!=-1 and a.size!=1: raise ValueError('Select a link within the bin')
            extra=split(x[i],j)
            kept=self.material[:i]+self.material[i+1:]
        new=State(self.obs,tuple(t.segments for t in kept)+extra,self.pending)
        object.__setattr__(new,'material',kept+tuple(Material.build(self.obs,v) for v in extra))
        return new
