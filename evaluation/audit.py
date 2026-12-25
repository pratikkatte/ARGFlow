"""Independent density reconstruction from local branch ages on simulated histories."""
import json,math
from pathlib import Path
from simulation.hudson import initial,advance
from likelihood.history import timed_joint
from environment import read_data


def visible_density(obs,events):
    # This path never reads mutation assignments or the online merger routine.
    lines=initial(obs.n,obs.length)
    age=logprior=0.
    merges=[]
    for e in events:
        k=len(lines)
        spans=sum(x[-1][1]-x[0][0]-1 for x in lines)
        age+=e['dt']
        logprior-=(k*(k-1)/2+obs.rho*spans)*e['dt']
        if e['kind']=='R': logprior+=math.log(obs.rho)
        advance(lines,e['kind'],e['i'],e['j'],age,merges)
    # Each binary coalescence removes one proper branch, the local root two.
    area=math.fsum((b-a)*t*(1+int(p|q==obs.full)) for a,b,p,q,t in merges)
    ll=-obs.kappa*area
    for position,carrier in zip(obs.positions,obs.targets):
        birth=0.
        for a,b,p,q,t in merges:
            if a<=position<b:
                if p|q==carrier: birth=t
                if p==carrier or q==carrier:
                    ll+=math.log(obs.kappa)+math.log(t-birth)
                    break
        else: raise ArithmeticError('Missing observed clade')
    return ll+logprior


def audit(level):
    directory=Path(f'data/{level}')
    rows=[]
    for split in ('train','valid','test'):
        truth={r['name']:r['events'] for r in map(json.loads,(directory/'truth'/f'{split}.jsonl').read_text().splitlines())}
        for obs in read_data(directory/f'{split}.jsonl'):
            events=truth[obs.name]
            a=visible_density(obs,events)
            b=timed_joint(obs,events)[0]
            if abs(a-b)>1e-8: raise AssertionError((obs.name,a,b))
            rows.append(dict(name=obs.name,physical=len(events),mutations=obs.m,
                             independent=a,online=b,absolute_error=abs(a-b)))
    return rows

if __name__=='__main__':
    rows=[r for i in range(3,10) for r in audit(f'S{i}')]
    print(len(rows),max(r['absolute_error'] for r in rows))
    Path('results/likelihood_audit.json').write_text(json.dumps(rows,indent=2))
