"""Raw-weight analysis using all draws from the final checkpoint of each fit."""
import os
for key in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.spatial.distance import pdist
import biology
from study import PLAN,ROOT,SEEDS,ARMS,STAGES,N,REPS,T,load,sha,folder,save,analysis_sources
from configuration import check_training_sources
from evaluation.run import validate_inputs
from evaluation.uncertainty import UNCERTAINTY_FIELDS, uncertainty_metrics
from importance import normalize
from pareto_tail import pareto_k

EVAL = PLAN["evaluation"]
OBS = ROOT / PLAN["observation"]
TRUTH = ROOT / PLAN["truth"]
PANEL, ACTUAL = validate_inputs(OBS, TRUTH)
GENEALOGY = biology.project(PANEL, ACTUAL["events"])
SITES = len(PANEL["positions"])
PAIRS = np.triu_indices(len(PANEL["genotypes"]), k=1)
DIRECT_FIELDS = ["direct_" + k for k in UNCERTAINTY_FIELDS]


def stats(x):
    w,z=normalize(x)
    squares=np.sum(w*w)
    u=np.sort(w)[::-1]
    return w,dict(n=len(x),log_sum=logsumexp(x),log_sum_sq=logsumexp(2*x),log_z=z,
                  ess=1/squares,ess_frac=1/(len(w)*squares),largest=u[0],
                  top1=u[:math.ceil(.01*len(x))].sum(),top3_sq=(u[:3]**2).sum()/squares,
                  k=pareto_k(x),logw_var=x.var(ddof=1),underflows=int((w==0).sum()))


def check_manifest(d,s,a,rep,spec):
    m=load(d/"banks"/f"bank_{rep:02d}.json")
    raw=d/"banks"/f"bank_{rep:02d}.jsonl.gz"
    top=m["top_draws"]
    batch=EVAL["batch"]
    stride=spec["rescore_batch_stride"]
    regular=batch*math.ceil((N//batch)/stride)
    n_top=math.ceil(N/100)
    if (m["key"]!=[EVAL["master"],s,EVAL["key_step"],rep] or m["key"]!=spec["keys"][rep] or m["seed"]!=s
        or m["device"]!=spec["device"] or m["batch"]!=batch
        or m["rep"]!=rep or m["arm"]!=a or m["checkpoint"]!=spec["checkpoint"]
        or m["checked"]!=N or m["sha256"]!=sha(raw) or m["top_checked"]!=n_top or m["regular_checked"]!=regular
        or m["rescored"]!=regular+sum((i//batch)%stride!=0 for i in top) or m["menu_rows"]<=0
        or m["max_target_error"]>1e-7 or len(top)!=n_top):
        raise ValueError("Invalid bank or proposal audit "+str(raw))
    values,draws=[],[]
    with gzip.open(raw,'rb') as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            if r["draw"]!=i or r["logw"]!=r["log_reward"]-r["log_q"] or r["jumps"]!=len(r["events"])+SITES:
                raise ValueError("Corrupt draw "+str(raw))
            values.append(r["logw"])
            draws.append(biology.project(PANEL, r["events"]))
    x=np.asarray(values)
    if len(x)!=N or np.argsort(-x,kind="stable")[:n_top].tolist()!=top:
        raise ValueError("Incomplete history or top verification set")
    return m,x,draws


def check_recon(d,s,a,stage,rep,m,weights,counts,sources):
    bio=d/"bio"
    b=load(bio/f"bank_{rep:02d}.json")
    tags=dict(seed=s,arm=a,rep=rep,n=N)
    if b["inputs"]!=dict(**tags,bank=m["sha256"],sources=b["inputs"]["sources"]):
        raise ValueError("Reconstruction manifest mismatch")
    recorded=b["inputs"]["sources"]
    for rel in ("config.yaml", "bio_scale.py", os.path.relpath(d/"protocol.json",ROOT)):
        if rel not in recorded:
            raise ValueError("Missing reconstruction source "+rel)
    for rel,digest in recorded.items():
        if (sources.get(rel) or sha(ROOT/rel))!=digest:
            raise ValueError("Reconstruction source changed "+rel)
    if [r["method"] for r in b["rows"]]!=["B","C"]:
        raise ValueError("Missing estimator")
    rows=[]
    for r in b["rows"]:
        if any(r[k]!=v for k,v in tags.items()):
            raise ValueError("Incorrect reconstruction identity")
        code=r["method"]
        file=bio/f"{code}_{rep}_{N}.npz"
        if sha(file)!=b["arrays"][file.name]:
            raise ValueError("Reconstruction array checksum mismatch")
        estimator="direct" if code=="B" else "SNIS"
        w=weights[estimator]
        np.testing.assert_allclose(np.sum(w*counts),r["count_mean"],rtol=1e-10)
        with np.load(file) as z:
            pmf=z["count_pmf"]
            np.testing.assert_allclose(pmf,np.bincount(counts,weights=w,minlength=len(pmf)),atol=1e-11)
            tm=z["tmrca"][PAIRS]
        row=dict(r,arm=a,stage=stage,estimator=estimator)
        row.pop("method")
        rows.append(row)
    # The second estimator is self-normalized importance sampling.
    return rows,pmf,tm


def collect_bank(job, spec, sources, rep):
    """Read and validate the bank once, then score the same draws under both estimators."""
    s,a,stage=job
    d=folder("eval",s,a,stage)
    marker,x,draws=check_manifest(d,s,a,rep,spec)
    counts=np.array([len(draw.breakpoints) for draw in draws])
    snis,summary=stats(x)
    weights={"direct": np.full(N,1./N), "SNIS": snis}
    recon,pmf,tm=check_recon(d,s,a,stage,rep,marker,weights,counts,sources)
    scores=uncertainty_metrics(GENEALOGY,draws,weights)
    for row in recon:
        row.update(scores[row["estimator"]])
    keys=["checked","menu_rows","rescored","top_checked","max_target_error","max_logq_error","sample_seconds","seconds"]
    bank=dict(seed=s,arm=a,stage=stage,device=spec["device"],rep=rep,**summary,**{k:marker[k] for k in keys})
    return x,bank,recon,pmf,tm


def collect(job, pool):
    s,a,stage=job
    d=folder("eval",s,a,stage)
    model=folder("train",s,a,stage)
    spec=load(d/"protocol.json")
    if spec["step"]!=T or spec["stage"]!=stage: raise ValueError("Wrong frozen stage")
    check_training_sources(spec["training_sources"])
    if (spec["seed"]!=s or spec["arm"]!=a or spec["model"]!=load(model/"config.json")
        or spec["device"] not in ("cpu","cuda") or "config.yaml" not in spec["engines"]
        or spec["checkpoint"]!=sha(model/PLAN["paths"]["snapshot"].format(step=T)) or spec["prefixes"]!=[N]
        or spec["cap"]!=EVAL["cap"] or spec["batch"]!=EVAL["batch"] or spec["observation"]!=sha(OBS)
        or spec["rescore_batch_stride"]!=16 or spec["top_count"]!=math.ceil(N/100)
        or spec["truth"]!=sha(TRUTH) or spec["training_sources"]!=load(model/"sources.json")
        or spec["rollout_backend"]!=EVAL["rollout_backend"]
        or spec["keys"]!=[[EVAL["master"],s,EVAL["key_step"],i] for i in range(REPS)]
        or len(list((d/"banks").glob("bank_*.json")))!=REPS or list((d/"failures").glob("*.json"))):
        raise ValueError("Frozen sampler settings changed or missing draws "+str(d))
    sources=analysis_sources(spec)
    all_x,rows,bio,pmfs,times=[],[],[],[],[]
    for x,bank,recon,pmf,tm in pool.map(partial(collect_bank,job,spec,sources),range(REPS)):
        all_x.append(x)
        rows.append(bank)
        bio.extend(recon)
        pmfs.append(pmf)
        times.append(tm)
    _,pooled=stats(np.concatenate(all_x))
    df=pd.DataFrame(rows)
    zs=np.exp(df.log_z-pooled["log_z"])
    np.testing.assert_allclose(zs.mean(),1.,atol=1e-11,rtol=0)
    max_n=max(map(len,pmfs))
    padded=np.array([np.pad(p,(0,max_n-len(p))) for p in pmfs])
    means=pd.DataFrame(bio).groupby("estimator").mean(numeric_only=True)
    weighted=["tmrca_rmse","rf","count_crps","clade_brier",*UNCERTAINTY_FIELDS]
    fit=dict(seed=s,arm=a,stage=stage,device=spec["device"],**pooled,bank_mean=df.ess.mean(),bank_median=df.ess.median(),
             bank_p10=df.ess.quantile(.10),bank_min=df.ess.min(),ess_below_10=int((df.ess<10).sum()),
             max_bank_weight=df.largest.max(),k_over_07=(df.k>.7).sum(),z_cv=zs.std()/zs.mean(),
             log_z_sd=df.log_z.std(),paths_per_s=df.n.sum()/df.sample_seconds.sum(),
             audited_paths_per_s=df.n.sum()/df.seconds.sum(),bank_ess_per_s=df.ess.sum()/df.sample_seconds.sum(),
             tmrca_sd=np.sqrt(np.var(times,axis=0,ddof=1).mean()),
             count_tv=pdist(padded,metric="cityblock").mean()/2,
             **means.loc["SNIS",weighted].to_dict(),
             **{"direct_"+k: means.loc["direct",k] for k in UNCERTAINTY_FIELDS})
    return fit,rows,bio


def arm_means(fits):
    rows=[]
    for (a,stage),g in fits.groupby(["arm","stage"],sort=False):
        means=g[["bank_mean","bank_median","bank_p10","largest","top1","top3_sq","k","logw_var",
                 "z_cv","paths_per_s","audited_paths_per_s","bank_ess_per_s","tmrca_sd","count_tv",
                 "tmrca_rmse","rf","count_crps","clade_brier",*UNCERTAINTY_FIELDS,*DIRECT_FIELDS]].mean()
        rows.append(dict(arm=a,stage=stage,device=g.device.iloc[0],draws_per_fit=N*REPS,
                    gm_ess_frac=np.exp(np.log(g.ess_frac).mean()),avg_ess_frac=g.ess_frac.mean(),
                    worst_bank=g.bank_min.min(),max_bank_weight=g.max_bank_weight.max(),
                    ess_below_10=g.ess_below_10.sum(),k_over_07=g.k_over_07.sum(),**means.to_dict()))
    return pd.DataFrame(rows)


def run():
    jobs=[(s,a,t) for a in ARMS for t in STAGES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=min(REPS,6)) as pool:
        raw=[collect(job,pool) for job in jobs]
    if len({load(folder("train",s,a,t)/"config.json")["device"] for s,a,t in jobs}) != 1:
        raise ValueError("Use one training device type across seeds")
    if len({fit["device"] for fit,_,_ in raw}) != 1:
        raise ValueError("Use one inference device type across seeds")
    fits=save("per_fit",[r[0] for r in raw])
    save("banks",[row for _,b,_ in raw for row in b])
    bio=save("reconstruction",[row for _,_,c in raw for row in c])
    summary=save("biology_summary",bio.drop(columns=["seed","rep","n"]).groupby(["arm","stage","estimator"],sort=False).mean().reset_index())
    group=save("summary",arm_means(fits))
    print(group.drop(columns=[*UNCERTAINTY_FIELDS,*DIRECT_FIELDS]).round(5).to_string(index=False))
    print("\nPairwise TMRCA uncertainty averaged across banks (coverage as a fraction)")
    print(summary[["arm","stage","estimator",*UNCERTAINTY_FIELDS]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
