"""Run matched inference at both checkpoints. Optionally overlap sampling with training."""
from pathlib import Path
import os,sys,subprocess,time,argparse,json,fcntl

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
PLAN=json.loads((ROOT/'protocol.json').read_text())
FITS=[OUT/'train'/str(s)/a for s in PLAN["seeds"] for a in PLAN["arms"]]


def ready(step, wait):
    while True:
        if any((d/'failure.json').exists() for d in FITS):
            raise RuntimeError("A training process failed")
        if all((d/f"step{step:06d}.pt").exists() and (step==5000 or (d/'sources.json').exists()) for d in FITS):
            return
        if not wait or ((OUT/'train.log').exists() and 'Traceback' in (OUT/'train.log').read_text()):
            raise ValueError("Missing training outputs")
        time.sleep(5)


def launch(stage,script,*args):
    with (OUT/f"{stage}_{script}.log").open("a") as stream:
        return subprocess.Popen([sys.executable,'-B','-u',script+'.py',*args],stdout=stream,stderr=subprocess.STDOUT,
                                cwd=ROOT,env=dict(os.environ,ARGFLOW_STAGE=stage))


def sample(stage,workers,limit=20):
    print(time.ctime(),'Starting',stage,'evaluation with',workers,'workers up to',limit,'banks per model',flush=True)
    child=launch(stage,'sample','--workers',str(workers),'--limit',str(limit))
    if child.wait()!=0: raise RuntimeError("Sampler failed for "+stage)


def run(workers,wait):
    ready(5000,wait)
    scorers={}
    try:
        scorers['mid']=launch('mid','bio_scale','--workers','2','--wait')
        if wait and not all((d/'sources.json').exists() for d in FITS):
            sample('mid',min(workers,4),4)
        ready(10000,wait)
        scorers['final']=launch('final','bio_scale','--workers','2','--wait')
        for stage in ['final','mid']:
            sample(stage,workers)
            if scorers[stage].wait()!=0: raise RuntimeError("Scorer failed for "+stage)
            print(time.ctime(),stage,'sampling and scoring complete',flush=True)
    finally:
        for p in scorers.values():
            if p.poll() is None: p.terminate()
    print(time.ctime(),"All evaluations complete",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--wait',action='store_true')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT/'evaluate.lock').open('a') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.workers,args.wait)
