"""Chapter 11 study. Default to reviewing the archived calculations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import json
from math import fsum
from pathlib import Path

from step_01_plan import plan, ARMS, SEEDS, B, D, E, H, T, C, LR, ALPHA, GAMMA
from step_02_data import save_data, split
from step_04_run import train, sweep
from step_06_report import endpoints, quotas
from engine import Rates
from study_sources import sources

HERE = Path(__file__).resolve().parent
REF = HERE.parents[1]/"reference/ch11"


def write(path,obj):
    with path.open("x") as f:
        json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")


def stream(path,rows):
    with path.open("x") as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")


def worker(job):
    seed,a,output,backend,rates = job
    if backend=="scalar":
        from engine import Scalar as Model
    else:
        from torch_engine import Torch as Model
    model = Model(a,seed,rates)
    training,valid = split()
    records,probes = train(model,seed,a,training,valid)
    for r in probes:
        r.update(arm=a.name,seed=seed)
    extra = sweep(model,seed,a,valid) if a.name=="bias" else []
    w,b = model.state()
    state = dict(step=48,seed=seed,arm=asdict(a),weights=w,bias=b)
    dest = output/"states"/f"{seed}_{a.name}.json.gz"
    with dest.open("xb") as f:
        buf = json.dumps(state,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
        f.write(gzip.compress(buf,compresslevel=5,mtime=0))
    return records,probes,extra


def run(output,backend="scalar",jobs=1,*,alpha=ALPHA,gamma=GAMMA):
    rates = Rates(alpha,gamma)
    if backend not in ("scalar", "torch") or jobs < 1:
        raise ValueError("Check backend and worker count")
    work = [(s,a,output,backend,rates) for s,a in plan()]
    if len({(s,a.name) for s,a,*_ in work}) != len(work):
        raise ValueError("Duplicate study run")
    output.mkdir(exist_ok=False,parents=True)
    (output/"states").mkdir()
    save_data(output)
    plan_record = dict(version="C026",backend=backend,alphabet="Chapter 2",
                       seeds=list(SEEDS),arms=[asdict(a) for a in ARMS],
                       batch=B,width=D,hidden=H,context=T,experts=E,quota=C,
                       layers=2,heads=2,epochs=4,updates=48,eval_every=12,
                       learning_rate=LR,optimizer="SGD",gamma=rates.gamma,alpha=rates.alpha,
                       effective_rates={a.name:asdict(rates.effective(a)) for a in ARMS},
                       order_seeds=list(range(101,105)),initialization="seed/name/rows/cols",
                       sources=sources(output))
    write(output/"manifest.json",plan_record)
    if jobs==1:
        result = list(map(worker,work))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            result = list(pool.map(worker,work))
    for index,name in enumerate(("runs","probes","capacity")):
        stream(output/(name+".jsonl"),[row for entry in result for row in entry[index]])


def summarize(folder):
    runs = [json.loads(s) for s in (folder/"runs.jsonl").read_text().splitlines()]
    sweep = [json.loads(s) for s in (folder/"capacity.jsonl").read_text().splitlines()]
    quotas(runs,sweep)
    print("Arm      validation mean     min          max")
    for a in ARMS:
        values = [r["lm"] for r in endpoints(runs,a.name).values()]
        print(f"{a.name:7}  {fsum(values)/len(values):.5e}  {min(values):.5e}  {max(values):.5e}")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--backend",choices=("scalar","torch"),default="scalar")
    p.add_argument("--jobs",type=int,default=1)
    p.add_argument("--alpha",type=float,default=ALPHA)
    p.add_argument("--gamma",type=float,default=GAMMA)
    args = p.parse_args()
    if not args.output and (args.backend!="scalar" or (args.alpha,args.gamma)!=(ALPHA,GAMMA)):
        p.error("Supply a new output folder for a new run")
    if args.jobs<=0:
        p.error("Use a positive worker count")
    if args.output:
        run(args.output,args.backend,args.jobs,alpha=args.alpha,gamma=args.gamma)
    summarize(args.output or REF)
