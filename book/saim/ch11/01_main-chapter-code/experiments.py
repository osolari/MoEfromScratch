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
from engine import BASE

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
    seed,a,output,backend = job
    if backend=="scalar":
        from engine import Scalar as Model
    else:
        from torch_engine import Torch as Model
    model = Model(a,seed)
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


def run(output,backend="scalar",jobs=1):
    output.mkdir(exist_ok=False,parents=True)
    (output/"states").mkdir()
    save_data(output)
    plan_record = dict(version="C026",backend=backend,alphabet="Chapter 2",
                       seeds=list(SEEDS),arms=[asdict(a) for a in ARMS],
                       batch=B,width=D,hidden=H,context=T,experts=E,quota=C,
                       layers=2,heads=2,epochs=4,updates=48,eval_every=12,
                       learning_rate=LR,optimizer="SGD",gamma=GAMMA,alpha=ALPHA,
                       order_seeds=list(range(101,105)),initialization="seed/name/rows/cols",
                       sources="C026 ch11 plus ch10/01_main-chapter-code. See FILE_MANIFEST.csv.")
    write(output/"manifest.json",plan_record)
    work = [(s,a,output,backend) for s,a in plan()]
    if jobs==1:
        result = list(map(worker,work))
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            result = list(pool.map(worker,work))
    for index,name in enumerate(("runs","probes","capacity")):
        stream(output/(name+".jsonl"),[row for entry in result for row in entry[index]])


def summarize(folder):
    runs = [json.loads(s) for s in (folder/"runs.jsonl").read_text().splitlines()]
    print("Arm      validation mean     min          max")
    for a in ARMS:
        values = [r["lm"] for r in runs if r["step"]==48 and r["arm"]==a.name
                  and r["split"]=="valid"]
        assert len(values)==len(SEEDS)
        print(f"{a.name:7}  {fsum(values)/len(values):.5e}  {min(values):.5e}  {max(values):.5e}")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path)
    p.add_argument("--backend",choices=("scalar","torch"),default="scalar")
    p.add_argument("--jobs",type=int,default=1)
    args = p.parse_args()
    if not args.output and args.backend!="scalar":
        p.error("Supply a new output folder for the PyTorch run")
    if args.jobs<=0:
        p.error("Use a positive worker count")
    if args.output:
        run(args.output,args.backend,args.jobs)
    summarize(args.output or REF)
