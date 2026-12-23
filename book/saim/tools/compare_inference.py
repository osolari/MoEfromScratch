"""Compare deterministic data and independently recompute each run's time summaries."""
import argparse
import json
from pathlib import Path
from statistics import median
from compare_study import close, require


def load(folder,name):
    return json.loads((folder/(name+".json")).read_text())


def check(folder):
    data, replay = load(folder,"study"), load(folder,"replay")
    require(len(data["events"])==6 and len(data["placements"])==12,"Coverage")
    require([r["seed"] for r in replay["crosscheck"]]==[17,29,43,61,83],"Seeds")
    for row in replay["crosscheck"]:
        require(row["routes"]==96 and row["logits"]==2784 and 0<=row["max_error"]<1e-12,
                "Prefix replay")
    train=replay["train"]
    require(train["train_steps"]==48 and train["weights_match"] and train["bias_match"],
            "Training replay")
    for i,ev in enumerate(data["events"]):
        require(ev["work"]==[9,1,1,1,12,12][i] and ev["n"]==min(12,9+i),"Window")
        require(len(ev["routes"])==len(ev["logits"])==len(ev["chosen"])==16,"Sequences")
        for r,g,v in zip(ev["routes"],ev["logits"],ev["chosen"],strict=True):
            require(len(g)==29 and g.index(max(g))==v, "Prediction")
            require(len(set(r["ids"]))==len(r["ids"])==len(r["gates"])==2 and
                    set(r["ids"])<=set(range(4)) and min(r["gates"])>0, "Routes")
            close(1.,sum(r["gates"]),"Gates")
            require(set(r["served"])<=set(r["ids"]) and len(r["used"])==4
                    and all(0<=v<=6 for v in r["used"]),"Admission")
    return data,replay


def timings(folder):
    data = load(folder,"timings")
    require(data["warmups"]==2 and data["repeats"]==11,"Timing design")
    require([(r["steps"],r["batch"]) for r in data["cases"]]==
            [(n,b) for n in (4,6) for b in (1,4,16)],"Timing cases")
    for case in data["cases"]:
        rows = case["pairs"]
        require(len(rows)==11 and all(set(r)=={"replay","cache"} and
                all(type(t) is int and t>0 for t in r.values()) for r in rows),"Clock records")
        a,b=[median(r[k] for r in rows) for k in ("replay","cache")]
        ratio=median(r["replay"]/r["cache"] for r in rows)
        close([a/1e6,b/1e6,ratio,case["steps"]*case["batch"]*1e9/b],
              case["summary"],"Summary")
    return data


def compare(ref,trial):
    gap = max(close(x,y) for x,y in zip(check(ref),check(trial),strict=True))
    timings(ref)
    if (trial/"timings.json").exists():
        timings(trial)
    return gap


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("trial",type=Path)
    a=p.parse_args()
    print(f"Deterministic results matched, maximum difference {compare(a.reference,a.trial):.2e}")
    print("Timing summaries checked separately" if (a.trial/"timings.json").exists()
          else "No candidate timing records supplied")
