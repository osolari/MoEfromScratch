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


def check_calls(ref, trial):
    """Recalculate C032 call totals from token-level routes and reference completions."""
    import gzip
    from hashlib import sha256
    from itertools import combinations, product
    from random import Random

    manifest = load(trial, "manifest")
    data = trial/"calls.jsonl.gz"
    require(sha256(data.read_bytes()).hexdigest() == manifest["raw_sha256"], "call digest")
    root = Path(__file__).resolve().parents[1]
    for name, h in manifest['sources'].items():
        require(sha256((root/name).read_bytes()).hexdigest() == h, "stale inference source")
    keys = list(product((17,29,43,61,83),(1,4,16),(4,6)))
    with gzip.open(data) as stream:
        lines = list(stream)
    require(len(lines) == 30 and list(map(tuple,manifest["keys"])) == keys, "call keys")
    index = Random(309).randrange(30)
    replay = load(trial, "replay")
    require(replay['matched'] and tuple(replay['key']) == keys[index] and
            replay['sha256'] == sha256(lines[index].strip()).hexdigest(), "replay")
    archived = {r['seed']:r['texts'] for r in load(ref, "replay")["crosscheck"]}
    abc = " .\nabcdefghijklmnopqrstuvwxyz"
    def corpus(name):
        content = (root/"reference/ch11"/(name+".bin")).read_bytes()
        return [''.join(abc[x] for x in content[i:i+13]) for i in range(0,len(content),13)]
    train, valid = corpus("train"), corpus("valid")

    def check_scope(events, result):
        tokens = sum(len(e["routes"]) for e in events)
        jobs = [(j,i,e) for j,r in enumerate(events) for i,v in enumerate(r["routes"])
                for e in v["served"]]
        cost = 7184*tokens + 64*sum(e['n']*len(e['routes']) for e in events) + 768*len(jobs)
        require((tokens,2*tokens,len(jobs),cost) == tuple(result[k] for k in
                ("positions","requests","accepted","macs")), "call work")
        for pair, p in zip(combinations(range(4),2), result["placement"],strict=True):
            a = sum(e in pair for j,i,e in jobs)
            crossed = [(j,i) for j,i,e in jobs if (i%2==0) != (e in pair)]
            require(tuple(p["local"])==pair and p["work"]==[a,len(jobs)-a] and
                    p["bytes"]==64*len(crossed) and
                    p["combined_bytes"]==64*len(set(crossed)), "remote vectors")

    for key, case in zip(keys,map(json.loads,lines),strict=True):
        seed, b, n = key
        require(key == tuple(case[k] for k in ("seed","batch","length")), "duplicate call")
        expected = [t[:9+n] for t in archived[seed][:b]]
        labels = ["held_out" if s[:13] in valid else "train" if s[:13] in train
                  else "other" for s in expected]
        require(expected==case["texts"] and labels==case["classification"] and
                case["prompts"]==[s[:9] for s in valid[:b]], "altered greedy text")
        for mode in ("cache","replay"):
            events = case[mode]["trace"]
            frontier = []
            pos = 0
            for step in range(n):
                end = min(9+step,12)
                start = 0 if mode=="replay" or step==0 or step>=4 else end-1
                if start==0:
                    used = [[0]*4 for _ in range(b)]
                for t in range(start,end):
                    event = events[pos]
                    require(event["n"]==t+1 and len(event["routes"])==b and
                        event["tokens"]==[abc.index(s[9+step-end+t]) for s in expected], "prefix")
                    for i,r in enumerate(event["routes"]):
                        require(len(set(r["ids"]))==len(r["ids"])==len(r["gates"])==2
                                and min(r["gates"])>0 and abs(sum(r["gates"])-1)<1e-12, "gate")
                        admitted = [e for e in r["ids"] if used[i][e]<6]
                        for e in admitted:
                            used[i][e] += 1
                        require(r["served"]==admitted and used[i]==r["used"], "routing")
                    pos += 1
                frontier.append(event)
            require(pos==len(events), "extra positions")
            check_scope(events,case[mode]["full"])
            check_scope(frontier,case["frontier"])
            if mode=="cache":
                cached=frontier
            else:
                require(cached==frontier,"frontier requests")
    return len(keys)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reference",type=Path)
    p.add_argument("trial",type=Path)
    p.add_argument("--c032",action="store_true",help="Check saved full calls and payloads")
    a=p.parse_args()
    if a.c032:
        print(check_calls(a.reference,a.trial), "paired C032 calls verified")
        raise SystemExit(0)
    print(f"Deterministic results matched, maximum difference {compare(a.reference,a.trial):.2e}")
    print("Timing summaries checked separately" if (a.trial/"timings.json").exists()
          else "No candidate timing records supplied")
