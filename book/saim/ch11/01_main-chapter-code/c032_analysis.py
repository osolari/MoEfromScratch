"""Summarize saved C032 A and C records. The replication unit is a seed."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
import shutil

import numpy as np
from c032_folds import ALL_SEEDS, TREATMENTS, dataset, counts, digest, require, rows, write
from c032_swaps import PAIRS, VERBS


def export(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def interval(values):
    require(len(values) == 12 and np.isfinite(values).all(), "seed coverage")
    rng = Random(301)
    boot = [sum(rng.choices(values, k=12))/12 for _ in range(10000)]
    return dict(mean=mean(values), sd=stdev(values), interval=np.quantile(boot,[.025,.975]).tolist(),
                negative=sum(x < 0 for x in values), positive=sum(x > 0 for x in values),
                seeds=values)


def paired(data):
    require(set(data) == {(s,f) for s in ALL_SEEDS for f in range(4)}, "pairing")
    seed = [mean(data[s,f] for f in range(4)) for s in ALL_SEEDS]
    return dict(**interval(seed), folds=[mean(data[s,f] for s in ALL_SEEDS) for f in range(4)])


def study_a(source, target):
    data = rows(source)
    meta = json.loads((source/'splits.json').read_text())
    base, nouns, effects, per_seed, totals = [], [], [], [], []
    panel = {}
    for r in data:
        f, s, name = r['fold'], r['seed'], r['arm']
        ev = r["events"]
        require([(x['step'],x['split']) for x in ev] ==
                [(0,'valid')]+[pair for k in range(4) for pair in
                   ([(12*k+j,'train') for j in range(12)]+[(12*k+12,'valid')])], 'curve keys')
        for cap, row in r['scores'].items():
            values = {k: mean(row[k]) for k in ('noun_mass','support_nll','conditional_nll')}
            require(abs(values['support_nll']+values['conditional_nll']-row['by_position'][8]) < 1e-12,
                    "noun decomposition")
            require(abs(mean(row["by_position"])-row['nll']) < 1e-12, "target denominator")
            if name != 'dense':
                require(sum(row['counts']) == 384 and row['drop']==row['rejected']/384, 'drop')
                values.update(drop=row['drop'], lost=row['lost'])
            panel[s,f,name,int(cap)] = dict(nll=row['nll'],**values)
            if cap=='6':
                for idx in range(16):
                    nouns.append(dict(seed=s,fold=f,arm=name,sentence=idx,
                            target_id=meta[str(f)]['valid'][idx][9],
                            **{k:row[k][idx] for k in ('noun_mass','support_nll','conditional_nll')}))
    for fold in range(4):
        tr, va = dataset(fold)
        for order in range(3):
            c = counts(tr, va, order)
            require(c==meta[str(fold)]['counts'][order], "count control")
            base.append(dict(fold=fold,order=order,nll=c["nll"],noun_mass=mean(c['noun_mass']),
                    support_nll=mean(c['support_nll']),conditional_nll=mean(c['conditional_nll'])))
    for name in TREATMENTS:
        for cap in ([6] if name == 'dense' else [3,6,9,12]):
            vals=[panel[s,f,name,cap] for s in ALL_SEEDS for f in range(4)]
            totals.append(dict(arm=name,cap=cap,**{k:mean(x[k] for x in vals) if k in vals[0] else ''
                for k in ('nll','drop','lost','noun_mass','support_nll','conditional_nll')}))
    for first, second in [('bias','shared'), ('both','aux'), ('aux','shared'), ('both','bias')]:
        for cap in [3,6,9,12]:
            for metric in ('nll','drop','lost','noun_mass','support_nll','conditional_nll'):
                diffs={(s,f):panel[s,f,first,cap][metric]-panel[s,f,second,cap][metric]
                       for s in ALL_SEEDS for f in range(4)}
                summary=paired(diffs)
                key=dict(treatment=first,reference=second,cap=cap,metric=metric)
                effects.append(dict(**key, mean=summary['mean'], sd=summary['sd'],
                                    lo=summary['interval'][0], hi=summary['interval'][1],
                                    **{f'fold{j}':v for j,v in enumerate(summary['folds'])}))
                for s,d in zip(ALL_SEEDS,summary['seeds'],strict=True):
                    per_seed.append(dict(**key,seed=s,difference=d))
    export(target/'seed_effects.csv',per_seed)
    export(target/'paired.csv',effects)
    export(target/'counts.csv',base)
    export(target/'levels.csv',totals)
    export(target/'nouns.csv',nouns)
    verify=[r["reference_max_error"] for r in data if r["reference_max_error"] is not None]
    require(len(verify)==20 and len(nouns)==3840, 'original reference')
    primary={k:paired({(s,f):panel[s,f,'bias',6][k]-panel[s,f,'shared',6][k]
                       for s in ALL_SEEDS for f in range(4)}) for k in panel[17,0,'shared',6]}
    write(target/'summary.json',dict(primary=primary,seed_order=ALL_SEEDS,verified=len(verify),
          reference_max_error=max(verify),fits=len(data),terminal_records=len(panel),targets=240*2304))
    print('A',primary['nll'],primary['drop'])


def study_c(source, target, a):
    info = json.loads((source/'manifest.json').read_text())
    path=source/'interventions.jsonl.gz'
    require(info['output']==digest(path) and info['source']==digest(a/'manifest.json'),'C inputs')
    models={(r['seed'],r['fold'],r['arm']):r for r in rows(a) if r['arm'] in ('bias','shared')}
    data=list(map(json.loads,gzip.open(path)))
    require(len(data)==len(models)==96,"checkpoints")
    strata, demand, pairs, per_seed = [], [], [], []
    group=defaultdict(dict)
    controls=[]
    for record in data:
        s,f,name=record['seed'],record['fold'],record['arm']
        orig=models.pop((s,f,name))
        require(orig['final']==record['checkpoint'],'checkpoint drift')
        require([v['cap'] for v in record['capacities']]==[6,12],"caps")
        for v in record['capacities']:
            c=v['cap']
            require([tuple(d['pair']) for d in v['swaps']]==PAIRS, "swap keys")
            require(abs(v['nll']-orig['scores'][str(c)]['nll'])<1e-10,"A versus C")
            controls.append(v['identity_error'])
            if c==6:
                for verb, counts_ in zip(VERBS,v['demand'],strict=True):
                    for e,n in enumerate(counts_):
                        demand.append(dict(seed=s,fold=f,arm=name,verb=verb,expert=e,
                                requests=n,conditional=n/96,marginal=sum(q[e] for q in v['demand'])/384))
            for d in v['swaps']:
                controls.extend([d['joint_error'],d['copies_error']])
                i,j=d['pair']
                require(abs(np.mean(d['verb_position'])-d['delta'])<1e-12,"group weights")
                group[name,c,i,j][s,f]=d
    summary={}
    for (name,c,i,j), cells in group.items():
        stat=paired({k:d['delta'] for k,d in cells.items()})
        common=dict(arm=name,cap=c,first=i,second=j)
        pairs.append(dict(**common,mean=stat['mean'],sd=stat['sd'],lo=stat['interval'][0],
                  hi=stat['interval'][1],changed=sum(v['changed'] for v in cells.values()),
                  total_vectors=48*192,excluded=sum(v['excluded'] for v in cells.values()),
                  cosine=mean(v['cosine'] for v in cells.values())))
        per_seed.extend(dict(**common,seed=s,delta=z) for s,z in zip(ALL_SEEDS,stat['seeds'],strict=True))
        result=np.mean([v['verb_position'] for v in cells.values()],axis=0)
        for verb,by_pos in zip(VERBS,result,strict=True):
            strata.extend(dict(**common,verb=verb,position=t,delta=x) for t,x in enumerate(by_pos))
    for arm in ('bias','shared'):
        for cap in (6,12):
            summary[f'{arm}_{cap}']=paired({(s,f):mean(group[arm,cap,i,j][s,f]['delta']
                    for i,j in PAIRS) for s in ALL_SEEDS for f in range(4)})
    require(len(pairs)==24 and len(demand)==1536 and len(controls)==2496 and max(controls)<1e-10,
            "negative controls")
    write(target/'summary.json',dict(pooled=summary,seed_order=ALL_SEEDS,
          max_control_error=max(controls),comparisons=len(controls),swaps=96*2*6))
    export(target/'pairs.csv',pairs)
    export(target/'seed_effects.csv',per_seed)
    export(target/'by_verb_and_position.csv',strata)
    export(target/'demand.csv',demand)
    print('C',[(k,v['mean'],v['interval']) for k,v in summary.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('runs', type=Path)
    p.add_argument('report',type=Path)
    args=p.parse_args()
    for tag, files in [('A',['observations.jsonl.gz','splits.json']),('C',['interventions.jsonl.gz'])]:
        src, out=args.runs/tag, args.report/tag
        out.mkdir(parents=True,exist_ok=True)
        for n in files+['manifest.json','replay.json']:
            shutil.copyfile(src/n,out/n)
    study_a(args.runs/'A', args.report/'A')
    study_c(args.runs/'C', args.report/'C', args.runs/'A')
