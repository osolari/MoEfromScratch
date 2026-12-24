"""Draw the noun-initial distributions, swap matrices and call comparison from saved records."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from plot_ch05 import GREY, INK, RED, plt, write


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def nouns(source, output):
    data = read(source/'nouns.csv')
    if len({(r['seed'],r['fold'],r['arm'],r['sentence']) for r in data}) != len(data) or len(data) != 3840:
        raise ValueError("noun coverage")
    fig, axes = plt.subplots(1, 2, figsize=(8.4,3.4))
    fig.subplots_adjust(left=.088, right=.975, top=.80, bottom=.24, wspace=.24)
    for ax, metric, title in zip(axes, ('support_nll','conditional_nll'),
             ('Assigning mass to the four legal initials','Choosing the correct legal initial'), strict=True):
        for name, color, style in [('Dense',GREY,':'),('Shared',INK,'-'),('Aux','#474747','--'),
                                   ('Both','#777777','-.'),('Bias',RED,'-')]:
            vals = sorted(float(r[metric]) for r in data if r['arm']==name.lower())
            if len(vals) != 768 or min(vals)<0 or not np.all(np.isfinite(vals)):
                raise ValueError("invalid initial scores")
            ax.step(vals,np.arange(1,len(vals)+1)/len(vals),color=color,ls=style,lw=1.1,
                    where='post',label=name)
        ax.set_title(title,fontsize=10,weight='bold',loc='left',pad=11)
        ax.set_xlabel('Loss in nats')
        ax.grid(axis='y',lw=.45,ls=':',color='#bbbbbb')
        ax.set_ylim(-.01,1.04)
    axes[0].set_ylabel('Fraction at or below this loss')
    axes[1].axvline(np.log(4),color=INK,ls=':',lw=.8)
    axes[1].text(np.log(4)+.04,.96,'log 4',fontsize=8,va='top')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False)
    write(fig,output/'nouns.pdf')


def matrices(source, output):
    rows = read(source/'pairs.csv')
    fig, axes = plt.subplots(2,2,figsize=(7.3,6.3))
    fig.subplots_adjust(left=.085,right=.97,top=.93,bottom=.11,wspace=.25,hspace=.36)
    vmax = max(abs(float(x["mean"])) for x in rows)
    for ax, (arm, cap) in zip(axes.flat,[('shared',6),('bias',6),('shared',12),('bias',12)],strict=True):
        matrix = np.zeros((4,4))
        pairs=set()
        for row in rows:
            if row["arm"] == arm and int(row["cap"]) == cap:
                i, j = int(row['first']),int(row['second'])
                if (i,j) in pairs or not 0<=i<j<4:
                    raise ValueError("duplicate pair")
                pairs.add((i,j))
                matrix[i,j]=matrix[j,i]=float(row["mean"])
        if len(pairs)!=6 or not np.isfinite(matrix).all():
            raise ValueError("missing contrast")
        ax.set_title(f"{arm.title()}  /  quota {cap}",fontsize=10,loc='left',weight='bold',pad=10)
        ax.imshow(np.abs(matrix),vmin=0,vmax=vmax,cmap='Greys',aspect='auto',interpolation='nearest')
        for i,j in np.ndindex(4,4):
            val=matrix[i,j]
            ax.text(j,i,f"{1000*val:+.2f}" if i!=j else "0",ha='center',va='center',
                    color='white' if abs(val)/vmax>.55 else INK,fontsize=10)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.tick_params(length=0,pad=5)
        ax.spines[:].set_visible(False)
    fig.text(.5,.029,"Change in thousandths of a nat per target. Row and column give the exchanged expert IDs.",
             ha='center',fontsize=9)
    write(fig,output/'swaps.pdf')


def calls(source, output):
    with gzip.open(source/'calls.jsonl.gz') as f:
        data = list(map(json.loads,f))
    samples = [case for case in data if case['batch']==16 and case['length']==4]
    if len(samples)!=5 or len(data)!=30:
        raise ValueError("missing greedy calls")
    dist = Counter(c for case in samples for c in case['classification'])
    with (output/'completions.csv').open("w", newline="") as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['seed','prompt','generated','classification'])
        for case in samples:
            for x,y,c in zip(case['prompts'],case['texts'],case['classification'],strict=True):
                w.writerow([case['seed'],x,y,c])
    with (output/'traffic.csv').open('w',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(['seed','batch','length','scope','local_A','positions','requests','accepted',
                    'macs','rows_A','rows_B','roundtrip_bytes','coalesced_bytes'])
        for case in data:
            for key in ('frontier','cache','replay'):
                s=case[key] if key=='frontier' else case[key]['full']
                for p in s['placement']:
                    w.writerow([case[k] for k in ('seed','batch','length')]+[key,str(p['local'])]+
                               [s[k] for k in ('positions','requests','accepted','macs')]+
                               p['work']+[p['bytes'],p['combined_bytes']])
    fig,ax=plt.subplots(figsize=(7.35,2.8))
    fig.subplots_adjust(left=.195,right=.93,bottom=.22,top=.77)
    seq=next(c for c in samples if c['seed']==17)
    for j,volume in enumerate([seq['replay']['full'],seq['cache']['full'],seq['frontier']]):
        x=volume['placement'][0]
        for dy,kind,col,lab in [(.16,'bytes',INK,'Separate trips'),(-.16,'combined_bytes',RED,'Coalesced trips')]:
            ax.barh(j+dy,x[kind],color=col,height=.25,label=lab if j==0 else None)
            ax.text(x[kind]+520,j+dy,f"{x[kind]:,}",va='center',fontsize=8)
    ax.set_yticks(range(3),["Replay, full call","Cache, full call","Frontier only"])
    ax.set_xlabel("Simulated vector payload in bytes")
    ax.set_xlim(0,47000)
    ax.legend(loc='upper right',frameon=False,ncol=2,bbox_to_anchor=(1.08,1.30))
    ax.tick_params(axis='y',length=0)
    write(fig,output/'calls.pdf')
    print(dict(dist))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args=p.parse_args()
    for tag, fn in [('A',nouns),('C',matrices),('inference',calls)]:
        out=args.dest/tag
        out.mkdir(exist_ok=True,parents=True)
        fn(args.source/tag,out)
