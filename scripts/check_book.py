"""Check the active LaTeX release against BOOK_PARAMETERS.json. Python stdlib only."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import ast
import csv
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / 'book/saim'
L = A / 'latex_book_skeleton'
S = A / 'section_data'
P = json.loads((L / 'authoring/BOOK_PARAMETERS.json').read_text())


def require(ok, context):
    if not ok:
        raise ValueError(str(context))


def read(p):
    return p.read_text(encoding='utf-8')


def csv_rows(name):
    with (S / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def style_check():
    theme = read(L / 'styles/visual-a.tex')
    for name, value in P['diagram_hex'].items():
        require(r'\definecolor{%s}{HTML}{%s}' % (name, value) in theme, name)
    for name, value in P['diagram_pt'].items():
        rule = theme.split(name + '/.style={', 1)[1].split('\n', 1)[0]
        require(float(re.search(r'line width=([\d.]+)pt', rule)[1]) == value, name)
    for name in ['pub op','pub cell','pub grid']:
        require('fill='+P['node_and_cell_fill'] in theme.split(name+'/.style={')[1].split('\n')[0], name)
    tip = 'Latex[length=%smm,width=%smm]' % tuple(P['arrow_tip_mm'])
    require(tip in theme, tip)
    style = L / 'saim-book.sty'
    require(sha256(style.read_bytes()).hexdigest()==P['template_sha256'], 'renderer changed')
    geo=P['geometry_mm']
    for k in ('inner','outer','top','bottom','marginparwidth','marginparsep'):
        require(k+'='+str(geo[k])+'mm' in read(style), k)
    require([geo['paper'][0]-geo['inner']-geo['outer'],geo['paper'][1]-geo['top']-geo['bottom']]==geo['text'],'area')
    require('a4paper' in read(style) and geo['paper']==[210,297],'paper')
    require(r'\setstretch{'+str(P['stretch'])+'}' in read(style),'stretch')
    main=read(L/'main.tex')
    require('['+str(P['body_pt'])+'pt,oneside,openany]{book}' in main,'class')
    require(P['version'] in read(L/'project.tex') and P['book_title'] in read(L/'project.tex'),'identity')
    ids = [int(n) for n in re.findall(r'\\input\{chapters/ch(\d+)/chapter\}',main.split(r'\ifdefined\MoEFullDraft')[0])]
    require(ids==P['developed_chapters'],'review edition chapters')


def verify_examples():
    cfg={}
    for x in ast.parse(read(A/'ch01/01_main-chapter-code/step_05_config.py')).body:
        if isinstance(x,ast.Assign):
            cfg[x.targets[0].id]={kw.arg:ast.literal_eval(kw.value) for kw in x.value.keywords}
    require(cfg==P['planned_sparse'],'sparse model sizes')
    record=json.loads(read(A/'reference/ch02/metrics.json'))
    for key,value in P['chapter2'].items():
        require(record[key]==value,'dense setting '+key)
    require(record['history'][-1]==P['c014_final'],'recorded final result')
    logs=L/'shared/outputs'
    for r in record['history']:
        t=read(logs/'ch02/step_05_train.log')
        require(f"{r['step']:3d}: train {r['train_nll']:.4e}, valid {r['valid_nll']:.4e}" in t and repr(r['sample']) in t,'history')
    raw=subprocess.check_output([sys.executable,str(A/'tools/window_overlap.py')],text=True)
    require(raw==read(logs/'ch02/window_overlap.log') and str(P['validation_occurrences_in_train_pool'])+'/' in raw,'overlap')
    from reference_transcripts import check_transcripts
    require(check_transcripts()+verify_chapter_three()+verify_chapter_four()+verify_chapter_five()
            +verify_chapter_six()+verify_chapter_seven()+verify_chapter_eight()+verify_chapter_nine()+verify_chapter_ten()+verify_chapter_eleven()+verify_chapter_twelve()
            ==P["counts"]["transcripts"],"transcript count")
    for f in logs.glob("ch*/*.log"):
        text=read(f)
        if f in (logs/'ch06/frozen.log',logs/'ch08/experiments.log',logs/'ch08/exercise_solutions.log'):
            # Seven decimal places distinguish small changes in the mean loss.
            text=re.sub(r"\b\d\.\d{7}e[+-]\d{2}\b","",text)
        require(not re.search(r"\d+\.\d{7,}",text), "excess decimal places "+f.name)
    for ch in (f"ch{n:02d}" for n in P["developed_chapters"]):
        helper=A/ch/"01_main-chapter-code/moefs_display.py"
        require(helper.read_bytes()==(L/"shared/code"/ch/helper.name).read_bytes()
                ==(A/"ch01/01_main-chapter-code/moefs_display.py").read_bytes(),helper)
    setup=read(ROOT/"setup_env.sh")
    require("moefs" in setup and "../../setup_env.sh" in read(A/"setup_env.sh") and "tools/check_environment.py" in setup, "installer")
    # Check all four routed rows from supplied scores, independently of PyTorch.
    src=A/'ch01/01_main-chapter-code'
    def literals(file,fun):
        tree=ast.parse(read(src/file))
        fn=next(n for n in tree.body if getattr(n,'name',None)==fun)
        return next(ast.literal_eval(n) for n in ast.walk(fn) if isinstance(n,ast.List) and len(n.elts)==4)
    rows=literals('step_03_weighted.py','story_inputs')
    scores=literals('step_02_experts.py','example_scores')
    scales=((1,2),(2,1),(3,1),(1,3))
    ids=[]; gates=[]; branch=[]
    for x,s in zip(rows,scores):
        pair=sorted(range(len(s)),key=s.__getitem__,reverse=True)[:2]
        vals=[Fraction(str(s[k])) for k in pair]
        g=[w/sum(vals) for w in vals]
        y=[sum(g[j]*scales[k][d]*int(x[d]) for j,k in enumerate(pair)) for d in range(2)]
        ids.append(pair);gates.append(g);branch.append(y)
    ex=P['chapter1']
    require(ids[0]==ex['first_ids'] and list(map(str,gates[0]))==ex['first_gates'],'routing')
    require(list(map(str,branch[0]))==ex['first_branch'],'first row')
    require([str(v+int(x)) for v,x in zip(branch[0],rows[0])]==ex['first_residual'],'residual')
    # The manuscript gives rounded displays. Check the underlying CPU values
    # at full precision against the exact hand calculation as a separate check.
    log=read(A/'reference/raw/ch01/step_03_weighted.txt').splitlines()
    require(ast.literal_eval(log[0].split(': ',1)[1])==ids,'ids')
    for line,expect in zip(log[1:3],[gates,branch]):
        actual=ast.literal_eval(line.split(': ',1)[1])
        require(len(actual)==len(expect) and all(len(a)==len(b) and all(abs(u-float(v))<1e-12 for u,v in zip(a,b)) for a,b in zip(actual,expect)),line)


def verify_chapter_three():
    """Run the separate scalar checks, compare the readers' literal inputs and the plot."""
    import math
    chapter = A/'ch03/01_main-chapter-code'
    spec = P['chapter3']
    logs = L/'shared/outputs/ch03'
    def matrix(name, method):
        tree = ast.parse(read(chapter/name))
        arg = next(n.args[0] for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and getattr(n.func,'attr',None)==method
                   and n.args and isinstance(n.args[0], ast.List))
        return ast.literal_eval(arg)
    flat = [r for seq in matrix('step_01_experts.py','tensor') for r in seq]
    w = matrix('step_02_router.py','new_tensor')
    require(flat==spec['rows'] and w==spec['router'], 'chapter 3 worked matrices')
    logits=[[sum(x*y for x,y in zip(row,weight)) for weight in w] for row in flat]
    ids=[sorted(range(4),key=lambda e:(-row[e],e))[:2] for row in logits]
    require(ids==spec['ids'] and [sum(e in row for row in ids) for e in range(4)]==spec['calls'],
            'chapter 3 selections')
    scores=[1/(1+math.exp(-v)) for v in logits[0]]
    den=sum(scores[e] for e in ids[0])
    vals=[(e+1)/(1+math.exp(-1)) for e in range(4)]
    f=sum(scores[e]*vals[e] for e in ids[0])/den
    grad=[s*(1-s)*(vals[e]-f)/den if e in ids[0] else 0. for e,s in enumerate(scores)]
    require(abs(f-spec['row0_first']) < 1e-12 and
            max(abs(a-b) for a,b in zip(grad,spec['row0_logit_derivatives']))<1e-12, 'chapter 3 derivative')
    step = spec['router_step']
    new = [x-step['learning_rate']*g for x,g in zip(logits[0],grad)]
    keep = sorted(range(4),key=lambda i:(-new[i],i))[:2]
    raw = [1/(1+math.exp(-new[i])) for i in keep]
    gates = [v/sum(raw) for v in raw]
    require(keep==ids[0]==step['ids'] and len(step['gates'])==2 and
            all(abs(x-y)<1e-12 for x,y in zip(gates,step['gates'])) and
            abs(sum(g*vals[i] for i,g in zip(keep,gates))-step['objective'])<1e-12
            and step['objective']<f, 'router update')
    require(abs(scores[2]**2/den-spec['row2_jump'])<1e-12,'output jump')
    shifted = [1/(1+math.exp(-logits[0][i]-1)) for i in ids[0]]
    require(abs(shifted[0]/sum(shifted)-spec['shifted_gate'])<1e-12,'shifted gate')
    dim = spec['cloned_decoder']
    d,h = dim['model_width'],dim['hidden']
    branch = spec['K']*3*d*h+d*spec['E']
    require(branch==dim['branch_macs'] and
            23456-3*d*h+branch==dim['model_macs_at_T16'], 'decoder MACs')
    pract = ast.parse(read(chapter/'tests/test_practice.py'))
    tests = [n.name for n in pract.body if isinstance(n,ast.FunctionDef)
             and n.name.startswith('test_03_')]
    require([s[:10] for s in tests]==[f'test_03_{i:02d}' for i in range(1,16)],
            'exercise test coverage')
    scalar = chapter/'check_math.py'
    for i in range(1,7):
        result = subprocess.check_output([sys.executable,str(scalar),str(i)],text=True)
        saved = read(logs/f'check_{i}.log')
        if i==5:
            for report in (result, saved):
                require(float(report.splitlines()[1].split()[-1])<1e-9,'central difference')
            require(result.splitlines()[:1]+result.splitlines()[2:]==saved.splitlines()[:1]+saved.splitlines()[2:], 'slope transcript')
        else:
            require(result==saved, f'chapter 3 math log {i}')
    solutions=subprocess.check_output([sys.executable,str(chapter/'exercise_solutions.py')],text=True)
    require(solutions==read(logs/'exercise_solutions.log') and solutions.count(' PASS')==15,'chapter 3 solutions')
    data=list(csv.DictReader((A/'reference/ch03/slope.csv').open()))
    require(len(data)==14, 'step sweep length')
    for i,row in enumerate(data,1):
        h=float(row['h'])
        require(h==10.**(-i) and abs(float(row['analytic'])-grad[0])<1e-12 and
                float(row['error'])==abs(float(row['central'])-float(row['analytic'])),
                'step sweep error')
        require(0.16 < h*float(row['across_tie']) < 0.17, 'tie jump')
    return 7


def verify_chapter_four():
    """Check the six-row probe, synthetic loads and exact occupancy without running a model."""
    from itertools import product
    from math import ceil, exp, factorial, fsum, isclose, prod
    from tempfile import TemporaryDirectory

    code = A/'ch04/01_main-chapter-code'
    ref = A/'reference/ch04'
    logs = L/'shared/outputs/ch04'
    spec = P['chapter4']
    n, e = spec['B']*spec['T'], spec['E']
    require([spec[k] for k in ('B','T','D','H','E','K')]==[1,6,2,2,4,1],
            'chapter 4 dimensions')
    tree = ast.parse(read(code/'step_01_top1.py'))
    probe = next(node for node in tree.body if getattr(node,'name',None)=='probe')
    extra = next(ast.literal_eval(node.args[0]) for node in ast.walk(probe)
                 if isinstance(node,ast.Call) and getattr(node.func,'attr',None)=='new_tensor')
    x = P['chapter3']['rows']+extra[0]
    require(x==spec['rows'] and x[-2:]==[[2,0],[0,2]],'chapter 4 probe rows')
    w = P['chapter3']['router']
    logits = [[sum(u*v for u,v in zip(z,weight,strict=True)) for weight in w] for z in x]
    ids = [max(range(e),key=row.__getitem__) for row in logits]
    require(ids==spec['ids']==[0,1,2,1,0,1], 'chapter 4 winners')
    c = ceil(spec['factor']*n/e)
    a = [ids.count(i) for i in range(e)]
    slots = [ids[:k].count(i) for k,i in enumerate(ids)]
    b = [min(v,c) for v in a]
    lost = [k for k,r in enumerate(slots) if r>=c]
    require(spec['factor']==1 and c==spec['capacity']==2 and a==spec['attempted']
            and b==spec['accepted'] and lost==spec['dropped_rows']==[5],
            'chapter 4 capacity')
    cfg = P['chapter2']['config']
    require(ceil(cfg['context']/e)==spec['decoder_capacity']==4
            and P['chapter2']['valid_windows']*cfg['context']==spec['valid_targets']==10288,
            'chapter 4 decoder evaluation group')

    # Use ratios of exponentials to the chosen logit for the selected probability.
    gates = [1/fsum(exp(v-row[i]) for v in row) for row,i in zip(logits,ids)]
    require(gates[1]<gates[5]<gates[3], 'gate order versus first-come admission')
    def vector(v, places):
        return '['+', '.join(f'{x:.{places}e}' for x in v)+']'
    outputs = [[p*(i+1)*v*v/(1+exp(-v)) for v in z] for z,p,i in zip(x,gates,ids)]
    j = outputs[0][0]
    gradient = [j*((k==0)-gates[0]*exp(v-logits[0][0])) for k,v in enumerate(logits[0])]
    require(vector(gradient,5) in read(logs/'check_1.log'), 'top-1 gradient')
    lines = read(logs/'check_3.log').splitlines()
    require(lines[:n]==[f'Row {k}  expert {i}  {vector(outputs[k],4)}'
                        for k,i in enumerate(ids)], 'top-1 row outputs')

    def run(script, *args):
        return subprocess.check_output([sys.executable,str(code/script),*map(str,args)],text=True)
    with TemporaryDirectory() as temp:
        loads = Path(temp)/'loads.csv'
        occupancy = Path(temp)/'occupancy.csv'
        for step in range(1,7):
            args = ['--csv',loads] if step==5 else []
            result = run('check_math.py',step,*args)
            require(result==read(logs/f'check_{step}.log'),f'chapter 4 math log {step}')
        report = run('occupancy.py','--csv',occupancy)
        require(report==read(logs/'occupancy.log'),'occupancy transcript')
        require(occupancy.read_bytes()==(ref/'occupancy.csv').read_bytes(),'occupancy CSV')
        # Count the orderings of each possible load vector. This is independent
        # of both sequence enumeration and the binomial marginal check.
        hist = Counter()
        for demand in product(range(n+1),repeat=e):
            if sum(demand)==n:
                ways = factorial(n)//prod(factorial(v) for v in demand)
                for cap in range(1,n+1):
                    hist[cap,sum(max(0,v-cap) for v in demand)] += ways
        rows = list(csv.reader(read(occupancy).splitlines()))
        require(rows[0]==['capacity','drops','sequences'] and
                [list(map(int,row)) for row in rows[1:]]==
                [[cap,d,hist[cap,d]] for cap in range(1,n+1) for d in range(n)],
                'occupancy counts')
        expected = {'balanced':[2,2,1,1], 'worked':a, 'skewed':[4,1,1,0],
                    'collapsed':[6,0,0,0]}
        # The synthetic logit is 2 for the assigned expert and 0 elsewhere.
        # Both files must have the same ordered schema, counts and soft mass.
        keys = ['case','expert','attempted','accepted','dropped','mean_probability']
        for path in (loads,ref/'loads.csv'):
            rows = list(csv.reader(read(path).splitlines()))
            require(rows[0]==keys and len(rows)==1+e*len(expected),'load CSV schema')
            for k,row in enumerate(rows[1:]):
                name = list(expected)[k//e]
                i = k%e
                v = expected[name][i]
                mean = (n+v*(exp(2)-1))/(n*(exp(2)+e-1))
                require(len(row)==len(keys) and row[:5]==list(map(str,
                        (name,i,v,min(v,c),max(0,v-c)))),'load CSV counts')
                require(isclose(float(row[5]),mean,rel_tol=0,abs_tol=1e-14),'load CSV mean')
    practice = ast.parse(read(code/'tests/test_practice.py'))
    test_ids = [node.name[:10] for node in practice.body if isinstance(node,ast.FunctionDef)
                and node.name.startswith('test_04_')]
    require(test_ids==[f'test_04_{i:02d}' for i in range(1,16)], 'top-1 exercise test coverage')
    solutions = run('exercise_solutions.py')
    require(solutions==read(logs/'exercise_solutions.log') and
            re.findall(r'^4\.(\d+): \w+ PASS$',solutions,re.M)==[str(i) for i in range(1,16)],
            'chapter 4 solutions')
    return 8


def verify_chapter_five():
    """Verify the two-path examples, their numeric records and their independent checks."""
    from itertools import permutations
    from math import exp, fsum, isclose, log
    from random import Random
    from tempfile import TemporaryDirectory

    code = A/'ch05/01_main-chapter-code'
    ref = A/'reference/ch05'
    logs = L/'shared/outputs/ch05'
    spec = P['chapter5']
    scores = spec['scores_hundredths']
    pair_ids = spec['ids']

    # Check the actual input literals in the PyTorch reader and the scalar program.
    tree = ast.parse(read(code/'step_01_paths.py'))
    example = next(n for n in tree.body if getattr(n,'name',None)=='example')
    tensors = {n.func.attr:ast.literal_eval(n.args[0]) for n in ast.walk(example)
               if isinstance(n,ast.Call) and getattr(n.func,'attr',None) in ('tensor','new_tensor')}
    require(tensors['tensor']==[P['chapter3']['rows']], 'chapter 5 input rows')
    require(tensors['new_tensor']==[[v/100 for v in row] for row in scores], 'chapter 5 affinity rows')
    literals = {n.targets[0].id:[list(row) for row in ast.literal_eval(n.value)]
                for n in ast.parse(read(code/'check_math.py')).body
                if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
                and n.targets[0].id in ('X','W','A','PAIRS')}
    require(literals==dict(X=P['chapter3']['rows'],W=P['chapter3']['router'],
                           A=scores,PAIRS=pair_ids), 'chapter 5 arithmetic inputs')
    require(pair_ids==[[1,3],[0,2],[1,2],[1,3]] and len(scores)==4 and
            all(len(row)==4 and all(type(v) is int and v>=0 for v in row)
                for row in scores),'chapter 5 dimensions and IDs')

    def close(actual,expected):
        return isclose(actual,expected,rel_tol=1e-13,abs_tol=1e-15)

    def stats(rows,k,c):
        """Truncate each expert's ordered bucket. Recover tokens from the surviving pairs."""
        n = len(rows)
        ids = [sorted(range(4),key=lambda e:(-row[e],e))[:k] for row in rows]
        gates = [{e:Fraction(row[e],sum(row[i] for i in pair)) for e in pair}
                 for row,pair in zip(rows,ids,strict=True)]
        buckets = [[r for r,selected in enumerate(ids) if e in selected] for e in range(4)]
        loads = list(map(len,buckets))
        accepted = [(r,e) for e,bucket in enumerate(buckets) for r in bucket[:c]]
        by_row = Counter(r for r,_ in accepted)
        kept = sum(gates[r][e] for r,e in accepted)
        freqs = [a/(n*k) for a in loads if a]
        return dict(k=k,c=c,loads=loads,dropped=n*k-len(accepted),
                    partial=sum(v<k for v in by_row.values()),empty=n-len(by_row),
                    entropy=-fsum(p*log(p) for p in freqs),lost=float(1-kept/n),
                    peak=float(sum(max(row.values()) for row in gates)/n))

    require([sorted(range(4),key=row.__getitem__,reverse=True)[:2] for row in scores]
            ==pair_ids, 'chapter 5 ranked pairs')
    # Separate the supplied affinities of Sections 5.1-5.4 from the learned
    # projection interface of Section 5.6. The same row uses different experts.
    def display(values,places):
        return '['+', '.join(f'{v:.{places}e}' for v in values)+']'

    u = 1/(1+exp(-1))
    first = pair_ids[0]
    weights = [scores[0][e]/sum(scores[0][i] for i in first) for e in first]
    y = u*fsum((e+1)*a for e,a in zip(first,weights))
    require('First feature: '+f'{y:.5e}' in read(logs/'check_2.log'), 'chapter 5 weighted output')
    keep = [e for e in pair_ids[3] if sum(e in pair for pair in pair_ids[:3])<2]
    scale = sum(scores[3][e]*(e+1) for e in keep)/sum(scores[3][e] for e in pair_ids[3])
    row = display([scale*(1-u),scale*u],4)
    require(keep==[3] and 'Capacity 2 paths [2, 2, 2, 1] last row '+row in read(logs/'check_3.log'),
            'chapter 5 partial output')
    logits = [row[0] for row in P['chapter3']['router']]
    ids = sorted(range(4),key=logits.__getitem__,reverse=True)[:2]
    values = [1/(1+exp(-logits[e])) for e in ids]
    gates = [v/sum(values) for v in values]
    res = [u*fsum((e+1)*gate for e,gate in zip(ids,gates)),0.]
    require(f'Row 0 {ids} {display(gates,5)} {display(res,5)}' in read(logs/'check_6.log'),
            'chapter 5 projected output')

    rng = Random(17)
    sampled = [[rng.randint(1,99) for _ in range(4)] for _ in range(16)]
    expected = {name:[stats(rows,k,c) for k in (1,2) for c in (len(rows)//4,len(rows)//2)]
                for name,rows in [('worked',scores),('sampled',sampled)]}
    require(expected['worked'][-1]['lost']==0.175, 'chapter 5 retained gate convention')

    def run(name,*args):
        return subprocess.check_output([sys.executable,str(code/name),*map(str,args)],text=True)

    with TemporaryDirectory() as temp:
        out = Path(temp)/'experiments'
        comparison = Path(temp)/'comparison.json'
        for i in range(1,7):
            args = ['--json',comparison] if i==4 else []
            require(run('check_math.py',i,*args)==read(logs/f'check_{i}.log'),
                    f'chapter 5 math log {i}')
        require(run('experiments.py','--output',out)==read(logs/'experiments.log'),
                'chapter 5 experiment transcript')
        for path in (ref/'comparison.json',comparison):
            data = json.loads(read(path))
            require(data.keys()==expected.keys(),'chapter 5 comparison groups')
            for name,records in expected.items():
                require(len(data[name])==len(records),'chapter 5 comparison length')
                for record,row in zip(data[name],records,strict=True):
                    require(record.keys()==row.keys() and all(
                        close(record[k],v) if isinstance(v,float) else record[k]==v
                        for k,v in row.items()),'chapter 5 comparison measurements')

        # Reconstruct the permutations from their input labels, including leading zeros.
        orders = [(c,order) for c in (1,2) for order in permutations(range(4))]
        require([sum(c==limit for c,_ in orders) for limit in (1,2)]==spec['order_counts'],
                'chapter 5 order counts')
        for folder in (ref,out):
            records = list(csv.reader(read(folder/'orders.csv').splitlines()))
            require(records[0]=='c order dropped partial empty lost'.split() and
                    len(records)==len(orders)+1,'chapter 5 orders schema')
            for row,(c,order) in zip(records[1:],orders,strict=True):
                s = stats([scores[i] for i in order],2,c)
                require(len(row)==6 and row[:2]==[str(c),''.join(map(str,order))] and
                        list(map(int,row[2:5]))==[s['dropped'],s['partial'],s['empty']] and
                        close(float(row[5]),s['lost']), 'chapter 5 order outcomes')

            # With x=exp(t), the first gate equals (x+e)/(2x+1+e).
            # This derivative avoids subtracting nearly equal sigmoid values.
            records = list(csv.reader(read(folder/'shift.csv').splitlines()))
            require(records[0]=='t sigmoid_gate softmax_gate slope'.split() and
                    len(records)==98,'chapter 5 shift schema')
            for i,row in enumerate(records[1:],-48):
                x,e = exp(i/4),exp(1)
                d = 2*x+1+e
                values = (i/4,(x+e)/d,e/(1+e),x*(1-e)/d**2)
                require(len(row)==4 and all(close(float(a),b)
                        for a,b in zip(row,values,strict=True)), 'chapter 5 shift values')

    cfg = P['chapter2']['config']
    targets = P['chapter2']['valid_windows']*cfg['context']
    require(targets==spec['targets']==10288 and
            f'Targets {targets} requests {2*targets}' in read(logs/'check_6.log'),
            'chapter 5 target count')
    practice = ast.parse(read(code/'tests/test_practice.py'))
    tests = [n.name[:10] for n in practice.body if isinstance(n,ast.FunctionDef)
             and n.name.startswith('test_05_')]
    require(tests==[f'test_05_{i:02d}' for i in range(1,16)], 'top-2 exercise test coverage')
    solutions = run('exercise_solutions.py')
    require(solutions==read(logs/'exercise_solutions.log') and
            re.findall(r'^5\.(\d+): \w+ PASS$',solutions,re.M)==[str(i) for i in range(1,16)],
            'chapter 5 solutions')
    return 8


def verify_chapter_six():
    """Check the packed layout, the scalar experiments and the saved decoder audit."""
    from itertools import combinations, product
    from math import exp, fsum, isfinite
    from tempfile import TemporaryDirectory

    code = A/'ch06/01_main-chapter-code'
    ref = A/'reference/ch06'
    logs = L/'shared/outputs/ch06'
    spec = P['chapter6']
    require([spec[k] for k in ('B','T','D','H','E','K')]==[2,3,4,4,4,2],
            'chapter 6 dimensions')
    ids = spec['ids']
    gates = spec['gates_hundredths']
    tree = ast.parse(read(code/'step_01_requests.py'))
    fn = next(n for n in tree.body if getattr(n,'name',None)=='example')
    tensors = {n.targets[0].id:ast.literal_eval(n.value.args[0])
               for n in fn.body if isinstance(n,ast.Assign) and n.targets[0].id in ('ids','w')}
    require(tensors['ids']==ids==[[1,3],[0,2],[1,2],[1,3],[1,0],[3,2]],
            'chapter 6 request IDs')
    require(tensors['w']==[[x/100 for x in row] for row in gates] and
            gates==[[80,20],[60,40],[51,49],[70,30],[90,10],[60,40]],
            'chapter 6 request gates')
    literals = {n.targets[0].id:ast.literal_eval(n.value)
                for n in ast.parse(read(code/'check_math.py')).body if isinstance(n,ast.Assign)
                and n.targets[0].id in ('IDS','W')}
    require(list(map(list,literals['IDS']))==ids and
            literals['W']==[a/100 for row in gates for a in row], 'chapter 6 scalar inputs')

    # Build buckets directly, without sorting, to check stable request IDs and ranks.
    groups = [4*(n//3)+e for n,pair in enumerate(ids) for e in pair]
    buckets = [[r for r,g in enumerate(groups) if g==i] for i in range(8)]
    order = [r for bucket in buckets for r in bucket]
    keep = [bucket[0] for bucket in buckets]
    ranks = [rank for bucket in buckets for rank in range(len(bucket))]
    require(spec['stable_order']==order and spec['kept_at_one']==keep, 'chapter 6 stable order')
    require(read(logs/'check_2.log').splitlines()==[
        f'Order {order}', f'Counts {list(map(len,buckets))}', f'Ranks {ranks}',
        f'Inverse {[order.index(i) for i in range(12)]}'], 'chapter 6 permutation transcript')
    require(read(logs/'check_3.log').startswith(
        f'Requests {keep}\nSlots {list(range(8))}\nPaths {[sum(r//2==i for r in keep) for i in range(6)]}\n'),
        'chapter 6 packed addresses')
    # Independent feature 1 outputs for all six rows at both capacities.
    expected = []
    for c in (1,2):
        selected = {r for bucket in buckets for r in bucket[:c]}
        feature = [sum(gates[n][j]*(e+1) for j,e in enumerate(pair) if 2*n+j in selected)
                   / (100*(1+exp(-1))) for n,pair in enumerate(ids)]
        expected.append(f'c {c} feature 1')
        for b in range(2):
            values = ', '.join(f'{v:.5e}' for v in feature[3*b:3*b+3])
            expected.append(f'window {b} [{values}]')
        expected.append(f'Row 4 {[i in selected for i in (8,9)]} {feature[4]:.5e}')
    require(read(logs/'check_4.log').splitlines()==expected, 'chapter 6 weighted returns')
    slope = fsum((17+d)/24*x*x/(1+exp(-x)) for d,x in enumerate([5,1,0,-1]))
    require(f'dL/dw[4,1] {slope:.5e}' in read(logs/'check_5.log'), 'chapter 6 gate derivative')

    def run(script,*args):
        return subprocess.check_output([sys.executable,str(code/script),*map(str,args)],text=True)

    for i in range(1,7):
        require(run('check_math.py',i)==read(logs/f'check_{i}.log'), f'chapter 6 math log {i}')
    with TemporaryDirectory() as folder:
        path = Path(folder)/'scans'
        require(run('experiments.py','--output',path)==read(logs/'experiments.log'),
                'chapter 6 experiment transcript')
        for name in ('slots.csv','windows.csv'):
            require((ref/name).read_bytes()==(path/name).read_bytes(),'chapter 6 data '+name)
    loads = spec['loads_twelve']
    require(loads==[10,6,5,3], 'chapter 6 demand')
    rows = list(csv.reader(read(ref/'slots.csv').splitlines()))
    slots = []
    for c in range(1,13):
        failed = sum(max(a-c,0) for a in loads)
        busy = 24-failed
        slots.append([c,busy,failed,4*c-busy,48*busy,48*4*c])
    require(rows[0]=='c admitted rejected unused useful_macs padded_macs'.split()
            and [list(map(int,r)) for r in rows[1:]]==slots, 'chapter 6 work sweep')

    # At c=1, window two loses a path at expert e iff it requests e and
    # window one has already claimed both places in the pooled c=2 bank.
    demands = Counter(tuple(sum(e in pair for pair in choices) for e in range(4))
                      for choices in product(combinations(range(4),2),repeat=3))
    hist = Counter()
    for left,a in demands.items():
        for right,b in demands.items():
            local = sum(v>0 for v in (*left,*right))
            total = sum(min(2,x+y) for x,y in zip(left,right))
            lost = sum(x>=2 and y>0 for x,y in zip(left,right))
            hist[total-local,lost] += a*b
    rows = list(csv.reader(read(ref/'windows.csv').splitlines()))
    require(rows[0]==['gain','displaced','cases'] and [list(map(int,r)) for r in rows[1:]]==
            [[g,d,count] for (g,d),count in sorted(hist.items())], 'chapter 6 window counts')
    require(sum(hist.values())==spec['paired_windows']==46656 and
            sum(v for (g,d),v in hist.items() if not g and d)==spec['same_total_changed_mask']==28302,
            'chapter 6 displaced paths')

    # The separate full checkpoint evaluation has its own program and logs.
    # Reconstruct the printed results and check all denominators from the saved CSV.
    cfg, audit = P['chapter2']['config'], spec['decoder']
    n = P['chapter2']['valid_windows']*cfg['context']
    require(audit['window']==cfg['context']==16 and audit['targets']==n==10288 and
            audit['logits']==n*cfg['vocab']==298352 and audit['capacities']==[16,8,4]
            and audit['atol']==1e-10 and audit['nll_atol']==1e-9, 'chapter 6 evaluation settings')
    expected = [f'Windows {n//16} targets {n} logits {n*cfg["vocab"]}']
    for c in audit['capacities']:
        slots = (n//16)*4*c
        macs = slots*3*cfg['width']*cfg['hidden']
        expected.append(f'c {c} slots {slots} expert MACs {macs}')
    require(read(logs/'check_6.log').splitlines()==expected, 'chapter 6 decoder dimensions')
    rows = list(csv.DictReader(read(ref/'decoder.csv').splitlines()))
    require([r['case'] for r in rows]==['dense']+list(map(str,range(1,17))) and
            list(rows[0])=='case targets dropped partial empty lost nll packed_max_error'.split(),
            'chapter 6 decoder cases')
    summary = ['case  dropped  partial  empty  lost_mass   nll']
    losses = []
    for c,r in enumerate(rows):
        d,p,b = (int(r[key]) for key in ('dropped','partial','empty'))
        mass,loss = float(r['lost']),float(r['nll'])
        losses.append(loss)
        require(int(r['targets'])==n and min(d,p,b)>=0 and d==p+2*b and p+b<=n and
                b/n<=mass<=(b+p)/n and isfinite(loss) and loss>=0, 'chapter 6 decoder counts')
        if c>1:
            require(all(float(rows[c-1][k])>=float(r[k]) for k in ('dropped','empty','lost')),
                    'chapter 6 capacity monotonicity')
        if c in (0,4,8,16):
            summary.append(f'{r["case"]} {d} {p} {b} {mass:.4e} {loss:.7e}')
        if c in audit['capacities']:
            err = float(r['packed_max_error'])
            require(0<=err<=audit['atol'], 'chapter 6 frozen logit error')
            summary.append(f'Max logit difference {err:.2e}')
        else:
            require(r['packed_max_error']=='','chapter 6 unexpected logit result')
    require(read(logs/'frozen.log').splitlines()==summary, 'chapter 6 frozen transcript')
    require(abs(losses[0]-P['c014_final']['valid_nll'])<1e-7 and
            losses[14]<losses[16]==losses[0]<losses[15] and int(rows[16]['dropped'])==0,
            'chapter 6 frozen loss controls')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_06_')]
    require(tests==[f'test_06_{i:02d}' for i in range(1,16)], 'chapter 6 exercise test coverage')
    solutions = run('exercise_solutions.py')
    require(solutions==read(logs/'exercise_solutions.log') and
            re.findall(r'^6\.(\d+) \w+ PASS$',solutions,re.M)==[str(i) for i in range(1,16)],
            'chapter 6 solutions')
    return 9


def verify_chapter_seven():
    """Check the short examples and all saved states without retraining the router."""
    import runpy
    from math import exp, fsum, isfinite

    code = A/'ch07/01_main-chapter-code'
    ref = A/'reference/ch07'
    logs = L/'shared/outputs/ch07'
    scalar = A/'tools/audit_training.py'
    arms = {'task':(0.,0.), 'balance':(.1,0.), 'both':(.1,.01)}
    scales = (.5,1.,1.5,2.)
    indices = list(range(0,88,11))
    spec = P['chapter7']
    require([spec[k] for k in ('E','K','B','T','capacity','steps','lr')]==[4,2,8,16,8,20,.1]
            and spec['scales']==list(scales) and spec['indices']==indices
            and spec['runs']=={k:list(v) for k,v in arms.items()}, 'chapter 7 settings')
    files = sorted(code.glob('step_*.py'))
    require(len(files)==6 and sum(len(read(f).splitlines()) for f in files)==370
            and len(csv_rows('ch07_listing_index.csv'))==29, 'chapter 7 reader coverage')
    sources = [scalar]+files
    trees = [ast.parse(read(f)) for f in sources]

    def constant(step, name):
        values = [n.value for n in trees[step].body if isinstance(n,ast.Assign)
                  and getattr(n.targets[0],'id',None)==name]
        require(len(values)==1,'chapter 7 constant '+name)
        return ast.literal_eval(values[0])

    def function(step, name):
        matches = [n for n in trees[step].body if isinstance(n,ast.FunctionDef) and n.name==name]
        require(len(matches)==1,'chapter 7 function '+name)
        return matches[0]

    def expressions(step, name, fragments, context):
        # Compare parsed expressions, independent of line wrapping and whitespace.
        nodes = {ast.dump(n) for n in ast.walk(function(step,name)) if isinstance(n,ast.expr)}
        for expression in fragments:
            require(ast.dump(ast.parse(expression,mode='eval').body) in nodes,
                    'chapter 7 '+context+' '+expression)

    require(constant(0,'ARMS')==constant(6,'RUNS')==arms and constant(0,'SCALES')==scales,
            'chapter 7 matched runs')
    expressions(1,'example',['torch.tensor([4,2,1,1],dtype=torch.float64).log()',
                            'row.roll(i)','row.repeat(4,1)'],'router fixture')
    expressions(1,'summarize',['demand(ids,experts).tolist()','(~keep).sum().item()'],'count before capacity')
    expressions(2,'check_logits',['logits.float()'],'low precision promotion')
    expressions(2,'shares',['check_logits(logits)','counts.to(logits)/ids.numel()','logits.softmax(dim=1)',
                            'f.detach()','p.mean(dim=0)'],'auxiliary shares')
    expressions(2,'auxiliary',['logits.size(1)*f.dot(mass)'],'auxiliary normalization')
    expressions(3,'batches',['[11*i for i in range(8)]','documents(seed=17)',
                             'windows(train,16)[indices]','windows(valid,16)[indices]'],'fixed panels')
    expressions(3,'build',['converted(load_dense(),c=8)','model.requires_grad_(False)',
                            repr(scales),'expert.down.weight.mul_(scale)',
                            'layer.router.proj.weight.requires_grad_()'],'frozen copies')
    expressions(3,'capture',['proj.register_forward_hook(save)','routes.append',
                             'model(x)','raw.append(output)'],'projection hook')
    cleanup = [ast.unparse(n) for block in ast.walk(function(3,'capture')) if isinstance(block,ast.Try)
               for n in block.finalbody]
    require('handle.remove()' in cleanup and 'branch.record = None' in cleanup,'chapter 7 hook cleanup')
    expressions(3,'forward',['rows[:,1:].reshape(-1)','F.cross_entropy(predictions.flatten(0,1),targets)',
                              'auxiliary(logits,ids)','lm+coefficient(alpha)*aux'],'training objective')
    expressions(4,'z_loss',['check_logits(logits)','torch.logsumexp(logits,dim=1)','h.square().mean()'],'z reduction')
    expressions(4,'objective',['before+coefficient(beta)*z'],'z coefficient')
    expressions(5,'optimizer',['torch.optim.SGD([weight],lr=.1)'],'router optimizer')
    expressions(5,'snapshot',['torch.special.entr(p).sum(dim=1).mean()','logits.abs().max().item()'],
                'router diagnostics')
    expressions(5,'update',['opt.zero_grad(set_to_none=True)','result["total_loss"].backward()',
                             'opt.step()'],'training update')
    expressions(6,'compare',['objective(model,train,alpha,beta)','objective(model,valid,alpha,beta)',
                              'torch.no_grad()','update(batch,opt)'],'training split')
    expressions(0,'evaluate',['local[e] < capacity','m/(2*n)','4*sumprod(fractions,prob)',
                              'fsum(squares)/n','lm+alpha*aux+beta*z'],'scalar calculation')
    require(ast.literal_eval(function(0,'evaluate').args.defaults[-1])==8 and
            [ast.literal_eval(v) for v in function(0,'walk').args.defaults]==[20,.1] and
            ast.literal_eval(function(6,'compare').args.defaults[-1])==20,'chapter 7 update settings')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_07_')]
    require(tests==[f'test_07_{i:02d}' for i in range(1,16)], 'chapter 7 exercise test coverage')

    # Read every record, checking integer denominators, physical bounds, finite
    # values, objective decomposition, matched starts and all 126 unique keys.
    comparator = runpy.run_path(str(A/'tools/compare_training.py'))
    require(comparator['ARMS']==arms,'chapter 7 comparison settings')
    history = comparator['load'](ref/'training.csv')
    require(len(history)==126,'chapter 7 training record count')
    fields = 'run step split lm aux z total peak empty dropped entropy max_abs m0 m1 m2 m3'.split()
    require(list(constant(6,'FIELDS'))==fields==comparator['FIELDS'],'chapter 7 training header')
    expected = ['Run      split  step  LM          peak     dropped  z']
    for (run,step,split),r in history.items():
        if step==20 or (not step and run=='task'):
            expected.append(f"{run:<8} {split:5} {step:4}  {r['lm']:.5e} "
                            f"{r['peak']:.3e}  {r['dropped']:3}    {r['z']:.4e}")
    report = read(logs/'training.log').splitlines()
    require(report[:-1]==expected,'chapter 7 training transcript')
    tail = re.fullmatch(r'Coordinates 128  max absolute error (\d\.\d{2}e[+-]\d{2})',report[-1])
    require(tail and 0<=float(tail[1])<1e-8,'chapter 7 gradient check')
    task, both = [history[run,20,'valid'] for run in ('task','both')]
    delta, drops = both['lm']-task['lm'], both['dropped']-task['dropped']
    require(delta>0 and drops==-2 and read(logs/'check_6.log').splitlines()==[
        'Records 126 targets per panel 128','Combined minus task at state 20 on validation',
        f'LM {delta:.6e} drops {drops}'], 'chapter 7 paired outcomes')

    # The same shift d multiplies every exponential by exp(d). For the top pair
    # the sigmoid gate is (4+exp(d))/(6+2*exp(d)), whereas p and A stay fixed.
    rows = list(csv.reader(read(ref/'shift.csv').splitlines()))
    require(len(rows)==66 and rows[0]==['shift','p0','gate0','aux','z'],'chapter 7 shift grid')
    for i,row in enumerate(rows[1:]):
        d = (i-32)/8
        truth = [d,.5,(4+exp(d))/(6+2*exp(d)),1.5,d*d]
        require(len(row)==5 and all(abs(float(v)-a)<1e-12 for v,a in zip(row,truth)),
                'chapter 7 shift values')

    # Recover the two changes in mean loss from individual targets. The first
    # difference freezes decisions, the second exchanges them at the new logits.
    rows = list(csv.DictReader(read(ref/'switch.csv').splitlines()))
    require(len(rows)==128 and list(rows[0])=='window position ids_changed served_changed fixed actual'.split(),
            'chapter 7 switch grid')
    for n,row in enumerate(rows):
        b,t = divmod(n,16)
        require([row[k] for k in ('window','position','ids_changed','served_changed')]==
                list(map(str,(b,t,int(n==20),int(n in (20,28))))),'chapter 7 switch positions')
        fixed,actual = float(row['fixed']), float(row['actual'])
        require(all(isfinite(v) and v>=0 for v in [fixed,actual]) and
                round(actual-fixed,5)=={20:.00046,28:.03706}.get(n,0) and
                (actual==fixed)==(n not in (20,28)), 'chapter 7 switch differences')
    fixed,actual = [fsum(float(r[k]) for r in rows)/128 for k in ('fixed','actual')]
    old,new = [history['balance',s,'train'] for s in (10,11)]
    before = old['lm']
    require(abs(new['lm']-actual)<1e-13 and [old['dropped'],new['dropped']]==[33,32]
            and [new[f'm{e}']-old[f'm{e}'] for e in range(4)]==[1,-1,0,0],
            'chapter 7 switch denominators')
    require(read(logs/'experiments.log').splitlines()==[
        'Step 10 to 11, balance run, training batch','Changed ID rows 1','Changed served sets 2',
        f'Fixed decisions   {fixed-before:+.5e}', f'New decisions     {actual-fixed:+.5e}',
        f'Total LM change   {actual-before:+.5e}'], 'chapter 7 switch transcript')

    # Verify the scalar diagnostics for the hand examples and the first SGD step.
    # The separate training run and the 128-coordinate difference check are
    # recorded by tools/audit_training.py --check, not rerun on every book edit.
    p = [Fraction(v,8) for v in (4,2,1,1)]
    f = [Fraction(v,8) for v in (4,4,0,0)]
    dot = sum(x*y for x,y in zip(f,p))
    grad = ', '.join(f'{float(y*(x-dot)):.5e}' for x,y in zip(f,p))
    require(read(logs/'check_2.log').splitlines()[-1]==f'First row [{grad}]',
            'chapter 7 auxiliary derivative')
    def run(file,*args):
        return subprocess.check_output([sys.executable,str(code/file),*map(str,args)],text=True)
    for i in (1,2,4,3,5):
        require(run('check_math.py',i)==read(logs/f'check_{i}.log'),f'chapter 7 math log {i}')
    solutions = run('exercise_solutions.py')
    require(solutions==read(logs/'exercise_solutions.log') and
            re.findall(r'^7\.(\d+) \w+ PASS$',solutions,re.M)==[str(i) for i in range(1,16)],
            'chapter 7 solutions')
    return 9


def reader_checks(chapter, code, line_count, listing_count):
    """Verify each listing range and provide a source-expression check for the chapter."""
    files = sorted(code.glob('step_*.py'))
    index = csv_rows(f'ch{chapter:02d}_listing_index.csv')
    require(len(files)==6 and sum(len(read(f).splitlines()) for f in files)==line_count
            and len(index)==len({r['wrapper'] for r in index})==listing_count, f'chapter {chapter} reader coverage')
    trees = {}
    for i,f in enumerate(files,1):
        lines = [n for r in index if r['source']==f.name and r['section']==f'{chapter}.{i}'
                 for n in range(int(r['firstline']),int(r['lastline'])+1)]
        require(lines==list(range(1,len(read(f).splitlines())+1)), f'chapter {chapter} section ranges '+f.name)
        trees[i] = ast.parse(read(f))

    # Match the relevant operations without depending on indentation or line wrapping.
    def check(step, name, expressions, context):
        block = trees[step]
        for component in name.split('.') if name else ():
            matches = [n for n in block.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                       and n.name==component]
            require(len(matches)==1,f'chapter {chapter} source object '+component)
            block = matches[0]
        nodes = {ast.dump(n) for n in ast.walk(block)}
        for fragment in expressions:
            statement = ast.parse(fragment).body[0]
            item = statement.value if isinstance(statement,ast.Expr) else statement
            require(ast.dump(item) in nodes, f'chapter {chapter} '+context+' '+fragment)
    return check


def verify_chapter_eight():
    """Recreate the split decoder measurements, selection controls and all eight transcripts."""
    import runpy
    import tempfile
    from math import fsum, isfinite
    from random import Random

    code = A/'ch08/01_main-chapter-code'
    ref = A/'reference/ch08'
    logs = L/'shared/outputs/ch08'
    cfg = P['chapter8']
    attrs = ['D','E','K','Hr','M','Hs']
    require([cfg[k] for k in attrs]==[32,4,2,16,1,32]
            and [cfg[k] for k in ('B','T','capacity','routed_down_scale','seed','shuffles')]==[8,16,16,2,23,999]
            and cfg['indices']==list(range(0,88,11)) and cfg['slices']==[0,32,48,64]
            and cfg['copies']==[[0,1],[2,3]] and cfg['grid']==[-1,1,.125], 'chapter 8 settings')
    check = reader_checks(8,code,382,34)
    check(1,'SharedExpertMLP.forward',['return sum(expert(z) for expert in self.experts)'],'shared sum')
    check(1,'fixture',['shared.experts[0].set_example(0)',
                       'torch.tensor([[[1.,0.],[0.,1.],[1.,1.]]],dtype=torch.float64)'],'shared fixture')
    dims = ['d_model','n_routed_experts','routed_experts_per_token','routed_expert_hidden_dim',
            'n_shared_experts','shared_expert_hidden_dim']
    for name in ['SMOKE','DEFAULT','FINE']:
        values = [cfg[k] for k in attrs] if name=='FINE' else [P['planned_sparse'][name][k] for k in dims]
        check(2,'',[f'{name} = Spec{tuple(values)}'],'configuration')
    check(2,'budget',['shared=3*cfg.d*cfg.m*cfg.s','one=3*cfg.d*cfg.h',
                      'stored=shared+cfg.e*one','active=shared+cfg.k*one',
                      'return stored, active, cfg.d*cfg.e'],'parameter counts')
    check(2,'copy_slice',['stop=start+target.up.out_features','cut=slice(start,stop)',
                          'target.gate.weight.copy_(source.gate.weight[cut])',
                          'target.up.weight.copy_(source.up.weight[cut])',
                          'target.down.weight.copy_(scale*source.down.weight[:,cut])'],'channel slicing')
    check(3,'choose',['score=logits.sigmoid()','rank=score+bias',
                      'ids=rank.argsort(dim=1,descending=True,stable=True)[:,:k]',
                      'selected=score.gather(1,ids)','total=selected.sum(1,keepdim=True)',
                      'return ids, selected/total','chosen=logits[small].gather(1,ids[small])',
                      'logs=torch.nn.functional.logsigmoid(chosen)',
                      'gates[small]=logs.softmax(dim=1)'],'unbiased gates')
    check(3,'MiniDeepSeekMoELayer.__init__',['self.register_buffer("bias",torch.zeros(cfg.e))',
                                             'self.bank=ExpertBank(cfg)'],'fixed bias')
    check(3,'MiniDeepSeekMoELayer.parts',['ids,gates=choose(logits,self.bias,self.cfg.k)',
                                        'routed,keep=dispatch(z,self.bank,ids,gates,c)',
                                        'return Parts(self.shared(z),routed,ids,gates,keep)'],'two paths')
    check(3,'MiniDeepSeekMoELayer.forward',['return p.shared+p.routed'],'branch output')
    check(4,'branches',['s=shared if use_shared else torch.zeros_like(shared)',
                        'r=routed if use_routed else torch.zeros_like(routed)','return s+r'],'ablations')
    check(5,'categories',['tokens.new_tensor([3,7,11,17,23])',
                          'label.masked_fill(tokens==0,0).flatten()'],'input categories')
    check(5,'usage',['groups=labels.repeat_interleave(k)','keys=groups*experts+flat',
                     'shares=counts/totals.clamp_min(1)','distance=(shares-marginal).abs().sum(dim=1)/2',
                     'tv=(totals.flatten()*distance).sum()/(n*k)'],'assignment denominators')
    check(6,'validation',['documents(seed=17)','windows(valid,16)[0:78:11]'],'validation panel')
    check(6,'convert',['MiniDeepSeekMoELayer(FINE,c=16)','copy_slice(layer.shared.experts[0],source,0)',
                       'group=e//2','start=32+16*(1-group if swap else group)',
                       'copy_slice(expert,source,start,scale=2.)','w.zero_()',
                       'w[0,0],w[1,0]=1,-1','w[2,1],w[3,1]=1,-1',
                       'model.requires_grad_(False).eval()'],'decoder split')
    check(6,'study',['targets=rows[:,1:].reshape(-1)','assert p.keep.all()',
                     'assert ((ids<2).sum(1)==1).all()','model.head(model.norm(u+f))',
                     'half=torch.full_like(w,.5)','dispatch(z,layer.bank,ids,half,16)',
                     'assert_close(equal,f,atol=1e-10,rtol=0)',
                     'assert_close(head(equal),baseline,atol=1e-10,rtol=0)',
                     'convert(dense,swap=True)','assert torch.equal(q.ids,ids) and torch.equal(q.gates,w)',
                     'return categories(x),ids,w,values'],'fixed routes')
    check(6,'save',['divmod(i,16)','w[i,0].item()'],'first gate')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_08_')]
    require(tests==[f'test_08_{i:02d}' for i in range(1,16)], 'chapter 8 exercise test coverage')

    # Each recorded target must have one choice in each routed family. Reconstruct the
    # leave-one-window-out comparison from the 16-target sums, independently of the plot.
    comparator = runpy.run_path(str(A/'tools/compare_split.py'))
    data = comparator['load'](ref/'decoder.csv')
    names = 'baseline equal both shared routed neither swapped'.split()
    require(len(data)==128 and comparator['FIELDS']==
            'window position category first second gate'.split()+names,'chapter 8 decoder fields')
    means = {name:fsum(r[name] for r in data)/128 for name in names}
    require([f'{means[k]:.7e}' for k in names]==[
        '2.8125444e-01','2.8125444e-01','2.8250239e-01','3.0870227e-01',
        '3.2231398e-01','4.5135127e-01','2.8039632e-01'],'chapter 8 decoder means')
    by_window = [fsum(r['both']-r['swapped'] for r in data[16*i:16*i+16]) for i in range(8)]
    total = fsum(by_window)
    omitted = [(total-v)/112 for v in by_window]
    require(f'{total/128:+.6e}'=='+2.106069e-03' and f'{omitted[6]:+.6e}'=='-6.040505e-04'
            and [i for i,v in enumerate(omitted) if v<0]==[6]
            and abs(comparator['effect'](data)-total/128)<1e-13
            and all(abs(local-by_window[i]/16)<1e-13 and abs(rest-omitted[i])<1e-13
                    for i,(local,rest) in enumerate(comparator['influence'](data))),
            'chapter 8 window omission')

    # Figure 8.21 separates the largest prediction change from its window.
    delta = [r['both']-r['swapped'] for r in data]
    j = max(range(len(delta)),key=delta.__getitem__)
    require(divmod(j,16)==(6,12) and f'{(total-delta[j])/127:+.6e}'=='+2.434714e-04'
            and f'{100*delta[j]/total:.1f}'=='88.5','chapter 8 single omission')
    diagram = read(L/'figures/ch08/fig-window-deletion.tex')
    sums = (total-by_window[6], by_window[6]-delta[j], delta[j], total, total-delta[j])
    require(all(f'${amount:+.5f}$' in diagram for amount in sums)
            and all(f'${n}$' in diagram for n in (128,127,112)),'chapter 8 omission diagram')

    def series(path, header, grid):
        rows = list(csv.reader(read(path).splitlines()))
        require(len(rows)==len(grid)+1 and rows[0]==header and
                all(len(row)==2 and float(row[0])==x and isfinite(float(row[1]))
                    for row,x in zip(rows[1:],grid)), 'chapter 8 grid '+path.name)
        return [float(row[1]) for row in rows[1:]]

    sweep = series(ref/'sweep.csv',['t','nll'],[i/8 for i in range(-8,9)])
    require(all(abs(sweep[i]-means[k])<1e-13 for i,k in [(0,'swapped'),(8,'equal'),(16,'both')])
            and all(b>a for a,b in zip(sweep,sweep[1:])), 'chapter 8 sweep controls')

    # Count each request in its token group. Each shuffle acts on the original labels
    # within one window, leaving the two selected IDs together at their original row.
    controls = series(ref/'shuffle.csv',['index','tv'],range(1000))
    labels = [r['category'] for r in data]
    marginal = Counter(r[key] for r in data for key in ('first','second'))
    rng = Random(23)
    for i,value in enumerate(controls):
        groups = labels.copy()
        if i:
            for lo in range(0,128,16):
                local = labels[lo:lo+16]
                rng.shuffle(local)
                groups[lo:lo+16] = local
        counts = [[0]*4 for _ in range(3)]
        for c,row in zip(groups,data):
            counts[c][row['first']] += 1
            counts[c][row['second']] += 1
        if i==0:
            observed = counts
            require(counts==[[1,26,2,25],[17,22,34,5],[23,39,41,21]],'chapter 8 request categories')
        tv = fsum(sum(row)/256 * .5 * fsum(abs(count/sum(row)-marginal[e]/256)
                                           for e,count in enumerate(row)) for row in counts)
        require(abs(tv-value)<1e-13,'chapter 8 shuffled distance '+str(i))
    require(max(controls[1:])<controls[0] and f'{controls[0]:.6e}'=='1.710205e-01'
            and f'{sorted(controls[1:])[499]:.6e}'=='4.565430e-02','chapter 8 shuffle comparison')

    trace = read(logs/'experiments.log').splitlines()
    require(trace[1:8]==[f'{key:9} {means[key]:.7e}' for key in names]
            and trace[8:]==[f'Requests {observed}',f'TV {controls[0]:.6e}  shuffled median {sorted(controls[1:])[499]:.6e}',
                           'At least observed 0 of 999'],'chapter 8 study transcript')
    solutions = read(logs/'exercise_solutions.log')
    require(solutions.splitlines()[-3:]==[
        f"Mean of the two losses {(means['both']+means['swapped'])/2:.7e}",
        f'Without window 6 {omitted[6]:+.6e}','15 solutions checked'],'chapter 8 solutions')
    def run(script,*args):
        return subprocess.check_output([sys.executable,str(code/script),*map(str,args)],text=True)
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)/'study'
        replay = run('experiments.py','--output',output).splitlines()
        require(replay[1:]==trace[1:] and all(line.startswith('Reconstruction max error ') and
                0<=float(line.split()[-1])<1e-12 for line in (trace[0],replay[0])),
                'chapter 8 repeated study')
        require(comparator['compare'](ref/'decoder.csv',output/'decoder.csv')<1e-12,
                'chapter 8 repeated decoder')
        again = series(output/'sweep.csv',['t','nll'],[i/8 for i in range(-8,9)])
        require(max(abs(a-b) for a,b in zip(sweep,again))<1e-12,'chapter 8 repeated sweep')
        require(controls==series(output/'shuffle.csv',['index','tv'],range(1000)),
                'chapter 8 repeated shuffles')
    independent = json.loads(run('tests/check_explicit_bank.py'))
    require(independent['counts']==observed and independent['targets']==128 and independent['requests']==256
            and list(independent['largest_loss_errors'])==names and max(
                independent['largest_gate_error'],independent['largest_reconstruction_error'],
                independent['largest_midpoint_error'],*independent['largest_loss_errors'].values())<1e-10,
            'chapter 8 explicit expert bank')
    for i in range(1,7):
        require(run('check_math.py',i)==read(logs/f'check_{i}.log'),f'chapter 8 math log {i}')
    require(run('exercise_solutions.py')==solutions,'chapter 8 solution transcript')
    return 8


def verify_chapter_nine():
    """Recompute the gate sweep, matched training histories and saved-state checks."""
    import runpy
    import tempfile
    from math import isfinite

    code = A/'ch09/01_main-chapter-code'
    ref = A/'reference/ch09'
    logs = L/'shared/outputs/ch09'
    cfg = P['chapter9']
    rates = [0., .001, .005, .01, .02, .05]
    expected = dict(D=32, M=1, Hs=32, E=4, K=2, Hr=16, B=8, T=16, capacity=8,
                    indices=list(range(0,88,11)), seed=17, steps=20, lr=.1, alpha=.1,
                    gamma=.01, rates=rates, resume=10)
    require(all(cfg.get(key)==value for key,value in expected.items()) and
            isinstance(cfg.get('convention'),str) and cfg['convention'].strip(),'chapter 9 settings')

    check = reader_checks(9,code,370,33)
    check(1,'toy',['penalty = auxiliary(logits,ids)','local = .4-.02*(x-math.log(3))',
                   'return local,penalty,local+alpha*penalty'],'scalar objective')
    check(2,'RouterBiasState.__init__',['layer.named_buffers(recurse=False)',
                                       'layer.bias.requires_grad'],'registered buffer')
    check(2,'RouterBiasState.snapshot',['return self.layer.bias.detach().clone()'],'bias snapshot')
    check(2,'build',['model = convert(load_dense())','layer.c = 8',
                     'layer.router.weight.requires_grad_()'],'comparison layer')
    check(2,'optimizer',['torch.optim.SGD([layer.router.weight],lr=.1)'],'optimizer')
    check(3,'example',['bias = s.new_tensor([-d,0.,d,0.])',
                        'ids,gates = choose(s.logit(),bias,2)'],'ranking fixture')
    check(3,'check_gates',['scores.gather(1,ids)','selected/selected.sum(1,keepdim=True)'],
          'original affinities')
    check(3,'contribution',['example(.12)','return gates @ outputs'],'routed answer')
    check(4,'direction',['return (counts.sum()-counts.numel()*counts).sign()'],'feedback sign')
    check(4,'update_router_bias',['torch.no_grad()','not layer.training',
                                  'change = direction(counts).to(bias)',
                                  'candidate = bias + gamma*change','bias.copy_(candidate)'],
          'training feedback')
    check(4,'cycle',['bias = bias+.02*direction(counts).to(bias)'],'alternating overload')
    check(5,'',['RUNS = {"task":(0.,0.),"aux":(.1,0.),"bias":(0.,.01)}'],'matched runs')
    check(5,'measure',['choose(logits,layer.bias,layer.cfg.k)','counts = demand(ids,layer.cfg.e)',
                       'dispatch(z,layer.bank,ids,gates,layer.c)','f = layer.shared(z)+r',
                       'model.head(model.norm(u+f))','lm+alpha*aux',
                       'logits.detach().softmax(dim=1)','(~keep).sum().item()'],'measurements')
    check(5,'walk',['loss,counts,row = measure(model,train,alpha)',
                    '_,_,row = measure(model,valid,alpha)','torch.no_grad()',
                    'update({"total_loss":loss},opt)','update_router_bias(state,counts,gamma)'],
          'training split')
    check(6,'checkpoint',['dict(step=step,capacity=layer.c,weights=model.state_dict())'],
          'saved router')
    check(6,'restore',['model.load_state_dict(saved["weights"],strict=True)',
                       'model.blocks[-1].ffn.c = saved["capacity"]'],'restore quota')
    check(6,'predict',['assert torch.equal(bias,before)'],'frozen evaluation')
    check(6,'resume',['saved = checkpoint(first,10)','assert left[:-2]+right==baseline',
                      'original=decisions(first.train(),train)','restored=decisions(last.train(),train)',
                      'assert_close(restored,original,rtol=0,atol=0)',
                      'assert torch.equal(value,last.state_dict()[key])',
                      'assert_close(y,predict(full,valid),rtol=0,atol=0)',
                      'last.blocks[-1].ffn.bias.zero_()','assert not torch.equal(y,reset)'],
          'checkpoint continuation')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_09_')]
    require(tests==[f'test_09_{i:02d}' for i in range(1,16)],'chapter 9 exercise test coverage')

    def table(path, header, size):
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            require(reader.fieldnames==header and len(rows)==size and all(
                    None not in row and None not in row.values() for row in rows),
                    'chapter 9 table shape '+path.name)
        return rows

    # Integer hundredths make the three-way tie at d=0.10 exact.
    def thresholds(path):
        rows = table(path,'d first second true1 wrong1'.split(),21)
        for i,row in enumerate(rows):
            first = 0 if i<=10 else 2
            true = 50/(110 if i<=10 else 90)
            wrong = 50/(100+abs(i-10))
            require(float(row['d'])==i/100 and int(row['first'])==first and int(row['second'])==1
                    and float(row['true1'])==true and float(row['wrong1'])==wrong,
                    'chapter 9 selection threshold '+str(i))
    thresholds(ref/'thresholds.csv')
    compare = runpy.run_path(str(A/'tools/compare_balance.py'))
    history = compare['load'](ref/'runs.csv')
    final = [row for row in history if row['step']==20 and row['split']=='valid']
    require([(r['run'],f"{r['lm']:.6e}",r['dropped'],r['peak']) for r in final]==[
        ('task','2.811714e-01',38,87/64),('aux','2.823947e-01',38,87/64),
        ('bias','2.837298e-01',22,76/64)],'chapter 9 final comparison')
    require([sum(max(0,r[f'm{e}']-64) for e in range(4)) for r in final]==[36,36,14],
            'chapter 9 pooled rejection bound')

    columns = ['rate']+compare['HEADER'][1:]
    def sweep(path):
        rows = table(path,columns,252)
        for i,row in enumerate(rows):
            rate = rates[i//42]
            step = (i%42)//2
            require((float(row['rate']),int(row['step']),row['split'])==
                    (rate,step,('train','valid')[i%2]),'chapter 9 feedback grid')
            for k in columns:
                if k!='split':
                    row[k] = int(row[k]) if k in compare['INTS'] else float(row[k])
                    require(isfinite(row[k]),'chapter 9 nonfinite step-size result')
            for e in range(4):
                want = 0.
                if step:
                    previous = rows[i-2-i%2]
                    error = 64-previous[f'm{e}']
                    want = previous[f'b{e}']+rate*((error>0)-(error<0))
                require(abs(row[f'b{e}']-want)<1e-12,'chapter 9 rate feedback timing')
            if rate in (0.,.01):
                control = history[i%42+(84 if rate else 0)]
                require(all(row[k]==control[k] if k in compare['INTS'] or k=='split'
                            else abs(row[k]-control[k])<1e-12 for k in columns[1:]),
                        'chapter 9 rate controls')
        require([row['dropped'] for row in rows[41::42]]==[38,36,21,22,22,22],
                'chapter 9 rate outcomes')
        return rows

    saved = sweep(ref/'rates.csv')
    trace = read(logs/'experiments.log')
    require(trace.splitlines()[1:4]==[f"{r['run']:5} {r['lm']:.6e} {r['peak']:.5e} {r['dropped']:3d}"
                                    for r in final] and trace.splitlines()[4:]==[
                'Restored at 10  identical continuation','Reset bias      changed sets 22',
                'Reset LM        2.811086e-01  drops 38'],'chapter 9 training transcript')
    def run(file,*args):
        return subprocess.check_output([sys.executable,str(file),*map(str,args)],text=True)
    for i in range(1,7):
        require(run(code/'check_math.py',i)==read(logs/f'check_{i}.log'),f'chapter 9 math log {i}')
    require(run(code/'exercise_solutions.py')==read(logs/'exercise_solutions.log'),
            'chapter 9 solution transcript')
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)/'study'
        require(run(code/'experiments.py','--output',output)==trace,'chapter 9 repeated study')
        require(compare['compare'](ref/'runs.csv',output/'runs.csv')<1e-12,'chapter 9 repeated runs')
        thresholds(output/'thresholds.csv')
        again = sweep(output/'rates.csv')
        require(all(x['split']==y['split'] and all(abs(x[k]-y[k])<1e-12 for k in columns
                        if k!='split') for x,y in zip(saved,again,strict=True)),'chapter 9 repeated rates')

    # Separate grouped queues, expert matrices and reverse-mode derivatives.
    audit = json.loads(run(ROOT/'scripts/check_feedback.py'))
    require([audit[k] for k in ('states','targets','requests','gradients_compared')]==
            [126,16128,32256,16128] and audit['minimum_selection_gap']>1e-5 and
            max(audit[f'max_absolute_{k}_error'] for k in ('gradient','metric','router'))<1e-12
            and audit['reset_changed_sets']==22 and audit['reset_dropped']==38 and
            f"{audit['reset_loss']:.6e}"=='2.811086e-01','chapter 9 independent grouped audit')
    derivatives = json.loads(run(ROOT/'scripts/check_bias_derivatives.py'))
    require(all(derivatives[arm]['directions']==21 and derivatives[arm]['max_error']<1e-8
                for arm in ('task','aux','bias')) and derivatives['bias']['changed_admissions']==33,
            'chapter 9 directional derivatives')
    reset = json.loads(run(ROOT/'scripts/check_reset.py'))
    same_pair = reset['unchanged_pair_events']
    require(reset['contingency']==[[93,13],[2,20]] and len(same_pair)==13
            and reset['earlier_for_one']==[[0,1,5,8,9,11],[0,1,2,3,5,8,9,11]]
            and same_pair[0]==dict(window=0,position=12,
                 saved=dict(ids=[1,3],admitted=[1,3],prior=[6,6,7,5]),
                 reset=dict(ids=[1,3],admitted=[3],prior=[4,8,7,5])),
            'chapter 9 reset admission trace')
    gap = verify_paired_losses()
    require(abs(gap-(final[-1]['lm']-audit['reset_loss']))<1e-13,'chapter 9 reset loss gap')
    return 8


def verify_paired_losses():
    # Table 9.7 uses the same 128-target denominator for every contribution.
    paired = json.loads(subprocess.check_output(
        [sys.executable,str(ROOT/'scripts/compare_reset_losses.py')],text=True))
    groups = paired['groups']
    from math import fsum
    table = read(L/'tables/ch09/tab-reset-losses.tex')
    signed, coords = [], []
    for requested,admitted,n,better in [('same','same',93,0),('same','changed',13,2),
                                        ('changed','same',2,2),('changed','changed',20,14)]:
        g = groups[requested+','+admitted]
        delta = [row['saved']['loss']-row['reset']['loss'] for row in g['rows']]
        coords.extend((row['window'],row['position']) for row in g['rows'])
        contribution = fsum(delta)/128
        require(g['n']==len(delta)==n and sum(d>0 for d in delta)==better and
                abs(g['contribution']-contribution)<1e-13,'chapter 9 reset loss groups')
        signed.append(contribution)
        last = f'{1000*contribution:+.5f}' if contribution else '0'
        require(f'{requested.title()} & {admitted.title()} & ${n}$ & ${better}$ & ${last}$' in table,
                'chapter 9 paired loss table')
    require(sorted(coords)==[divmod(i,16) for i in range(128)] and
            abs(fsum(signed)-paired['total_difference'])<1e-13 and
            abs(fsum(signed)-0.0026211988355968607)<1e-13 and
            f'All targets & & $128$ & $18$ & ${1000*fsum(signed):+.5f}$' in table,
            'chapter 9 paired loss total')
    return fsum(signed)


def verify_chapter_ten():
    """Check the whole small decoder, its routed queues, derivatives, restart and reports."""
    import tempfile
    from math import isfinite
    code = A/'ch10/01_main-chapter-code'
    ref = A/'reference/ch10'
    logs = L/'shared/outputs/ch10'
    cfg = P['chapter10']
    expected = dict(B=2,T=8,V=29,D=128,H=512,E=4,K=2,L=2,P=1,C=64,capacity=4,
                    preset_capacity=32,seed=17,steps=2,lr=.02,alpha=.1,gamma=.01,
                    prompts=['ada sees ','ben sees '])
    require(all(cfg.get(k)==v for k,v in expected.items()),'chapter 10 settings')

    # Rebuild the parameter counts independently from the dimensions of each layer.
    def totals(depth, prefix, d, context, hidden, experts, k, routed, shared, width):
        require(hidden==shared*width+k*routed,'chapter 10 matched width')
        fixed = (2*29+context)*d + 2*d + depth*(4*d*d+4*d)
        fixed += prefix*3*d*hidden + (depth-prefix)*d*experts
        def with_experts(n):
            return fixed+(depth-prefix)*3*d*(shared*width+n*routed)
        return with_experts(experts),with_experts(k),with_experts(k)-(29+context-2)*d
    variants = [totals(2,p,128,64,512,4,2,128,1,256) for p in (2,1)]
    variants.append(totals(6,1,512,256,3072,16,2,512,2,1024))
    require([list(col) for col in zip(*variants)]==[cfg[k] for k in ('stored','active','touched')],
            'chapter 10 stored and active parameters')

    check = reader_checks(10,code,439,39)
    check(1,'MiniDeepSeekMoEConfig.__post_init__',['self.width % self.heads',
             'self.prefix > self.layers','self.k > self.experts',
             'self.prefix == self.layers and self.balance != "none"'],'configuration')
    check(1,'DenseBaselineConfig',['MiniDeepSeekMoEConfig(prefix=2,balance="none")'],'dense preset')
    check(1,'MiniDeepSeekMoE16x2Config',['MiniDeepSeekMoEConfig(layers=6,context=256,width=512,'
           'heads=8,hidden=3072,experts=16,routed=512,shared=2,shared_width=1024)'],'large preset')
    check(2,'DecoderBlock.__init__',['self.sparse = index >= c.prefix',
             'MiniDeepSeekMoELayer(spec(c),c.capacity)','DenseFFN(c.width,c.hidden)'],'dense prefix')
    check(2,'DecoderBlock.forward',['u = x+self.attn(self.norm1(x))','z = self.norm2(u)',
            'choose(logits,f.bias,f.cfg.k)','m = demand(ids,f.cfg.e)',
            'dispatch(z,f.bank,ids,gates,f.c)','y = u+(f.shared(z)+r)'],'block outputs')
    check(3,'MiniDeepSeekMoE.forward',['metrics[i] = row','self.head(self.norm(x))',
            'return logits','cross_entropy(logits.flatten(0,1),targets.reshape(-1))',
            'aux = torch.stack(terms).mean()','lm + self.cfg.alpha*aux'],'model interface')
    check(3,'initialize',['Random(17)','sorted(model.named_parameters())',
                           '(2*rng.random()-1)/scale'],'initial weights')
    check(3,'example',['texts = ("ada sees ","ben sees ")','return rows[:,:-1],rows[:,1:]'],
          'shifted examples')
    check(4,'smoke',['replace(MiniDeepSeekMoESmokeConfig(),capacity=4)'],'short quota')
    check(4,'train_step',['update(out,opt)','RouterBiasState(model.blocks[i].ffn)',
                           'update_router_bias(state,row["counts"],model.cfg.gamma)'],'per-block feedback')
    check(4,'save',['quotas=[b.ffn.c for b in model.blocks if b.sparse]',
                     'any(c!=model.cfg.capacity for c in quotas)'],'live quota')
    check(4,'restore',['data.get("quotas")!=expected','MiniDeepSeekMoEConfig(**data["config"])',
                       'model.load_state_dict(data["weights"],strict=True)'],'strict reload')
    check(4,'sample',['torch.no_grad()','model.eval()','ids[:,-model.cfg.context:]',
                      'model(window)[:,-1]','torch.cat([ids,token],dim=1)',
                      'z=last.double()/max(1.,temp)','z=z-z.amax(dim=-1,keepdim=True)',
                      '(z/min(1.,temp)).softmax(dim=-1)',
                      'model.train(was_training)'],'causal sampling')
    check(4,'train',['torch.optim.SGD(model.parameters(),lr=.02)','train_step(model,opt,out)',
                     'save(model,steps,stream)'],'whole-model training')
    check(5,'causal_check',['altered[:,4:] = (x[:,4:]+1)%model.cfg.vocab',
             'assert_close(prefix,logits[:,:4],atol=1e-10,rtol=0)',
             'alone = torch.cat([model(row) for row in x.split(1)])','assert_close(alone,logits,atol=1e-10,rtol=0)',
             'reverse=model(x.flip(0)).flip(0)','assert_close(reverse,logits,atol=1e-10,rtol=0)'],
          'prefix invariance')
    check(5,'smoke_test',['assert torch.equal(model(x),other(x))',
            'assert sample(other)==sample(model)','assert torch.equal(p,other.state_dict()[key])'],
          'checkpoint comparison')
    check(6,'parameters',['total = base+n*(stored+router)','active = base+n*(chosen+router)',
                          'touched = active-(c.vocab+c.context-2)*d'],'parameter accounting')
    check(6,'experiment',['assert size==parameters(cfg)[0]',
             'rows.append(record(model,out,run,step))','train_step(model,opt,out)'],'run order')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_10_')]
    require(tests==[f'test_10_{i:02d}' for i in range(1,16)],'chapter 10 exercise test coverage')

    def records(path,fields,n):
        with path.open(newline='') as f:
            rows = list(csv.reader(f))
        require(rows and rows[0]==fields.split() and len(rows)==n+1 and
                all(len(row)==len(rows[0]) for row in rows),'chapter 10 file shape '+path.name)
        return rows[1:]

    def validate(folder):
        runs = records(folder/'runs.csv','run step lm aux total dropped m0 m1 m2 m3 b0 b1 b2 b3',9)
        history = []
        for i,r in enumerate(runs):
            name,t = ('dense','aux','bias')[i//3], i%3
            require((r[0],int(r[1]))==(name,t),'chapter 10 run order')
            loss,penalty,total = map(float,r[2:5])
            rejected = int(r[5])
            m,b = list(map(int,r[6:10])),list(map(float,r[10:14]))
            require(0<=loss<10 and 0<=penalty<=4 and (penalty>0)==(name=='aux') and
                    abs(total-loss-.1*penalty)<1e-12,'chapter 10 loss definition')
            require(sum(m)==(0 if name=='dense' else 32) and min(m)>=0 and max(m)<=16 and
                    sum(max(0,v-8) for v in m)<=rejected<=(0 if name=='dense' else 16),
                    'chapter 10 request counts')
            expected_bias = [0.]*4
            if name=='bias' and t:
                prev = history[-1]
                expected_bias = [v+.01*((c<8)-(c>8)) for v,c in zip(prev[-1],prev[-2])]
            require(all(abs(x-y)<1e-13 for x,y in zip(b,expected_bias)),'chapter 10 bias timing')
            history.append((loss,penalty,total,rejected,m,b))
        require(history[3][0]==history[6][0] and history[3][3:]==history[6][3:] and
                history[6][-2]==[10,14,3,5] and history[-1][-2]==[8,11,7,6] and
                [r[3] for r in history[3:]]==[11,7,8,11,7,8],'chapter 10 routed trajectories')
        checks = json.loads(read(folder/'checks.json'))
        alphabet = " .\nabcdefghijklmnopqrstuvwxyz"
        encoded = [[alphabet.index(c) for c in text] for text in cfg['prompts']]
        require(checks['training_examples']==[[r[:-1] for r in encoded],[r[1:] for r in encoded]],
                'chapter 10 training targets')
        require(checks['sample']=='ada ssss' and checks['exact_reload'] is True,'chapter 10 greedy reload')
        for mode,count in [('dense',23),('aux',36),('bias',36)]:
            steps = checks['norms'][mode]
            require(len(steps)==2 and set(steps[0])==set(steps[1]) and all(
                len(step)==count and all(isfinite(v) and v>=0 for v in step.values())
                for step in steps),'chapter 10 gradient records')
        ids = checks['final_ids']
        require(len(ids)==16 and all(len(set(pair))==len(pair)==2 and set(pair)<=set(range(4))
                                     for pair in ids),'chapter 10 selected pairs')
        require([sum(e in pair for pair in ids) for e in range(4)]==history[-1][-2],
                'chapter 10 final demand')
        # Rebuild per-window queue positions without using the dispatch routine.
        def accepted(c):
            served = []
            for j,pair in enumerate(ids):
                earlier = ids[8*(j//8):j]
                served.append(sorted(e for e in pair if sum(e in row for row in earlier)<c))
            return served
        require(accepted(4)==checks['final_served'],'chapter 10 final queues')
        table = read(L/'tables/ch10/tab-window-admissions.tex')
        for start,stop in [(0,8),(8,16),(0,16)]:
            requested = ids[start:stop]
            served = accepted(4)[start:stop]
            rejected = 2*len(requested)-sum(map(len,served))
            kept = [sum(len(pair)==k for pair in served) for k in (2,1,0)]
            vectors = [str([sum(e in pair for pair in rows) for e in range(4)]).replace(' ','')
                       for rows in (requested,served)]
            numbers = ' & '.join(['$'+v+'$' for v in vectors]+list(map(str,[rejected,*kept])))
            require(numbers+' ' in table,'chapter 10 window admission counts')
        work = records(folder/'work.csv','capacity admitted dropped slots empty lm',10)
        for row,quota in zip(work,[1,2,3,4,5,6,7,8,16,32],strict=True):
            k = sum(map(len,accepted(quota)))
            require(list(map(int,row[:5]))==[quota,k,32-k,8*quota,8*quota-k] and
                    isfinite(float(row[5])),'chapter 10 padded work '+str(quota))
        require(abs(float(work[3][-1])-history[-1][0])<1e-12 and
                len({float(row[-1]) for row in work[6:]})==1,'chapter 10 quota loss')
        effects = records(folder/'causality.csv','mode position maximum',24)
        for i,mode in enumerate(('correct','lookahead','last_first')):
            subset = effects[8*i:8*(i+1)]
            values = [float(r[2]) for r in subset]
            require([(r[0],int(r[1])) for r in subset]==[(mode,j) for j in range(8)]
                    and all(isfinite(v) and v>=0 for v in values) and min(values[4:])>0
                    and max(values[:4])==checks['prefix'][mode]
                    and [j for j,v in enumerate(values[:4]) if v>0]==[[],[0,1,2,3],[3]][i],
                    'chapter 10 suffix control '+mode)
        return (runs,work,effects,checks)

    saved = validate(ref)
    import runpy
    compare = runpy.run_path(str(A/'tools/compare_model.py'))['compare']
    def run(file,*args):
        return subprocess.check_output([sys.executable,str(file),*map(str,args)],text=True)
    trace = read(logs/'experiments.log')
    require(trace.splitlines()[3:]==["Reload exact  greedy 'ada ssss'",
            'Prefix correct    0.0000e+00','Prefix lookahead  1.7378e+00',
            'Prefix last_first 2.4158e-01'],'chapter 10 control transcript')
    for i in range(1,7):
        require(run(code/'check_math.py',i)==read(logs/f'check_{i}.log'),f'chapter 10 math log {i}')
    require(run(code/'exercise_solutions.py')==read(logs/'exercise_solutions.log'),
            'chapter 10 solution transcript')

    def agree(x,y):
        if isinstance(x,dict):
            return x.keys()==y.keys() and all(agree(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)):
            return len(x)==len(y) and all(agree(a,b) for a,b in zip(x,y))
        if x==y:
            return True
        try:
            return abs(float(x)-float(y))<1e-11
        except (ValueError,TypeError):
            return False
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)/'study'
        require(run(code/'experiments.py','--output',dest)==trace,'chapter 10 repeated transcript')
        require(agree(saved,validate(dest)) and compare(ref/'runs.csv',dest/'runs.csv')<1e-11,
                'chapter 10 regenerated records')
    report = json.loads(run(ROOT/'scripts/check_decoder_gradients.py'))
    require(set(report['full'])=={'dense','aux','bias','bias_state_one'} and
            {'blocks.1.ffn.router.weight','blocks.2.ffn.router.weight'}<=set(report['per_tensor']),
            'chapter 10 gradient coverage')
    probes = [*report['full'].values(),*report['per_tensor'].values()]
    require(len(probes)==report['directions']>=50 and all(x['step']>0 and
            abs(x['analytic']-x['centered'])==x['error'] for x in probes) and
            max(x['error'] for x in probes)==report['max_error']<2e-7,
            'chapter 10 directional derivatives')
    changes = report['queue_effect']
    require([(r['window'],r['position'],r['ids'],r['before'],r['after']) for r in changes]==[
                (0,3,[0,1],[0,1],[]),(1,3,[1,3],[1],[3])] and
            abs(max(r['logit'] for r in changes)-saved[3]['prefix']['last_first'])<1e-12,
            'chapter 10 reverse queue effect')
    return 8


def verify_study_records():
    """Check the saved design, complete schedules, raw traces and matched endpoints."""
    from itertools import product
    from math import fsum, isfinite, log

    ref = A/'reference/ch11'
    cfg = P['chapter11']
    manifest = json.loads(read(ref/'manifest.json'))
    require(manifest['version']==cfg['study_release']=='C026' and manifest['backend']==cfg['reference_backend']
            and all(cfg[k]==v for k,v in manifest.items() if k not in ('version','backend','sources')),
            'chapter 11 study manifest')
    seeds = [17,29,43,61,83]
    arms = {'dense':0,'one':1,'two':2,'thin':2,'shared':2,'aux':2,'bias':2}
    require(cfg['seeds']==seeds and {a['name']:a['k'] for a in cfg['arms']}==arms
            and cfg['order_seeds']==[101,102,103,104] and cfg['primary_contrast']==['bias','shared']
            and cfg['probe_positions']==[8,9] and cfg['frozen_quotas']==[3,6,9,12]
            and cfg['train_targets_per_run']==48*48 and cfg['validation_targets']==192,
            'chapter 11 study design')
    # Rebuild both streams directly from the split rule, independently of step_02_data.
    split = {'train':[], 'valid':[]}
    alphabet = " .\nabcdefghijklmnopqrstuvwxyz"
    for i,j,k in product(range(4),repeat=3):
        words = ('ada ben cal dia'.split()[i], 'sees gets buys uses'.split()[j], 'fox dog cat hen'.split()[k])
        row = bytes(alphabet.index(c) for c in ' '.join(words)+'.')
        split['valid' if (i+j)%4==k else 'train'].append(row)
    for name,rows in split.items():
        require((ref/(name+'.bin')).read_bytes()==b''.join(rows),'chapter 11 complete sentence split '+name)

    def index(file, fields, keys):
        records = [json.loads(line) for line in read(ref/(file+'.jsonl')).splitlines()]
        result = {tuple(r[k] for k in fields.split()):r for r in records}
        require(len(records)==len(result) and list(result)==keys,'chapter 11 schedule '+file)
        return result

    times = [('valid',0)]
    for start in range(0,48,12):
        times.extend(('train',i) for i in range(start,start+12))
        times.append(('valid',start+12))
    runs = index('runs','seed arm split step',[(s,a,*t) for s in seeds for a in arms for t in times])
    probes = index('probes','seed arm step',[(s,a,t) for s in seeds for a in arms if arms[a] for t in [0,48]])
    sweep = index('capacity','seed capacity',list(product(seeds,cfg['frozen_quotas'])))
    base = set('seed arm split step targets lm aux total'.split())
    routed = set('bias counts peak entropy rejected drop empty uncovered lost'.split())

    def validate(r,k,bias):
        n = 192 if r['split']=='valid' else 48
        require(r['targets']==n and r.keys()==(base|routed if k else base),'chapter 11 target count or fields')
        require(isfinite(r['lm']) and r['lm']>0 and (0<r['aux']<=4 if r['arm']=='aux' else r['aux']==0)
                and abs(r['total']-r['lm']-.1*r['aux'])<1e-11,'chapter 11 language and auxiliary losses')
        if not k:
            return
        requests = n*k
        counts = r['counts']
        require(len(counts)==4 and all(type(x) is int and 0<=x<=n for x in counts)
                and sum(counts)==requests,'chapter 11 requested assignments')
        require(r['bias']==bias,'chapter 11 bias timing')
        freq = [v/requests for v in counts if v]
        entropy = -fsum(p*log(p) for p in freq)/log(4)
        require(abs(r['peak']-4*max(freq))<1e-11 and abs(r['entropy']-entropy)<1e-11,
                'chapter 11 pooled demand statistics')
        lost,empty = r['rejected'],r['empty']
        require(0<=empty<=n and k*empty<=lost<=(k-1)*n+empty and
                abs(r['drop']-lost/requests)<1e-11 and abs(r['uncovered']-empty/n)<1e-11
                and empty/n-1e-11<=r['lost']<=min(1,lost/n)+1e-11,'chapter 11 loss denominators')

    def trace(r,cap):
        p = probes[r['seed'],r['arm'],r['step']]
        k = arms[r['arm']]
        require(all(len(p[key])==192 for key in ['ids','served','gates']),'chapter 11 probe size')
        demand = [0]*4
        rejected = empty = 0
        missing = []
        for t,(pair,gates,used) in enumerate(zip(p['ids'],p['gates'],p['served'],strict=True)):
            if t%12==0:
                remaining = [cap]*4
            require(len(set(pair))==len(pair)==len(gates)==k and set(pair)<=set(range(4)) and
                    abs(fsum(gates)-1)<1e-11 and min(gates)>0,'chapter 11 normalized probe gates')
            admitted = []
            for e,g in zip(pair,gates,strict=True):
                demand[e] += 1
                if remaining[e]:
                    remaining[e] -= 1
                    admitted.append(e)
                else:
                    rejected += 1
                    missing.append(g)
            if cap==6:
                require(used==admitted,'chapter 11 chronological admission')
            empty += not admitted
        require((demand,rejected,empty)==(r['counts'],r['rejected'],r['empty'])
                and abs(fsum(missing)/192-r['lost'])<1e-11,'chapter 11 trace accounting')

    for s in seeds:
        for a,k in arms.items():
            bias = [0.]*4
            for part,step in times:
                r = runs[s,a,part,step]
                validate(r,k,bias)
                if k and part=='valid' and step in (0,48):
                    trace(r,6)
                if a=='bias' and part=='train':
                    # A pre-update row affects the following row only.
                    bias = [v+.01*((24>c)-(24<c)) for v,c in zip(bias,r['counts'])]
        final = runs[s,'bias','valid',48]
        for cap in cfg['frozen_quotas']:
            r = sweep[s,cap].copy()
            del r['capacity']
            require((r['arm'],r['split'],r['step'])==('bias','valid',48) and (cap!=6 or r==final),
                    'chapter 11 frozen quota baseline')
            validate(r,2,final['bias'])
            trace(r,cap)
    for metric,expected in [('lm',.006666),('drop',-.094792)]:
        paired = [runs[s,'bias','valid',48][metric]-runs[s,'shared','valid',48][metric] for s in seeds]
        require(abs(fsum(paired)/5-expected)<5e-7 and sum(x<0 for x in paired)==(2 if metric=='lm' else 5),
                'chapter 11 paired '+metric)
    return split,runs,probes,sweep


def verify_study_tables(split,runs,probes,sweep):
    """Recompute the six primary tables from the complete-precision archive."""
    from itertools import combinations, permutations, product
    from math import fsum

    tables = {int(r['section_num']):read(A/r['table']) for r in csv_rows('section_brief_index.csv')
              if r['section'].startswith('11.')}
    def row(i,*cells):
        text = ' & '.join(map(str,cells))
        require(text+' ' in tables[i].replace('$',''),f'chapter 11 table {i} row {cells[0]}')

    cfg = P['chapter11']
    labels = {'none':'None','aux':'Penalty','bias':'Feedback'}
    for a in cfg['arms']:
        k,r,s = a['k'],a['r'],a['s']
        if k:
            row(1,a['name'].title(),k,r,s,labels[a['mode']],f'{48*(4*r+s):,}',f'{48*(k*r+s):,}')
        else:
            row(1,'Dense','--','--','--','--','3,072','3,072')
    for key,name,visits in [('train','Training',4),('valid','Validation',5)]:
        rows = split[key]
        row(2,name,len(rows),sum(map(len,rows)),visits,f'{12*len(rows)*visits:,}')
    for t in range(0,49,12):
        rec = runs[17,'bias','valid',t]
        row(3,t,f"{rec['lm']:.5f}",f"{rec['peak']:.3f}",rec['rejected'],rec['empty'],f"{rec['lost']:.4f}")
    seeds = cfg['seeds']
    def avg(name,key):
        return fsum(runs[s,name,'valid',48][key] for s in seeds)/len(seeds)
    for a in cfg['arms']:
        name = a['name']
        cells = ['--']*5
        if a['k']:
            cells = [f"{avg(name,'peak'):.3f}",f"{avg(name,'entropy'):.3f}",
                     f"{100*avg(name,'drop'):.2f}"+r'\%',f"{100*avg(name,'uncovered'):.2f}"+r'\%',
                     f"{avg(name,'lost'):.4f}"]
        row(4,name.title(),f"{avg(name,'lm'):.5f}",*cells)

    # Encode requested sets as bit masks. Intersection size counts shared experts.
    # Keep verb 0 fixed and cache pair scores for all relative arrangements.
    orders = list(permutations(range(4)))
    def overlap_counts(trace):
        sets = [[0]*4 for _ in range(4)]
        for i,ids in enumerate(trace['ids'][9::12]):
            verb = i%4
            noun = (i//4+verb)%4
            sets[verb][noun] = sum(1<<e for e in ids)
        permutations_by_verb = [[tuple(r[i] for i in order) for order in orders] for r in sets]
        def score(a,b):
            return sum((x&y).bit_count() for x,y in zip(a,b))
        pairs = {(j,k):[[score(a,b) for b in permutations_by_verb[k]] for a in permutations_by_verb[j]]
                 for j,k in combinations(range(4),2)}
        scores = []
        for order in product(range(24),repeat=3):
            choice = (0,*order)
            scores.append(sum(values[choice[j]][choice[k]] for (j,k),values in pairs.items()))
        observed = scores[0]
        return observed,f'{sum(scores)/len(scores):.2f}',f'{sum(x>=observed for x in scores):,}'
    def difference(s,key):
        return runs[s,'bias','valid',48][key]-runs[s,'shared','valid',48][key]
    for s in seeds:
        row(5,s,*overlap_counts(probes[s,'bias',0]),*overlap_counts(probes[s,'bias',48]))
        change = difference(s,'rejected')
        without = fsum(difference(other,'lm') for other in seeds if other!=s)/4
        row(6,s,f"{difference(s,'lm'):+.5f}",change,f"{100*change/384:+.2f}",f"{without:+.5f}")


def verify_study_replay(split,runs,probes,sweep):
    """Replay the first two Bias updates and evaluate the 35 saved endpoints without retraining."""
    from dataclasses import asdict
    from random import Random
    from math import exp, log, fsum
    position_loss = defaultdict(lambda:[[] for _ in range(12)])
    import gzip
    ref = A/'reference/ch11'
    cfg = P['chapter11']
    code = A/'ch11/01_main-chapter-code'
    sys.path.insert(0,str(code))
    try:
        from engine import Trial, Scalar, initial
        from step_01_plan import ARMS
    finally:
        del sys.path[0]
    require([asdict(a) for a in ARMS]==cfg['arms'],'chapter 11 reader configurations')
    expected = {f'{s}_{a.name}.json.gz' for s in cfg['seeds'] for a in ARMS}
    require({p.name for p in (ref/'states').iterdir()}==expected,'chapter 11 state coverage')
    order = split['train'].copy()
    Random(101).shuffle(order)
    model = Scalar(ARMS[-1],17)
    for i in range(2):
        batch = order[4*i:4*i+4]
        p = model.forward([r[:-1] for r in batch],[r[1:] for r in batch],train=True)
        row = runs[17,'bias','train',i]
        require(abs(p.lm-row['lm'])<1e-10 and p.metrics[1]['counts']==row['counts']
                and p.b[1]==row['bias'],'chapter 11 opening updates')
        model.update(p)
    x,y = [r[:-1] for r in split['valid']],[r[1:] for r in split['valid']]
    for s in cfg['seeds']:
        for a in ARMS:
            with gzip.open(ref/'states'/f'{s}_{a.name}.json.gz','rt') as f:
                saved = json.load(f)
            w = saved['weights']
            b = {int(k):v for k,v in saved['bias'].items()}
            row = runs[s,a.name,'valid',48]
            require((saved['seed'],saved['arm'],saved['step'])==(s,asdict(a),48) and
                    b==({1:row['bias']} if a.k else {}),'chapter 11 state identity')
            if a.name=='one':
                router = 'blocks.1.ffn.router.weight'
                require(w[router]==initial(a,s)[0][router],'chapter 11 top-one router gradient')
            for cap in (cfg['frozen_quotas'] if a.name=='bias' else [6]):
                p = Trial(a,w,b,cap).run(x,y)
                target = row if cap==6 else sweep[s,cap]
                require(abs(p.lm-target['lm'])<1e-10 and abs(p.penalty-target['aux'])<1e-10,
                        'chapter 11 state loss replay')
                if a.k:
                    m = p.metrics[1]
                    trace = probes[s,a.name,48]
                    require(m['ids']==trace['ids'] and all(abs(g[e]-value)<1e-10
                            for g,pair,values in zip(m['gates'],m['ids'],trace['gates'])
                            for e,value in zip(pair,values)),'chapter 11 final route replay')
                if cap==6 and a.name in ('dense','shared','bias'):
                    for j,logits in enumerate(p.logits):
                        offset = max(logits)
                        loss = offset+log(fsum(exp(v-offset) for v in logits))-logits[y[j//12][j%12]]
                        position_loss[a.name][j%12].append(loss)
    table = read(L/'tables/ch11/tab-positions.tex').replace('$','')
    means = {}
    for name,positions in position_loss.items():
        by_position = [fsum(values)/len(values) for values in positions]
        first = by_position[8]
        means[name] = first,(fsum(by_position)-first)/11,fsum(by_position)/12
        cells = [name.title()]+[f'{x:.5f}' for x in means[name]]
        require(' & '.join(cells)+' ' in table,'chapter 11 first-letter losses '+name)
    changes = [x-y for x,y in zip(means['bias'],means['shared'])]
    require(' & '.join(['Bias minus Shared']+[f'{x:+.5f}' for x in changes])+' ' in table,
            'chapter 11 first-letter contrast')


def verify_chapter_eleven():
    code = A/'ch11/01_main-chapter-code'
    logs = L/'shared/outputs/ch11'
    check = reader_checks(11,code,357,37)
    check(1,'Arm.costs',['3*D*(self.s + E*self.r)','3*D*(self.s + self.k*self.r)','D*E'],
          'requested projection costs')
    check(2,'split',['k == (i+j) % 4','len(set(train + valid)) == 64'],'held-out triples')
    check(2,'batches',['Random(101+epoch).shuffle(order)'],'epoch order')
    check(2,'shift',['[r[:-1] for r in rows]','[r[1:] for r in rows]'],'next-character targets')
    check(3,'routing',['requests=n*k','len(lost)/requests','empty/n','fsum(lost)/n','log(E)'],
          'routing denominators')
    check(4,'train',['model.forward(*shift(batch),train=True)','model.update(p)',
                     'model.forward(*shift(valid))','epoch in (0,4)'],'validation schedule')
    check(4,'sweep',['model.forward(*shift(valid),cap=cap)'],'frozen evaluation')
    check(5,'grid',['trace["ids"][i*T+t]','result[j][k]=frozenset(pair)'],'probe grouping')
    check(5,'reference',['[list(permutations(row)) for row in g[1:]]','tail += score >= observed'],
          'permutation reference')
    check(6,'quotas',['by_seed=endpoints(group,"bias")','by_seed[s]!=dict(ref[s],capacity=c)'],
          'quota coverage')
    check(6,'paired',['[a[s][key]-b[s][key] for s in SEEDS]'],'paired signs')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_11_')]
    require(tests==[f'test_11_{i:02d}' for i in range(1,16)],'chapter 11 exercise test coverage')
    data = verify_study_records()
    verify_study_tables(*data)
    verify_study_replay(*data)
    verify_study_offsets()
    for name,args in [(f'check_{i}',['check_math.py',str(i)]) for i in range(1,7)] + [
            ('experiments',['experiments.py']),('exercise_solutions',['exercise_solutions.py'])]:
        result = subprocess.check_output([sys.executable,*args],cwd=code,text=True)
        require(result==read(logs/(name+'.log')),'chapter 11 transcript '+name)
    return 8


def verify_study_offsets():
    """Recompute the crossed comparison at frozen weights for Table 11.6."""
    from math import fsum
    result = json.loads(subprocess.check_output(
        [sys.executable,str(ROOT/'scripts/check_study_offsets.py')],text=True))
    require(result['seeds']==P['chapter11']['seeds'] and result['targets']==960
            and result['requests']==1920 and result['quota']==6,'chapter 11 offset design')
    table = read(L/'tables/ch11/tab-chapter-summary-and-handoff.tex')
    for arm in ('shared','bias'):
        for mode in ('zero','saved'):
            key = arm+'_'+mode
            rows = result['cells'][key]
            require([r['seed'] for r in rows]==result['seeds'] and
                    all(r['weights']==arm and any(r['offsets'])==(mode=='saved') for r in rows),
                    'chapter 11 offset assignment '+key)
            mean = fsum(r['lm'] for r in rows)/5
            rejected,empty = [sum(r[k] for r in rows) for k in ('rejected','empty')]
            cells = (arm.title(), mode.title(), f'{mean:.5f}', str(rejected), str(empty))
            require(' & '.join(cells)+' ' in table, 'chapter 11 offset table '+key)


def check_inference_source():
    """Catch edits to queue lifetime, cache boundaries, accounting and clocks."""
    code = A/'ch12/01_main-chapter-code'
    check = reader_checks(12,code,313,36)
    check(1,'Cache.attend',['history = self.kv[layer][i]','history.append((k,v))',
                           'sumprod(query,a[j:j+h])/sqrt(h)'],'per-sequence attention')
    check(1,'generate',['not reuse or state is None or state.n==T',
                       'min(T,len(texts[0])) if rebuild else 1','r.index(max(r))'],
          'prefix and crop')
    check(2,'group',['-(a[e]+bias[e])','order[:2]','weights=selected_weights(row,a,ids)',
                    '[weights[e] for e in ids]'],'selection and gates')
    check(2,'group',['used[i][e]<C','used[i][e]+=1','bins[e].append((i,gate))'],
          'admit before grouping')
    check(2,'combine',['out[i]=[x+g*y for x,y in zip(out[i],v,strict=True)]'],'expert return')
    check(3,'counts',['base+E*unit','base+K*unit','base+m*unit-(V+T-2)*D'],'weight categories')
    check(3,'macs',['4*L*D*D+3*D*(H+S+m*R)+D*E+V*D','projections+2*L*n*D'],
          'incremental MACs')
    check(3,'memory',['size*counts(K)[0]','size*2*L*batch*n*D'],'cache storage')
    check(4,'placement',['local=tuple(local)'],'one-shot placement')
    check(4,'exchange',['matrix[i%2][owner[e]]+=1','matrix[0][1]+matrix[1][0]',
                       '2*D*size*remote'],'bidirectional traffic')
    check(4,'simulate',['incoming[owner[e]].append((e,i,gate,z[i]))',
                       'reply[i%2].append((e,i,gate,v))'],'assignment return')
    check(5,'ledger',['always+c.choices*c.routed','common+(l-1)*(fixed+n*unit)',
                     'count(c.experts)','count(c.choices)'],'matched layouts')
    check(6,'measure',['range(-warmups,repeats)','(False,True) if i%2==0 else (True,False)',
                      'perf_counter_ns()-start','assert result==answer','i>=0'],
          'timing order and warmups')
    check(6,'summarize',['median(r["replay"] for r in rows)','median(r["cache"] for r in rows)',
                        '[r["replay"]/r["cache"] for r in rows]','median(ratios)',
                        'size*steps*1e9/new'],'paired timing')
    tests = [n.name[:10] for n in ast.parse(read(code/'tests/test_practice.py')).body
             if isinstance(n,ast.FunctionDef) and n.name.startswith('test_12_')]
    require(tests==[f'test_12_{i:02d}' for i in range(1,16)],'chapter 12 exercise test coverage')


def verify_chapter_twelve():
    check_inference_source()
    study = verify_inference()
    timing = verify_inference_timing()
    verify_inference_tables(study,timing)
    code = A/'ch12/01_main-chapter-code'
    logs = L/'shared/outputs/ch12'
    for name,args in [(f'check_{i}',['check_math.py',str(i)]) for i in range(1,7)] + [
            ('experiments',['experiments.py']),('exercise_solutions',['exercise_solutions.py'])]:
        output = subprocess.check_output([sys.executable,*args],cwd=code,text=True)
        require(output==read(logs/(name+'.log')),'chapter 12 transcript '+name)
    return 8


def inference_records():
    """Check occupancy, placements and costs directly from the archived traces."""
    from itertools import combinations
    from math import fsum, isfinite
    ref = A/'reference/ch12'
    cfg = P['chapter12']
    s = json.loads(read(ref/'study.json'))
    replay = json.loads(read(ref/'replay.json'))
    abc = P['chapter2']['alphabet']
    valid = (A/'reference/ch11/valid.bin').read_bytes()
    prompts = [''.join(abc[i] for i in valid[j:j+9]) for j in range(0,len(valid),13)]
    require(len(prompts)==16 and s['prompts']==prompts and prompts[0]==cfg['prompt']=='ada sees '
            and s['seed']==cfg['seed']==17 and cfg['arm']=='bias' and cfg['step']==48
            and cfg['prompt_length']==9 and cfg['context']==12 and cfg['quota']==6
            and cfg['check_seeds']==P['chapter11']['seeds'],'chapter 12 checkpoint and prompts')
    require(set(s['bias'])=={'1'} and len(s['bias']['1'])==4 and
            [round(x,12) for x in s['bias']['1']]==cfg['bias']==[-.02,-.06,.07,.08],
            'chapter 12 frozen adjustment')
    # Compare prompt occupancy with the earlier validation pass before processing the noun.
    traces = [json.loads(line) for line in (A/'reference/ch11/probes.jsonl').read_text().splitlines()]
    first, = [tr for tr in traces if tr['arm']=='bias' and tr['step']==48 and tr['seed']==17]
    occupied = [[sum(e in ids for ids in first['served'][i*12:i*12+8]) for e in range(4)]
                for i in range(16)]
    events = s['events']
    require(len(events)==6,'chapter 12 emission count')
    emitted = list(prompts)
    for j,event in enumerate(events):
        require(event['step']==j and event['n']==min(9+j,12) and
                event['work']==[9,1,1,1,12,12][j] and
                all(len(event[key])==16 for key in ('routes','logits','chosen')),
                'chapter 12 context policy')
        for i,r in enumerate(event['routes']):
            logits = event['logits'][i]
            require(len(logits)==29 and all(isfinite(x) for x in logits) and
                    event['chosen'][i]==max(range(29),key=logits.__getitem__),
                    'chapter 12 greedy output')
            emitted[i] += abc[event['chosen'][i]]
            ids,g = r['ids'],r['gates']
            require(len(ids)==len(set(ids))==len(g)==2 and set(ids)<=set(range(4)) and
                    min(g)>0 and abs(fsum(g)-1)<1e-12,'chapter 12 normalized gates')
            if j==0:
                k = i*12+8
                require(ids==first['ids'][k] and g==first['gates'][k],
                        'chapter 12 initial routing')
            if j>=4:
                # The crop creates a new window. Its earlier rows are checked on full replay.
                occupied[i] = [n-int(e in r['served']) for e,n in enumerate(r['used'])]
            require(len(occupied[i])==4 and all(type(n)==int and 0<=n<=6 for n in occupied[i]),
                    'chapter 12 occupancy bounds')
            admitted = [e for e in ids if occupied[i][e]<6]
            for e in admitted:
                occupied[i][e] += 1
            require(admitted==r['served'] and occupied[i]==r['used'],'chapter 12 carried occupancy')
    require(cfg['emissions']==[4,6] and cfg['reference_positions']==[42,66]
            and cfg['cached_positions']==[12,36] and emitted[0]=='ada sees dog...'
            and [sum(r['work'] for r in events[:n]) for n in (4,6)]==[12,36]
            and [sum(r['n'] for r in events[:n]) for n in (4,6)]==[42,66],
            'chapter 12 replay positions')
    require(replay['train']==dict(train_steps=48,text=emitted[0][:13],weights_match=True,bias_match=True)
            and [r['seed'] for r in replay['crosscheck']]==cfg['check_seeds']
            and replay['crosscheck'][0]['texts']==emitted,'chapter 12 checkpoint report')
    for r in replay['crosscheck']:
        require((r['routes'],r['logits'])==(16*6,16*6*29) and 0<=r['max_error']<1e-12
                and len(r['texts'])==16 and [t[:9] for t in r['texts']]==prompts
                and all(len(t)==15 for t in r['texts']),'chapter 12 replay coverage')
    failures = [(r['fault'],r['step'],r['changed_ids'],r['changed_served'],
                 r['changed_logits'],r['changed_predictions']) for r in s['faults']]
    require(failures==[('reset',1,0,4,4,2),('reset',2,0,8,8,1),
                       ('reset',3,0,11,11,0),('evict',4,5,10,16,0)]
            and all(isfinite(r['max_error']) and r['max_error']>0 and
                    0<=r['first_error']<=r['max_error'] for r in s['faults']),
            'chapter 12 cache controls')
    require([row['batch'] for row in s['profiles']]==cfg['batches']==[1,4,16],
            'chapter 12 batch set')
    for row in s['profiles']:
        b = row['batch']
        loads = [[sum(e in r['served'] for r in event['routes'][:b]) for e in range(4)]
                 for event in events[:4]]
        histogram = [sum(w.count(j) for w in loads) for j in range(b+1)]
        require(row['served']==loads and row['histogram']==histogram,'chapter 12 expert loads')
    require(cfg['primary_placement']==[[0,1],[2,3]] and cfg['bytes_per_scalar']==2,
            'chapter 12 payload assumptions')
    # Count source rows by expert first, independently of the communication matrix.
    expected = []
    for local in combinations(range(4),2):
        for case,size,waves in [('four',4,[events[2]]),('sixteen',16,events[:4])]:
            per_source = [Counter(e for x in waves for r in x['routes'][i:size:2] for e in r['served'])
                          for i in (0,1)]
            matrix = [[sum(tally[e] for e in group) for group in (set(local),set(range(4))-set(local))]
                      for tally in per_source]
            work = [matrix[0][k]+matrix[1][k] for k in (0,1)]
            volume = 64*(matrix[0][1]+matrix[1][0])
            require(sum(work)==(6 if size==4 else 103),'chapter 12 placement scope')
            expected.append(dict(case=case,local=list(local),matrix=matrix,work=work,
                                 bytes=volume,peak=max(work)))
    require(expected==s['placements'],'chapter 12 assignment traffic')
    # Exclude unused embedding rows and every skipped expert from distinct accesses.
    fixed = (29+12+29)*16 + 10*16 + 8*16**2 + 3*16*(64+32) + 16*4
    choices = [fixed+m*768 for m in (4,2)]
    require(choices==[cfg['stored'],cfg['active']]==[11072,9536] and
            cfg['touched']==choices[1]-39*16==8912,'chapter 12 study weights')
    costs = [dict(m=m,counts=choices+[fixed+m*768-39*16],
                  macs=fixed+m*768-(29+12+10)*16+4*16*11) for m in range(3)]
    require(s['weights']==costs,'chapter 12 access and MAC ledger')
    require(s['memory']==[dict(batch=b,bytes=[2*choices[0],2*2*2*b*12*16]) for b in range(1,33)],
            'chapter 12 weight and cache bytes')
    other = P['chapter10']
    require(s['designs']==dict(Study=choices,Smoke=[other['stored'][1],other['active'][1]],
            **{'16x2':[other['stored'][2],other['active'][2]]}),'chapter 12 design counts')
    return s,replay


def verify_inference():
    """Use a fresh process for Chapter 12 to keep its module names out of earlier checks."""
    study,replay = inference_records()
    code = A/'ch12/01_main-chapter-code'
    # Recheck the stored state and each cached result against full Chapter 11 forward passes.
    # Do not run clocks or retrain here. The benchmark and training replay are separate commands.
    script = ('from experiments import study,prefix_check,SEEDS;import json;'
              'print(json.dumps([study(),[prefix_check(s) for s in SEEDS]],allow_nan=False))')
    data,comparisons = json.loads(subprocess.check_output([sys.executable,'-c',script],cwd=code,text=True))
    def agree(a,b):
        if type(a)!=type(b):
            return False
        if isinstance(a,float):
            return abs(a-b)<1e-12
        if isinstance(a,dict):
            return a.keys()==b.keys() and all(agree(a[k],b[k]) for k in a)
        if isinstance(a,list):
            return len(a)==len(b) and all(agree(x,y) for x,y in zip(a,b))
        return a==b
    require(agree(data,study) and agree(comparisons,replay['crosscheck']),'chapter 12 full-prefix replay')
    return study


def verify_inference_timing():
    """Recover medians from the recorded pairs without imposing a machine-dependent speedup."""
    t = json.loads(read(A/'reference/ch12/timings.json'))
    cfg = P['chapter12']
    require(t['warmups']==cfg['warmups']==2 and t['repeats']==cfg['timed_pairs']==11
            and t['clock']=='perf_counter_ns' and all(t[k] for k in ('python','machine','system','runtime')),
            'chapter 12 timing protocol')
    # The published table describes this recorded run as pinned to one logical CPU.
    # A new benchmark on another machine need not use the same placement.
    cpus = t.get('affinity')
    require(isinstance(cpus,list) and len(cpus)==1 and type(cpus[0])==int and cpus[0]>=0,
            'chapter 12 recorded CPU placement')
    require([(r['steps'],r['batch']) for r in t['cases']]==[(n,b) for n in (4,6) for b in (1,4,16)],
            'chapter 12 timing cases')
    for row in t['cases']:
        trials = row['pairs']
        require(len(trials)==11 and all(set(r)=={'replay','cache'} and
                all(type(x)==int and x>0 for x in r.values()) for r in trials),
                'chapter 12 raw nanoseconds')
        reference,cached = [sorted(r[k] for r in trials)[5] for k in ('replay','cache')]
        ratio = sorted(r['replay']/r['cache'] for r in trials)[5]
        throughput = row['batch']*row['steps']*1e9/cached
        require(row['summary']==[reference/1e6,cached/1e6,ratio,throughput],
                'chapter 12 median calculations')
    return t['cases']


def verify_inference_tables(study,timing):
    """Rebuild the seven tables from the decision traces and the recorded clock pairs."""
    tables = {int(r['section_num']):read(A/r['table']) for r in csv_rows('section_brief_index.csv')
              if r['section'].startswith('12.')}
    tables[7] = read(L/'tables/ch12/tab-timing.tex')
    rows = defaultdict(list)
    def row(i,*cells):
        rows[i].append(' & '.join(map(str,cells)))

    profiles = {r['batch']:r['served'] for r in study['profiles']}
    abc = P['chapter2']['alphabet']
    token = 'space'
    for i,event in enumerate(study['events'][:4]):
        r = event['routes'][0]
        nxt = r'\texttt{'+abc[event['chosen'][0]]+'}'
        row(1,event['n']-1,token,r['ids'],r['served'],tuple(r['used']),nxt)
        token = nxt
        small,large = profiles[4][i],profiles[16][i]
        row(2,event['n']-1,tuple(small),sum(small),tuple(large),sum(large))
    for w in study['weights']:
        row(3,w['m'],*[f'{v:,}' for v in w['counts']],f"{w['macs']:,}")
    cases = study['placements']
    for small,large in zip(cases[::2],cases[1::2],strict=True):
        group = r'\{'+','.join(map(str,small['local']))+r'\}'
        row(4,group,*small['work'],small['bytes'],*large['work'],f"{large['bytes']:,}")
    for name in ('Study','Smoke','16x2'):
        stored,chosen = study['designs'][name]
        row(5,name.replace('x',r'\times'),f'{stored:,}',f'{chosen:,}',f'{chosen/stored:.4f}')
    for fault in study['faults']:
        x,power = f"{fault['max_error']:.4e}".split('e')
        if int(power):
            x += r'\times 10^{'+str(int(power))+'}'
        row(6,fault['fault'].title(),fault['step'],fault['changed_ids'],fault['changed_served'],
            fault['changed_logits'],fault['changed_predictions'],x)
    for case in timing:
        old,new,ratio,rate = case['summary']
        row(7,case['steps'],case['batch'],f'{old:.2f}',f'{new:.2f}',rf'{ratio:.2f}\times',f'{rate:,.0f}')

    def tidy(s):
        return re.sub(r'[\s$]','',s.replace(r'\addlinespace',''))
    for n,source in tables.items():
        body = source.partition(r'\midrule')[2].partition(r'\bottomrule')[0]
        actual = [tidy(line) for line in body.split(r'\\') if tidy(line)]
        require(actual==[tidy(line) for line in rows[n]],f'chapter 12 table {n}')


def check_guides():
    """Cross-check the compact section register against the chapter status ledger."""
    sections=csv_rows('section_brief_index.csv')
    ledger=csv_rows('section_status.csv')
    require(len(sections)==len(ledger)==72, 'section count')
    for i,(entry,record) in enumerate(zip(sections,ledger)):
        key=f'{1+i//6}.{1+i%6}'
        require(entry['section']==record['section']==key and
                entry['section_title']==record['section_title'], 'section_brief_index.csv')
        for field in ('section_tex','table','figure'):
            require((A/entry[field]).is_file(),entry[field])


def audit():
    check_guides()
    style_check()
    verify_examples()
    return verify_release_sources()


def verify_release_sources():
    """Check all manuscript sections, links and source-backed artifacts against the registry."""
    sections=csv_rows('section_brief_index.csv')
    ledger=csv_rows('section_status.csv')
    n=P['chapters']*P['sections_per_chapter']
    require(len(ledger)==len(sections)==len({r['section'] for r in sections})==n,'spine')
    active=[]
    for row,entry in zip(sections,ledger):
        require(all(row[k]==entry[k] for k in ('section','section_title')),row['section'])
        if int(row['chapter_num']) in P['developed_chapters']:
            f=A/row['section_tex']
            require(r'\section{'+entry['section_title']+'}' in read(f) and r'\FloatBarrier' in read(f),str(f))
            require(entry['status'] in ('ACCEPTED','DRAFT_REVIEW'),entry['section'])
            active.append(f)
        else:
            require(entry['status']=='PLANNED',entry['section'])
    sources=active+[L/'chapters'/q for q in ['00-introduction.tex','00-frontmatter.tex','90-solutions.tex']]
    counts=Counter()
    wrappers={}; labels=set(); text=''; transcripts=[]
    for f in sources:
        prose=read(f);text+=prose
        require(not re.search(r'\\begin\{(?:figure|table|equation|lstlisting|tikzpicture)\}|\\(?:lstinputlisting|includegraphics)',prose), f)
        for name in re.findall(r'\\input\{([^}]+)\}',prose):
            require(name not in wrappers,name)
            w=read(L/(name+'.tex'))
            require('Planned schematic' not in w and 'Placeholder' not in w,name)
            kind=name.split('/')[0]
            if kind in ('figures','tables'):
                require(r'\begin{'+kind[:-1]+'}[H]' in w and r'\caption[' in w and r'\label{' in w,name)
                require(w.index(r'\caption')<w.index(r'\label{'),name)
                label=re.search(r'\\label\{([^}]+)\}',w)[1]
                require(r'\ref{'+label+'}' in prose,'caption without text reference '+label)
                if kind=='figures':
                    if r'\includegraphics' in w:
                        asset=re.search(r'\\includegraphics(?:\[.*?\])?\{([^}]+\.pdf)\}',w)[1]
                        require((L/asset).is_file() and r'\begin{tikzpicture}' not in w,asset)
                        counts['plots']+=1
                    else:
                        require(r'\begin{tikzpicture}[pub base' in w and not re.search(r'fill=(?!none)\w+',w),name)
                        counts['schematics']+=1
                else:
                    counts['tables']+=1
            elif kind=='equations':
                require(r'\begin{equation}' in w and r'\label{' in w,name)
                counts['equations']+=1
            elif '/out-' in name:
                log=re.search(r'\{(shared/outputs/[^}]+\.log)\}',w)[1]
                require((L/log).stat().st_size>0,log)
                transcripts.append(log)
                counts['transcripts']+=1
            elif '/lst-' in name:
                counts['reader_listings']+=1
            else:
                require(name.startswith('listings/preface/'),name)
            for label in re.findall(r'\\label\{([^}]+)\}|label=\{([^}]+)\}',w):
                key=''.join(label)
                require(key not in labels,key)
                labels.add(key)
            wrappers[name]=str(f.relative_to(L))
    ex=re.findall(r'\\label\{ex:([^}]+)\}',text)
    sol=re.findall(r'\\label\{sol:([^}]+)\}',text)
    require(ex==sol and len(set(ex))==len(ex),'exercise and solution order')
    for key in ex:
        require(text.count(r'\hyperref[sol:'+key+']')==1 and text.count(r'\ref{ex:'+key+'}')>=1,key)
    for n,experiment in [(4,'occupancy'),(5,'experiments'),(6,'experiments'),(7,'experiments'),(8,'experiments'),(9,'experiments'),(10,'experiments'),(11,'experiments'),(12,'experiments')]:
        chapter = f'ch{n:02d}'
        require([key for key in ex if key.startswith(chapter+'-')]==
                [f'{chapter}-{i:02d}' for i in range(1,16)], f'chapter {n} exercise labels')
        expected = [f'check_{i}' for i in range(1,7)]+[experiment,'exercise_solutions']
        if n==6:
            expected.append('frozen')
        elif n==7:
            expected.append('training')
        require(sorted(path for path in transcripts if f'/{chapter}/' in path)==
                sorted(f'shared/outputs/{chapter}/{stem}.log' for stem in expected),
                f'chapter {n} transcript coverage')
    # The gallery compiles on its own and supplies the printed numbers explicitly.
    # Check them against the order in the actual chapter, including its plots.
    for n in (5,6,7,8,9,10,11,12):
        chapter = f'ch{n:02d}'
        chapter_figures = [name.removeprefix('figures/') for name in wrappers
                           if name.startswith(f'figures/{chapter}/')]
        if n==9:
            require(len(chapter_figures)==22 and chapter_figures[-1]=='ch09/fig-reset-admissions',
                    'chapter 9 reset admission diagram')
            expected = {r['input_command'] for r in csv_rows('supplemental_schematic_index.csv')
                        if r['section'].startswith('9.') and r['status']=='DEVELOPED'}
            actual = {r'\input{figures/'+name+'}' for name in chapter_figures}
            primary = {r'\input{'+r['figure'].removeprefix('latex_book_skeleton/').removesuffix('.tex')+'}'
                       for r in sections if r['section'].startswith('9.')}
            other_plots = {r'\input{figures/ch09/fig-'+name+'}' for name in ('thresholds','feedback','rates')}
            require(len(expected)==13 and actual==primary|expected|other_plots,
                    'chapter 9 registered schematics and plots')
        if n==10:
            expected = {r['input_command'] for r in csv_rows('supplemental_schematic_index.csv')
                        if r['section'].startswith('10.') and r['status']=='DEVELOPED'}
            actual = {r'\input{figures/'+name+'}' for name in chapter_figures}
            primary = {r'\input{'+r['figure'].removeprefix('latex_book_skeleton/').removesuffix('.tex')+'}'
                       for r in sections if r['section'].startswith('10.')}
            plots = {r'\input{figures/ch10/fig-'+name+'}' for name in ('training','causality','work')}
            require(len(expected)==11 and len(chapter_figures)==20 and actual==primary|expected|plots,
                    'chapter 10 registered schematics and plots')
            require('tables/ch10/tab-window-admissions' in wrappers,'chapter 10 window admissions table')
        if n==11:
            expected = {r['input_command'] for r in csv_rows('supplemental_schematic_index.csv')
                        if r['section'].startswith('11.') and r['status']=='DEVELOPED'}
            primary = {r'\input{'+r['figure'].removeprefix('latex_book_skeleton/').removesuffix('.tex')+'}'
                       for r in sections if r['section'].startswith('11.')}
            actual = {r'\input{figures/'+name+'}' for name in chapter_figures}
            names = ('loss','contrasts','usage','capacity','rotations')
            plots = {r'\input{figures/ch11/fig-'+name+'}' for name in names}
            require(len(expected)==11 and len(chapter_figures)==22 and actual==primary|expected|plots,
                    'chapter 11 registered schematics and plots')
            for i,name in zip((10,14,18,21,22),names,strict=True):
                require(chapter_figures[i-1]=='ch11/fig-'+name and
                        f'generated/ch11/{name}.pdf' in read(L/f'figures/ch11/fig-{name}.tex'),
                        'chapter 11 plot placement '+name)
            require('tables/ch11/tab-positions' in wrappers,'chapter 11 position table')
        if n==12:
            expected = {r['input_command'] for r in csv_rows('supplemental_schematic_index.csv')
                        if r['section'].startswith('12.') and r['status']=='DEVELOPED'}
            primary = {r'\input{'+r['figure'].removeprefix('latex_book_skeleton/').removesuffix('.tex')+'}'
                       for r in sections if r['section'].startswith('12.')}
            actual = {r'\input{figures/'+name+'}' for name in chapter_figures}
            names = ('batching','memory','traffic','timing')
            plots = {r'\input{figures/ch12/fig-'+name+'}' for name in names}
            require(len(expected)==11 and len(chapter_figures)==21 and actual==primary|expected|plots,
                    'chapter 12 registered schematics and plots')
            for i,name in zip((7,11,15,20),names):
                require(chapter_figures[i-1]=='ch12/fig-'+name and
                        f'generated/ch12/{name}.pdf' in read(L/f'figures/ch12/fig-{name}.tex'),
                        'chapter 12 plot placement '+name)
            require('tables/ch12/tab-timing' in wrappers,'chapter 12 timing table')
        guide = [(number,path) for number,path in
                 re.findall(r'\\bookdiagram\{([^}]+)\}\{([^}]+)\}',read(L/'schematics.tex'))
                 if path.startswith(chapter+'/')]
        require(len(guide)==4 and len({path for _,path in guide})==4 and
                all(path in chapter_figures and number==f'{n}.{chapter_figures.index(path)+1}'
                    for number,path in guide), f'chapter {n} diagram guide numbers')
    counts.update(exercises=len(ex),solutions=len(sol))
    bib=read(L/'shared/bibliography/references.bib')
    keys=set(re.findall(r'@\w+\{([^,]+),',bib))
    cited=set(k.strip() for group in re.findall(r'\\cite[pt]?\{([^}]+)\}',text) for k in group.split(','))
    require(cited==keys,sorted(cited^keys))
    counts['references']=len(keys)
    coverage=defaultdict(list)
    for n in P['developed_chapters']:
        chapter=f'ch{n:02d}'
        scripts=A/chapter/'01_main-chapter-code'
        for row in csv_rows(chapter+'_listing_index.csv'):
            src=row['source']; f=scripts/src; name=row['wrapper']
            lo,hi=[int(row[k]) for k in ['firstline','lastline']]
            require(f.read_bytes()==(L/'shared/code'/chapter/src).read_bytes(),src)
            w=read(L/name)
            require(name[:-4] in wrappers and wrappers[name[:-4]].split('/')[-1].startswith(row['section'].split('.')[1].zfill(2)+'-'),name)
            for expected in [r'\lstinputlisting','style=python','firstline='+str(lo)+',','lastline='+str(hi)+',','firstnumber='+str(lo)+',','caption={','label={'+row['label']+'}',f'{{shared/code/{chapter}/{src}}}']:
                require(expected in w,(name,expected))
            coverage[f]+=list(range(lo,hi+1))
        files=sorted(scripts.glob('step_*.py'))
        require(len(files)==P['sections_per_chapter'],chapter)
        for f in files:
            require(coverage[f]==list(range(1,len(read(f).splitlines())+1)),f.name)
    require(dict(counts)==P['counts'],(counts,P['counts']))
    return dict(status='PASS',release=P['version'],sections=len(active),reader_files=len(coverage),reader_lines=sum(map(len,coverage.values())),counts=dict(counts),wrapper_count=len(wrappers),owners=wrappers)


if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
