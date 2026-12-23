"""Check the arithmetic in the twenty-six diagram pairs with the Python standard library."""
from fractions import Fraction as Q
from math import exp
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT / "book/saim" / "latex_book_skeleton"
pairs = re.findall(r"\\bookdiagram\{(.*?)\}\{(.*?)\}", (BOOK/"schematics.tex").read_text())
assert len(pairs) == len(set(pairs)) == 52
for number, name in pairs:
    assert (BOOK / "figures" / (name + ".tex")).exists()
assert [p[0] for p in pairs] == ['I.3', '1.13', '1.12', '1.17', '1.14', '1.20', '2.5', '2.16', '2.9', '2.12', '1.8', '2.20', '3.7', '3.9', '3.16', '3.20', '4.1', '4.3', '4.10', '4.12', '5.13', '5.12', '5.15', '5.20', '6.4', '6.17', '6.10', '6.12', '7.3', '7.6', '7.14', '7.20', '8.7', '8.10', '8.17', '8.18', '9.9', '9.10', '9.12', '9.14', '10.3', '10.5', '10.6', '10.8', '11.3', '11.5', '11.7', '11.9', '12.2', '12.3', '12.4', '12.5']

# 1. The slope assumes an unchanged selected set.
x, y = Q(3,5), Q(1,5)
mix = lambda a: (2*a+6*y)/(a+y)
assert mix(y) == 4 and mix(x) == 3
assert (2-mix(x))/(x+y) == Q(-5,4)
assert 2*x/x == 2*(x+1)/(x+1) == 2
a, b = (2,2), (6,1)
g, h = Q(9,17), Q(8,17)
def blend(rows, gates):
    return tuple(sum(w*v for w,v in zip(gates,col)) for col in zip(*rows))
correct = blend([a,b],[g,h])
assert correct == (Q(66,17),Q(26,17))
assert correct == tuple(u + Q(8,17)*(v-u) for u,v in zip(a,b))

# 2. Dispatch by expert and restore each original token and slot.
trace = json.loads((ROOT/"book/saim/reference/raw/ch01/tiny_routing.json").read_text())
calls = [(expert,t,j) for t,row in enumerate(trace["ids"],1) for j,expert in enumerate(row,1)]
assert [(t,j) for expert,t,j in sorted(calls)] == [
    (1,1),(3,1),(2,1),(3,2),(1,2),(4,1),(2,2),(4,2)]
assert blend([b,a],[h,g]) == correct
assert blend([a,b],[h,g]) == (Q(70,17),Q(25,17))

# 3. The same two numbers can fit the wrong axis. Ranking and weighting can differ.
assert tuple((u+v)*w for u,v,w in zip(a,b,[g,h])) == (Q(72,17),Q(24,17))
s = [90,20,80,10]
top = lambda v: sorted(range(len(v)),key=v.__getitem__,reverse=True)[:2]
assert top(s) == [0,2]
for bonus in (65,66):
    adjusted = [u+v for u,v in zip(s,[0,bonus,-10,0])]
    i,j = top(adjusted)
    assert (i,j) == (0,1) and Q(s[j],s[i]+s[j]) == Q(2,11)
    wrong = Q(adjusted[j],adjusted[i]+adjusted[j])
    assert (wrong==Q(17,35)) == (bonus==65)

# 4. Positions change even when the token lookup is identical.
alphabet = " .\nabcdefghijklmnopqrstuvwxyz"
assert [alphabet.index(c) for c in "ada"] == [3,6,3]
p0,p1,p2 = (1,0),(0,-1),(-1,2)
a_token = (2,-1)
add = lambda a,b: tuple(u+v for u,v in zip(a,b))
sub = lambda a,b: tuple(u-v for u,v in zip(a,b))
assert sub(add(a_token,p2),add(a_token,p0)) == sub(p2,p0) == (-2,2)
assert ("ada"+"m")[-3:] == "dam" and add((0,3),p1) != add((0,3),p0)

# 5. Query 2 retains three keys. A feature gate is not a probability.
assert sum([Q(1,3)]*3)*2 == 2 and sum([Q(1,4)]*3)*2 == Q(3,2)
assert [round(2*x/(1+exp(-x)),3) for x in [-1,0,1]] == [-0.538,0,1.462]

# 6. Distinguish distinct weights accessed by a batch from projection work.
for rows, expected in [(trace["ids"],2048),([[0,2]]*4,1024)]:
    assert sum(map(len,rows))*512 == 4096
    assert len({expert for row in rows for expert in row})*512 == expected
assert [(3*32*h*e,3*32*h*k) for h,e,k in [(64,1,1),(32,4,2),(16,4,2)]] == [
    (6144,6144),(12288,6144),(6144,3072)]

# 7. The gate has the same limit on the two sides of a tie.
def sigmoid(a):
    return 1/(1+exp(-a))

u = sigmoid(1)
p = sigmoid(2)/(u+sigmoid(2))
q = 1-p
assert top([1,1,2,-6]) == [2,0]
assert top([1,1.01,2,-6]) == [2,1]
assert round(q,5) == 0.45355 and round(q*u,5) == 0.33157

# 8. One step in logit space and the copy gradient sum.
new_a, new_b = 2+2*u*p*q*(1-sigmoid(2)), 1-2*u*p*q*(1-u)
new_p = sigmoid(new_a)/(sigmoid(new_a)+sigmoid(new_b))
assert round(new_p,5) == 0.55442
assert round(-2*u*(new_p-p),5) == -0.01165
assert 2*p-p+(2*q-q) == 1

# 9. A nonwinning logit participates in the denominator.
def winner_feature(t):
    return u*exp(2)/sum(exp(v) for v in (2,-1,t,-2))

derivative = -winner_feature(1)*exp(1)/sum(exp(v) for v in (2,-1,1,-2))
assert round(derivative,5) == -0.13042
assert round(winner_feature(1.01),5) == 0.50779

# 10 and 11. Keep a separate counter for each window and expert.
def accepted(rows,c,window):
    counts = {}
    result = []
    for n,row in enumerate(rows):
        for e in row:
            group = n//window, e
            rank = counts.get(group,0)
            result.append(rank < c)
            counts[group] = rank+1
    return [i for i,keep in enumerate(result) if keep]

kept = accepted([[i] for i in [0,1,2,1,0,1]],2,6)
assert kept == list(range(5)) and 8-len(kept) == 3
four = [[1,3],[0,2],[1,2],[1,3]]
assert accepted([r[:1] for r in four],2,4) == [0,1,2]
assert accepted(four,2,4) == [0,1,2,3,4,5,7]
assert Q(3,10)*4 == Q(6,5)

# 12. One common shift preserves the ranking but changes the mixture.
assert round((3-2*u)*u,5) == 1.12428
assert round((3-2*p)*u,5) == 1.39420

# 13. Pooling windows changes two of the accepted requests.
six = four+[[1,0],[3,2]]
local = accepted(six,1,3)
pooled = accepted(six,2,6)
assert len(local) == len(pooled) == 8
assert set(local)-set(pooled) == {6,11}
assert set(pooled)-set(local) == {4,5}
assert 2*Q(7,10) == Q(14,10) and 2*Q(9,10) == Q(18,10)

# 14. Recover a gate from a request ID, never a slot address.
assert 9 in local and 8 not in local and not {4,5} & set(local)
n,j = divmod(9,2)
address = 4*(n//3)+six[n][j]
assert (n,j,address) == (4,1,4)
assert divmod(address,2) == (2,0)
assert round(0.1*u,7) == 0.0731059 and 0.51*u > 0.1*u

# 15. A signal for an unselected expert.
p = [Q(x,8) for x in [4,2,1,1]]
f = [Q(1,2),Q(1,2),0,0]
dot = sum(x*y for x,y in zip(p,f))
gradient = [x*(y-dot) for x,y in zip(p,f)]
assert sum(gradient)==0 and gradient[2]==Q(-3,64) and dot*4==Q(3,2)
# 16. Equal totals need not give the same service within each window.
blocks = [[0,1]]*4 + [[2,3]]*4
assert len(accepted(blocks,2,4)) == 8
assert len(accepted(blocks[::2]+blocks[1::2],2,4)) == 16
import csv
with (ROOT/'book/saim/reference/ch07/switch.csv').open() as stream:
    traced = [r for r in csv.DictReader(stream) if r['served_changed']=='1']
assert [int(r['position']) for r in traced]==[4,12] and all(r['window']=='1' for r in traced)
assert [int(r['ids_changed']) for r in traced]==[1,0]
assert round(float(traced[1]['actual'])-float(traced[1]['fixed']),5)==.03706
# 17. Rank with the adjustment and combine with the raw scores.
raw = [Q(i,10) for i in (6,3,2,1)]
rank = list(raw)
rank[2] += Q(2,10)
ids = sorted(range(4), key=rank.__getitem__, reverse=True)[:2]
assert ids == [0,2]
def output(scores):
    a,b = (scores[i] for i in ids)
    return 2+1+4*a/(a+b),3-1+8*b/(a+b)
assert output(raw) == (6,4) and output(rank) == (Q(27,5),Q(26,5))
# 18. ID 1 has the second gate. Averaging the losses does not undo the swap.
with (ROOT/'book/saim/reference/ch08/decoder.csv').open() as stream:
    examples=list(csv.DictReader(stream))
row=examples[2]
assert [int(row[k]) for k in ('window','position','first','second')]==[0,2,2,1]
g=1-float(row['gate'])
assert round(2*g,5)==0.91490 and round(2*(1-g),5)==1.08510
assert len(examples)==128
mean=lambda key:sum(float(r[key]) for r in examples)/len(examples)
assert round((mean('both')+mean('swapped'))/2,7)==0.2814494
assert round(mean('baseline'),7)==0.2812544

# 19. The selection bias leaves the gates fixed between changes of ID.
raw = [60, 50, 40, 20]  # hundredths
assert top(raw) == [0, 1]


def gates_for(scores, selected):
    total = sum(scores[i] for i in selected)
    return tuple(Q(scores[i], total) for i in selected)


for d, wrong in [(12, (Q(26, 51), Q(25, 51))), (14, (Q(27, 52), Q(25, 52)))]:
    rank = [raw[0]-d, raw[1], raw[2]+d, raw[3]]
    ids = top(rank)
    assert ids == [2, 1]
    gates = gates_for(raw, ids)
    assert gates == (Q(4, 9), Q(5, 9))
    assert gates_for(rank, ids) == wrong and sum(wrong) == sum(gates) == 1
    assert blend([(9,), (0,)], gates) == (4,)
    assert blend([(9,), (0,)], wrong)[0] == 9*wrong[0] != 4

# 20. A quota hides demand. A total over two updates hides an oscillation.
requests = [8, 2, 1, 1]
served = [min(x, 2) for x in requests]
target = Q(sum(requests), len(requests))
assert target == 3 and served == [2, 2, 1, 1]
assert [e for e in range(4) if served[e] < target < requests[e]] == [0]


def peak_ratio(counts):
    return Q(max(counts)*len(counts), sum(counts))


bias = (0, 0)  # hundredths
history = []
for expected in [(2, 0), (0, 2), (2, 0)]:
    scores = add((51, 49), bias)
    counts = (2, 0) if scores[0] > scores[1] else (0, 2)
    assert scores[0] != scores[1] and counts == expected
    assert peak_ratio(counts) == 2
    history.append(counts)
    # With a target of one and counts of zero or two, 1 - x is the sign.
    bias = add(bias, tuple(2*(1-x) for x in counts))
    if len(history) == 2:
        assert bias == (0, 0)
assert peak_ratio(add(history[0], history[1])) == 1


# 21. A shared expert is twice as wide as a routed expert.
width, routed, shared, selected = 512, 16, 2, 2
all_hidden = routed*512 + shared*1024
active_hidden = selected*512 + shared*1024
assert (all_hidden, active_hidden) == (10_240, 3072)
assert Q(active_hidden, all_hidden) == Q(3, 10) != Q(4, 18)
sparse_blocks = [i for i in range(6) if i >= 1]
assert len(sparse_blocks)*selected == len(sparse_blocks)*shared == 10
assert 3*width*active_hidden == 4_718_592

# 22. Rejection changes only the routed contribution.
residual, shared_value, weighted = 3, -1, [0, 5]
branch = shared_value + sum(weighted)
assert residual + branch == 7
assert residual + (residual + branch) == 10
assert residual + shared_value == 2
positions = 2*8
assert positions == 16 and positions*2 == 32
assert positions*29 == 464

# 23. Match the projections and the data seen by both runs.
width, routed, shared, k, experts = 16, 16, 32, 2, 4
dense = 3*width*64
active = 3*width*(shared + k*routed)
stored = 3*width*(shared + experts*routed)
assert dense == active == 3072
assert stored == 4608 and stored - dense == 1536
assert width*experts == 64
words = range(4)
held = {(i,j,(i+j)%4) for i in words for j in words}
train = {(i,j,k) for i in words for j in words for k in words} - held
for x,y in [(0,1),(0,2),(1,2)]:
    for split in (train, held):
        assert len({(s[x], s[y]) for s in split}) == 16
assert len(train)*12*4 == 2304 and len(held)*12 == 192

# 24. Apply each window's quota before adding the counts.
def window_counts(rows):
    demand = [0]*4
    served = [0]*4
    no_route = 0
    for requests in rows:
        admitted = 0
        for expert in requests:
            demand[expert] += 1
            if demand[expert] <= 2:
                served[expert] += 1
                admitted += 1
        no_route += admitted == 0
    return demand, served, sum(demand) - sum(served), no_route

first = window_counts([(0,1)]*3 + [(0,2)])
second = window_counts([(2,3)]*3 + [(3,1)])
assert first == ([4,3,1,0], [2,2,1,0], 3, 1)
assert second == ([0,1,3,4], [0,1,2,2], 3, 1)
assert [a+b for a,b in zip(first[0], second[0])] == [4]*4
assert [a+b for a,b in zip(first[1], second[1])] == [2,3,3,2]
assert Q(first[2]+second[2], 16) == Q(3,8)
assert Q(first[3]+second[3], 8) == Q(1,4)
assert window_counts([(0,1),(2,3)]*2) == ([2]*4, [2]*4, 0, 0)

# 25. Recompute the first four prefixes using the saved Chapter 11 checkpoint.
sys.path.insert(0, str(ROOT / "book/saim/ch11/01_main-chapter-code"))
from positions import ARMS, REF, Trial, decode, load, split

bias_arm = next(a for a in ARMS if a.name == "bias")
weights, bias = load(REF, 17, bias_arm)
prefixes = [s[:9] for s in split()[1][:4]]
assert decode(prefixes[0]) == "ada sees "
lengths, steps = [], []
for _ in range(4):
    n = len(prefixes[0])
    lengths.append(n)
    trial = Trial(bias_arm, weights, bias).run(prefixes, [bytes(n)]*4)
    metrics = trial.metrics[1]
    steps.append({k: metrics[k][n-1::n] for k in ("ids", "served", "gates")})
    used = [sum(i in seq for seq in metrics["served"][:n]) for i in range(4)]
    assert used == [[5,6,4,3], [6,6,4,4], [6,6,5,4], [6,6,5,5]][n-9]
    for i, logits in enumerate(trial.logits[n-1::n]):
        prefixes[i] += bytes([max(range(len(logits)), key=logits.__getitem__)])
assert decode(prefixes[0]) == "ada sees dog."
assert sum(lengths) == 42 and lengths[0]+len(steps)-1 == 12
assert steps[1]["served"][0] == [3,0]
assert steps[2]["ids"][0] == [2,0] and steps[2]["served"][0] == [2]

# 26. Group the admitted rows, retaining the original slot even after rejection.
step = steps[2]
groups = [[] for _ in range(4)]
for i, choices in enumerate(step["ids"]):
    for j, expert in enumerate(choices):
        if expert in step["served"][i]:
            groups[expert].append((i,j))
assert [len(g) for g in groups] == [1,0,3,2]
assert groups == [[(1,1)], [], [(0,0),(1,0),(3,0)], [(2,1),(3,1)]]
assert step["served"][2] == [3] and step["ids"][2] == [2,3]
row, slot = groups[3][0]
gate = step["gates"][row][step["ids"][row][slot]]
assert round(gate, 3) == 0.424 and round(10*gate, 2) == 4.24
assert 10*(gate/gate) == 10

print("PASS | 52 diagram sources and 26 paired worked examples")
