"""Rebuild and verify the two queue traces in Chapter 7 with Python 3.12+."""
import csv
import json
import math
import sys
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / 'book/saim'
sys.path.insert(0, str(ARTIFACTS / 'tools'))
from audit_training import ARMS, evaluate, initial, prepare, weights


def decision(value):
    ids, factors = value
    return dict(ids=ids, keep=[scale != 0 for scale in factors])


def verify():
    with (ARTIFACTS/'reference/ch07/training.csv').open(newline='') as stream:
        reference = {(r['run'], int(r['step'])): r for r in csv.DictReader(stream)
                     if r['split'] == 'train'}
    w = weights()
    panel = prepare(w)[0]
    assert len(panel) == 128
    events = {}
    for arm in ['balance', 'both']:
        router = initial()
        previous, last, lm = None, [], 0.0
        for step in range(21):
            row, grad, choices = evaluate(router, panel, w, *ARMS[arm])
            ref = reference[arm, step]
            assert all(math.isclose(value, float(ref[key]), rel_tol=0, abs_tol=1e-12)
                       for key, value in row.items())
            state = dict(counts=[row[f'm{e}'] for e in range(4)], drops=row['dropped'])
            if previous is not None and previous['drops'] != state['drops']:
                changes = [
                    dict(window=n//16, position=n%16, old=decision(left), new=decision(right))
                    for n, (left, right) in enumerate(zip(last, choices, strict=True))
                    if left != right]
                events[f'{arm}_{step}'] = dict(before=previous, after=state,
                                                delta_lm=row['lm'] - lm, changes=changes)
            previous, last, lm = state, choices, row['lm']
            router = [[x - 0.1*y for x, y in zip(line, g)]
                      for line, g in zip(router, grad)]
    assert list(events) == ['balance_5', 'balance_11', 'both_8', 'both_10', 'both_15']
    left, right = events['balance_5'], events['both_8']
    assert left['before'] == right['before'] == dict(counts=[38, 90, 66, 62], drops=34)
    assert left['after'] == right['after'] == dict(counts=[39, 89, 66, 62], drops=33)
    assert format(left['delta_lm'], '.5e') == '-3.72649e-06'
    assert format(right['delta_lm'], '.5e') == '2.87918e-04'
    assert right['changes'] == events['balance_11']['changes']
    a, = left['changes']
    b, c = right['changes']
    assert [(r['window'], r['position']) for r in (a,b,c)] == [(0,10), (1,4), (1,12)]
    assert a['old']['ids'] == b['old']['ids'] == (2,1)
    assert a['new']['ids'] == b['new']['ids'] == (2,0)
    assert c['old']['ids'] == c['new']['ids'] == (3,1)
    assert a['old']['keep'] == c['old']['keep'] == [True,False]
    assert b['old']['keep'] == a['new']['keep'] == b['new']['keep'] == c['new']['keep'] == [True,True]
    return events


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
