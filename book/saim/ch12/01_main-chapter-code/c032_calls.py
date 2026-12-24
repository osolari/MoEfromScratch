"""Count work at the prediction frontier and in a complete greedy call."""
from hashlib import sha256
from itertools import combinations, product
import gzip
import json
from pathlib import Path
from random import Random

from decoder import Decoder
from source import ABC, E, PREVIOUS, REF, SEEDS, checkpoint, prompts, split
from step_01_generate import generate
from step_03_cost import macs
from step_04_traffic import exchange

CELLS = list(product(SEEDS, (1,4,16), (4,6)))


class Counted(Decoder):
    def __init__(self, state):
        super().__init__(state)
        self.steps = []

    def push(self, x, state):
        logits, routes = super().push(x, state)
        self.steps.append(dict(n=state.n, tokens=x, routes=routes))
        return logits, routes


def account(events):
    rows = [route for event in events for route in event['routes']]
    result = dict(positions=len(rows), requests=2*len(rows),
                  accepted=sum(len(r['served']) for r in rows),
                  macs=sum(macs(event['n'], len(r['served']))
                           for event in events for r in event['routes']), placement=[])
    for local in combinations(range(E), 2):
        _, work, volume = exchange(events, local)
        sends = {(t, i, int(e not in local)) for t, event in enumerate(events)
                 for i,r in enumerate(event['routes']) for e in r['served']
                 if i%2 != int(e not in local)}
        result["placement"].append(dict(local=local, work=work, bytes=volume,
                                        combined_bytes=len(sends)*64))
    return result


def cell(seed, batch, length):
    start = prompts(batch)
    attempts = {}
    for name, cache in [('cache',True),('replay',False)]:
        model = Counted(checkpoint(seed))
        frontier = []
        texts = generate(model, start, length, cache, frontier)
        attempts[name] = dict(full=account(model.steps), trace=model.steps)
        if cache:
            final = texts
            choices = frontier
        elif final != texts or any(a[k] != b[k] for a,b in zip(choices, frontier, strict=True)
                                   for k in ('routes','chosen','logits')):
            raise ValueError("Cache changed a prediction")
    train, valid = split()
    sets = [{''.join(ABC[c] for c in row) for row in group} for group in (train,valid)]
    labels = ['held_out' if s[:13] in sets[1] else 'train' if s[:13] in sets[0] else 'other'
              for s in final]
    return dict(seed=seed, batch=batch, length=length, prompts=start, texts=final,
                classification=labels, frontier=account(choices), **attempts)


def run(folder, replay=False):
    index = Random(309).randrange(len(CELLS))
    path = folder/'calls.jsonl.gz'
    encode = lambda r: json.dumps(r, sort_keys=True, separators=(',',':'), allow_nan=False).encode()
    if replay:
        with gzip.open(path) as f:
            saved = list(f)[index].strip()
        if encode(cell(*CELLS[index])) != saved:
            raise ValueError("Inference replay mismatch")
        with (folder/'replay.json').open('x') as f:
            json.dump(dict(key=CELLS[index],sha256=sha256(saved).hexdigest(),matched=True),f,indent=2)
        return
    folder.mkdir(parents=True,exist_ok=False)
    path.write_bytes(gzip.compress(b''.join(encode(cell(*args))+b'\n' for args in CELLS),mtime=0))
    base = PREVIOUS.parents[1]
    files = [REF/'states'/f'{s}_bias.json.gz' for s in SEEDS]
    files += [REF/'valid.bin',REF/'train.bin',PREVIOUS/'engine.py',PREVIOUS/'step_02_data.py']
    files += list(Path(__file__).parent.glob('*.py'))
    manifest = dict(backend='scalar CPU', dtype='binary64', threads=1, keys=CELLS,
                    raw_sha256=sha256(path.read_bytes()).hexdigest(),
                    sources={str(p.relative_to(base)):sha256(p.read_bytes()).hexdigest()
                             for p in sorted(files)})
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
