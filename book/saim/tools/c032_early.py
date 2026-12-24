"""Run and independently replay the five early C032 controls into a new directory."""
import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
BOOK = TOOLS.parent
ROOT = BOOK.parents[1]
CHAPTERS = [2, 4, 7, 8, 9]
PLAN = ROOT / 'reports/C032/early/protocol.md'
ENV = dict(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')


def sources():
    from c032_records import digest
    files = [PLAN, TOOLS/'window_overlap.py', TOOLS/'audit_training.py', TOOLS/'audit_frozen.py',
             TOOLS/'plot_ch05.py', TOOLS/'compare_split.py', TOOLS/'compare_balance.py']
    files.extend(TOOLS / f'c032_{name}.py' for name in ('early', 'families', 'records', 'router'))
    for n in range(2, 10):
        chapter = f'ch{n:02d}'
        folder = BOOK / chapter / '01_main-chapter-code'
        files.extend(folder.glob('step_*.py'))
        files.append(folder/'moefs_display.py')
        if n in CHAPTERS:
            files.extend([folder/'experiments.py', TOOLS/f'plot_{chapter}.py'])
    for path in ('ch02/metrics.json', 'ch02/weights.pt', 'ch07/training.csv',
                 'ch08/decoder.csv', 'ch09/rates.csv', 'ch09/runs.csv'):
        files.append(BOOK / 'reference' / path)
    return {str(file.relative_to(ROOT)): digest(file) for file in sorted(set(files))}


def worker(chapter, folder):
    import torch
    from c032_records import REF, digest, put, require
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    torch.use_deterministic_algorithms(True)
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, 'CPU thread count')
    require(digest(REF/'ch02/weights.pt') ==
            'c493a26bc6ab9794d7c74759694330c6584474f8afe1e2c53069779040be10e0',
            'unrecognized dense checkpoint')
    sys.path.insert(0, str(BOOK/f'ch{chapter:02d}/01_main-chapter-code'))
    driver = importlib.import_module('experiments')
    folder.mkdir(parents=True, exist_ok=False)
    summary = driver.run_c032(folder)
    require(summary['cells'] and len(summary['cells']) == len(set(summary['cells'])),
            'missing or duplicated cells')
    put(folder/'summary.json', summary)
    plot = importlib.import_module(f'plot_ch{chapter:02d}')
    plot.plot_c032(summary, folder)


def run(out):
    import matplotlib
    import torch
    from c032_records import digest, put, require
    out.mkdir(parents=True, exist_ok=False)
    before = sources()
    manifest = dict(base='4e8b4914854a04e77f895587822da2c32d46ab36', sources=before,
                    protocol='reports/C032/early/protocol.md',
                    environment=dict(python=platform.python_version(), os=platform.system(),
                                     release=platform.release(), arch=platform.machine(),
                                     torch=str(torch.__version__), matplotlib=matplotlib.__version__,
                                     device='cpu', threads=1, interop=1, dtype='float64',
                                     fixture='chapter 2 weights stored as float32'),
                    chapters={})
    for n in CHAPTERS:
        label = f'ch{n:02}'
        for phase in ('first', 'replay'):
            target = out/phase/label
            print(label, phase, flush=True)
            subprocess.run([sys.executable, '-B', __file__, str(target), '--chapter', str(n)],
                           check=True, cwd=ROOT, env={**os.environ, **ENV})
            files = {p.name: digest(p) for p in sorted(target.iterdir())}
            if phase == 'first':
                first = files
                cells = json.loads((target/'summary.json').read_text())['cells']
                choice = random.Random(3200+n).choice(cells)
            else:
                require(files == first, f'{label} did not replay exactly')
        manifest['chapters'][label] = dict(cells=cells, draw_seed=3200+n, random_cell=choice,
                                           all_cells_replayed=True, files=first)
    require(sources() == before, 'source changed during review')
    put(out/'first/manifest.json', manifest)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('The reader programs require assertions for their internal checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--chapter', type=int, choices=CHAPTERS,
                        help='one worker only, for inspection without a second pass')
    args = parser.parse_args()
    os.environ.update(ENV)
    if args.chapter:
        worker(args.chapter, args.destination)
    else:
        run(args.destination.resolve())
