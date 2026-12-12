"""Reproduce the narrow dips in Figure 4(b) and remove their two extra nodes.

Run this script from the statcheck directory or supply its path with --tables.
The two comparison rules and all other grid values are held fixed.
"""
import argparse
from pathlib import Path
import sys
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--tables', type=Path, default=Path(__file__).resolve().parent)
args = parser.parse_args()
root = args.tables.resolve()
sys.path.insert(0, str(root))
from staircase import evaluate

nodes = [2.23, 2.968465]
params = (-0.70, -0.09, 0.37)
with np.load(root.parent / 'core/refined.npz') as a:
    s = a['gs']
    target = s[0] + a['f'][np.flatnonzero(a['alpha'] == 1e5).item()]
    full = ('0.5', target, 0.5*s[0] + 0.5*s + a['gt'], a['knee'])
with np.load(root / 'moments/moments_refined.npz') as w:
    band = ('wide', w['target'], w['low_null'], w['knees'])

for name, target, null, knees in [full, band]:
    original = np.genfromtxt(root / f'refined_{name}_staircase_cells.csv',
                             delimiter=',', names=True)
    inserted = np.isin(knees, nodes)
    assert inserted.sum() == len(nodes)
    report = []
    for remove in [False, True]:
        keep = ~inserted if remove else np.ones_like(inserted)
        grid = knees[keep]
        summary, rows = evaluate(target, null[keep], grid, np.arange(5, 402, 2),
                                 np.argmin(abs(grid-3.45)), params, 50.)
        values = np.array([r['size_bound'] for r in rows])
        if not remove:
            np.testing.assert_allclose(values, original['size_bound'], rtol=0, atol=1e-11)
        report.append([summary[k] for k in ['b_pivot', 'size_bound', 'power']])
        print(f"{name}, {'merged' if remove else 'original'} intervals, "
              f"maximum {summary['size_bound']:.9%}, power {summary['power']:.9%}")
        for pos in nodes:
            j = np.searchsorted(grid, pos) - 1
            print(f"  [{grid[j]:.8f}, {grid[j+1]:.8f}]  {values[j]:.9%}")
            if remove:
                assert values[j] >= min(values[j-1], values[j+1])
            else:
                assert values[j] < min(values[j-1], values[j+1])
    np.testing.assert_allclose(report[0], report[1], rtol=0, atol=1e-11)
