# SPDX-License-Identifier: Apache-2.0
"""Inspect the diagnostic pass counters separately from wall-time trials."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

DATA = Path(__file__).resolve().parent / 'evidence' / 'profile.json'


def require(truth, detail):
    if not truth:
        raise ValueError(detail)


def value(rows, key, factor=1):
    values = [row[key] for row in rows]
    if None in values:
        return None
    return statistics.median(values) / factor


def series(doc):
    for group, batch in doc.items():
        require(batch['mode'] == 'diag' and batch['passed'], group)
        labels = batch['backends']
        count = batch['frames']
        require(count > 0 and batch['rounds'] > 0 and len(labels) == len(set(labels)), group)
        expected = [(case, i, b) for case in batch['cases'] for i in range(batch['rounds'])
                    for b in (labels if i % 2 == 0 else labels[::-1])]
        require(expected and len(batch['runs']) == len(expected), group)
        grouped = defaultdict(list)
        for row, (case, i, label) in zip(batch['runs'], expected):
            scene, n, *tail = case.split(':')
            require((row['scene'], row['count'], row['solver'], row['backend'], row['round']) ==
                    (scene, int(n), (tail or ['pgs'])[0], label, i), row['log'])
            require(row['passed'] and row['exit'] == 0 and not row['validation'], row['log'])
            m = row['metrics']
            require(all(math.isfinite(x) and x >= 0 for x in m.values() if x is not None), row['log'])
            calls, timed = m['submissions'], m['timed']
            require(0 <= timed <= calls and int(timed) == timed and int(calls) == calls, row['log'])
            require((m['gpu_us'] is not None) == (timed == calls and calls > 0), row['log'])
            require(m['submits_per_frame'] == (calls / count if calls else None), row['log'])
            grouped[case, label].append(m)
        for (case, label), rows in grouped.items():
            yield dict(group=group.split('/')[-1], case=case, backend=label, n=len(rows),
                       warmup=batch['warmup'], frames=count, submits=value(rows, 'submits_per_frame'),
                       timed=int(sum(row['timed'] for row in rows)), total=int(sum(row['submissions'] for row in rows)),
                       gpu_us=value(rows, 'gpu_us'), wait_us=value(rows, 'wait_us'),
                       peak_device_MiB=value(rows, 'device_B', 2**20), peak_mapped_MiB=value(rows, 'mapped_B', 2**20))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--group', help='e.g. impact')
    p.add_argument('--case', help='substring of scene:count[:solver]')
    p.add_argument('--backend', action='append', help='repeat to show multiple builds')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    rows = list(series(json.loads(DATA.read_bytes())))
    require(rows, 'empty profile')
    if args.verify:
        print('Verified', sum(r['n'] for r in rows), 'diagnostic processes.',
              sum(r['timed'] for r in rows), 'timed of', sum(r['total'] for r in rows), 'submissions.')
        return
    print('\t'.join(rows[0].keys()))
    matches = 0
    for row in rows:
        if (args.group and row['group'] != args.group or args.case and args.case not in row['case']
                or args.backend and row['backend'] not in args.backend):
            continue
        matches += 1
        print('\t'.join('NA' if x is None else f'{x:.3f}' if isinstance(x, float) else str(x)
                        for x in row.values()))
    require(matches, 'no matching profiles')


if __name__ == '__main__':
    main()
