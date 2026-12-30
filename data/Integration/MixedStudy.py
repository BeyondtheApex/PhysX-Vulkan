# SPDX-License-Identifier: Apache-2.0
"""Extract conservative geometric and kinematic observations from MixedBench.

Only the recorded state is inspected. Distances are not contact decisions.
This tool does not modify the acceptance criteria in the original executable.
"""
import argparse
from collections import defaultdict
import hashlib
from itertools import combinations, combinations_with_replacement
import json
import math
from pathlib import Path
import runpy
import struct

HERE = Path(__file__).resolve().parent
probe = runpy.run_path(str(HERE / 'Trajectories.py'))
require = probe['require']
COLUMNS = ['x', 'y', 'z', 'vx', 'vy', 'vz', 'angular_speed', 'volume_ratio',
           'min_sheet_y', 'min_particle_y', 'peak_particle_speed', 'nearest_particle_center']


def determinant(p):
    """Signed determinant for the unit reference tetrahedron in MixedBench."""
    a, b, c = (tuple(p[i+j]-p[j] for j in range(3)) for i in (3, 6, 9))
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) + a[1]*(b[2]*c[0]-b[0]*c[2])
            + a[2]*(b[0]*c[1]-b[1]*c[0]))


def extract(path, count, frames):
    require(count in (256, 1024, 2048) and frames > 0, 'unexpected mixed scene')
    shape = probe['layout']('mixed', count)
    block = struct.Struct('<%df' % sum(n for _, n in shape))
    require(path.stat().st_size == frames*block.size, 'trajectory length')
    digest = hashlib.sha256()
    values = []
    with path.open('rb') as stream:
        for _ in range(frames):
            raw = stream.read(block.size)
            digest.update(raw)
            source = block.unpack(raw)
            require(all(map(math.isfinite, source)), 'nonfinite mixed data')
            i = 0
            fields = {}
            for label, size in shape:
                fields[label] = source[i:i+size]
                i += size
            ball = fields['ball.p']
            p, v = fields['particles.p'], fields['particles.v']
            values.append([*ball, *fields['ball.v'], math.hypot(*fields['ball.omega']),
                           determinant(fields['volume.p']), min(fields['sheet.p'][1::3]),
                           min(p[1::3]), max(math.hypot(*v[j:j+3]) for j in range(0, len(v), 3)),
                           min(math.dist(ball, p[j:j+3]) for j in range(0, len(p), 3))])
        require(not stream.read(1), 'trailing bytes')
    return dict(trace=digest.hexdigest(), frames=frames, count=count, columns=COLUMNS, rows=values)


def measures(sequences):
    require(bool(sequences), 'missing samples')
    for seq in sequences:
        require(seq['columns'] == COLUMNS and seq['frames'] > 0 and
                seq['frames'] == len(seq['rows']), 'layout or size')
        require(all(len(r) == len(COLUMNS) and all(map(math.isfinite, r))
                    for r in seq['rows']), 'bad samples')
    require(len({(s['count'], s['frames']) for s in sequences}) == 1,
            'different sizes or frame windows')
    all_rows = [r for seq in sequences for r in seq['rows']]
    final = [s['rows'][-1] for s in sequences]
    tail = [r for seq in sequences for r in seq['rows'][-128:]]
    def extent(rows, col):
        vals = [t[COLUMNS.index(col)] for t in rows]
        return [min(vals), max(vals)]
    return dict(runs=len(sequences), frames=len(all_rows), end_y=extent(final, 'y'),
                end_particle_speed=extent(final, 'peak_particle_speed'),
                min_y=extent(all_rows, 'y')[0], min_particle_y=extent(all_rows, 'min_particle_y')[0],
                volume_ratio=extent(all_rows, 'volume_ratio'),
                peak_ball_speed=max(math.hypot(*r[3:6]) for r in all_rows),
                tail_peak_ball_speed=max(math.hypot(*r[3:6]) for r in tail),
                tail_y=extent(tail, 'y'), end_nearest_particle=extent(final, 'nearest_particle_center'))


def verify(doc):
    results = defaultdict(list)
    identities = set()
    for trial in doc['runs']:
        name = trial['backend']
        index = name, trial['round']
        require(index not in identities, 'duplicate run')
        identities.add(index)
        seq = trial['observations']
        require(seq['frames'] == trial['frames'] == 1008 and seq['count'] == 256
                and trial['trace'] == seq['trace'] and trial['gpu'] == 1 and
                trial['exit'] == 0 and not trial['validation'], 'capture did not complete')
        state, = trial['state']
        fields = dict(part.split('=', 1) for part in state.split()[1:])
        require(int(fields['particles']) == seq['count'], 'particle count')
        for key, col in [('ballY', 'y'), ('vmax', 'peak_particle_speed'), ('minY', 'min_particle_y')]:
            # Compare derived double-precision lengths against printed FP32 logs.
            # This is a consistency check, not a physical tolerance.
            observed = seq['rows'][-1][COLUMNS.index(col)]
            require(math.isclose(observed, float(fields[key]), rel_tol=3e-7, abs_tol=1e-12),
                    'record and printed endpoint disagree')
        results[name].append(seq)
    require(identities == {(b, i) for b in ('cuda', 'main', 'raw', 'health', 'wide')
                           for i in range(4)}, 'unexpected run matrix')
    return {k: measures(v) for k, v in results.items()}


def height_difference(a, b):
    """Describe onset and size of a height difference. No acceptance threshold."""
    delta = [abs(x[1]-y[1]) for x, y in zip(a, b, strict=True)]
    first = next((i for i, x in enumerate(delta) if x), None)
    # The client sphere has radius 0.2. Record where 1/20 of this is reached.
    onset = next((i for i, x in enumerate(delta) if x >= 0.01), None)
    peak = max(delta)
    return dict(first=first, first_001=onset, peak=peak, peak_frame=delta.index(peak), end=delta[-1])


def pairs(doc):
    """Every within-build pair and every aligned cross-build pair in the long run."""
    verify(doc)
    runs = {(r['backend'], r['round']): r['observations']['rows'] for r in doc['runs']}
    out = {}
    names = ('cuda', 'main', 'raw', 'health', 'wide')
    for a, b in combinations_with_replacement(names, 2):
        indices = combinations(range(4), 2) if a == b else ((i, i) for i in range(4))
        out[a+'-'+b] = [dict(rounds=[i, j], **height_difference(runs[a, i], runs[b, j]))
                        for i, j in indices]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--trace', type=Path, help='frame-trace.bin from Trajectories.py')
    mode.add_argument('--pairs', action='store_true', help='compare sphere heights within and across builds')
    p.add_argument('--count', type=int, default=256)
    p.add_argument('--frames', type=int, default=1008)
    p.add_argument('--archive', type=Path, default=HERE / 'evidence/mixed-long.json')
    args = p.parse_args()
    if args.trace:
        result = extract(args.trace, args.count, args.frames)
    else:
        result = (pairs if args.pairs else verify)(json.loads(args.archive.read_bytes()))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
