# SPDX-License-Identifier: Apache-2.0
"""Recompute original-tolerance comparisons and FEM diagnostics from the retained traces."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy
import zipfile

HERE = Path(__file__).resolve().parent
BENCH = runpy.run_path(str(HERE.parents[1]/'physx/tests/vulkan/perf/FemCompare.py'))
ROW = BENCH['ROW']
REFERENCE = 'ref/volume-field-v1.ref'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def inspect(folder):
    index = json.loads((folder/'fields.json').read_bytes())
    path = folder/'fields.zip'
    require(sha(path.read_bytes()) == index['archive_sha256'], 'unexpected data archive')
    frozen = json.loads((HERE.parent/'references.json').read_bytes())['sha256'][REFERENCE]
    data = {}
    with zipfile.ZipFile(path) as z:
        gold = z.read(REFERENCE)
        require(sha(gold) == frozen and len(gold) == 48*32*ROW.size, 'changed reference')
        files = index['files']
        require(len(z.namelist()) == len(files)+1 and set(z.namelist()) == set(files) | {REFERENCE},
                'missing or duplicate trace')
        for name, info in files.items():
            mode, rows, digest = BENCH['read'](zipfile.Path(z, name))
            require(digest == info['sha256'] and mode == info['mode'] and len(rows) == info['frames'], name)
            series = data.setdefault((info['group'], mode), {}).setdefault(info['backend'], {})
            require(info['round'] not in series, 'duplicate round')
            series[info['round']] = rows
    return gold, data


def digest(rows):
    return sha(b''.join(ROW.pack(*r[:72]) for r in rows))


def report(gold, data):
    results = {}
    for (group, mode), lanes in sorted(data.items()):
        entry = results.setdefault(group, {})[mode] = dict(lanes={}, pairs={})
        baseline = [ROW.unpack_from(gold, (mode*32+t)*ROW.size) for t in range(32)]
        entry['baseline'] = digest(baseline)
        for name, samples in lanes.items():
            require(set(samples) == set(range(len(samples))), 'non-contiguous rounds')
            entry['lanes'][name] = [
                dict(sha256=digest(rows), first32=digest(rows[:32]),
                     vs_frozen=BENCH['compare'](baseline, rows[:32]), stability=BENCH['stability'](rows))
                for _, rows in sorted(samples.items())]
        for left, right in itertools.combinations_with_replacement(lanes, 2):
            pairs = entry['pairs'][left+'-'+right] = []
            for i, j in itertools.product(lanes[left], lanes[right]):
                if left == right and i >= j:
                    continue
                pairs.append(dict(left=i, right=j, **BENCH['compare'](lanes[left][i], lanes[right][j])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true', help='include all first differences, peaks and diagnostics')
    args = parser.parse_args()
    gold, data = inspect(HERE/'evidence')
    out = report(gold, data)
    if args.json:
        print(json.dumps(out, indent=2, allow_nan=False))
        return
    print('group mode backend round over_1e-5_first32 peak_first32 min_volume max_penetration tail_dv sleep_frames')
    for group, modes in out.items():
        for mode, entry in modes.items():
            for name, runs in entry['lanes'].items():
                for n, run in enumerate(runs):
                    x, s = run['vs_frozen'], run['stability']
                    print(group, mode, name, n, x['over'], x['peak']['abs'], s['signed_volume_ratio']['low'],
                          s['projected_vertex_penetration']['high'], s['tail_peak_velocity_change'], s['sleeping_frames'])
    print('Analysis complete. This command does not waive or replace any failed comparison.')


if __name__ == '__main__':
    main()
