# SPDX-License-Identifier: Apache-2.0
"""Check the integration evidence archive, including recorded negative results.

A zero return means that the evidence is consistent, not CUDA parity.
Use Study.py for paired timings and FieldStudy.py for per-frame FEM checks.
"""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DATA = HERE / 'evidence'


def read(name):
    return json.loads((DATA / (name+'.json')).read_bytes())


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def inventory():
    files = {}
    for line in (HERE/'Evidence.sha256').read_text('ascii').splitlines():
        value, name = line.split('  ')
        require(re.fullmatch(r'[a-z0-9-]+[.](json|zip)', name) and name not in files, 'bad entry')
        files[name] = value
    require(files and set(files) == {p.name for p in DATA.iterdir()}, 'incomplete evidence inventory')
    for name, value in files.items():
        require(hashlib.sha256((DATA/name).read_bytes()).hexdigest() == value, 'changed '+name)
    return len(files)


def native():
    frozen = json.loads((HERE.parents[1]/'amd/RTX3070.json').read_bytes())
    expected = set(frozen['mismatches']) | set(frozen['stock'])
    records = {}
    for lane in ('raw', 'final'):
        doc = read(lane+'-strict')
        raw = doc['raw']
        require(raw['complete'] and not raw['bad_logs'] and raw['steps'] == len(frozen['steps'])
                and raw['reference_count'] == 264 and set(raw['logs']) == set(frozen['steps']),
                'incomplete native suite '+lane)
        failures = {s.removeprefix('stock-') for s in raw['runner_labels']}
        require(sorted(failures) == raw['original_failures'] and failures == expected
                and raw['original_exit'] == 1, 'unexpected native outcome '+lane)
        require(raw['binary_traces'].keys() == {'bp.trace', 'scene.trace', 'scene.trace.direct',
                'particle-scene-v4.trace'} and all(d['equals_preview'] for d in raw['binary_traces'].values()),
                'different trace '+lane)
        records[lane] = dict(native_exit=raw['original_exit'], failures=len(failures),
                             steps=raw['steps'], content_changes=sorted(doc['other']),
                             transcript_compare_exit=raw['log_status'], volume_field=doc['fem']['field'])
    return records


def particles():
    d = read('widetraces')
    require(d['runtimes'].keys() == {'health', 'wide'}, 'unexpected particle versions')
    total = volume = 0
    seen = set()
    for row in d['runs']:
        key = row['scene'], row['count'], row['solver']
        require(key not in seen and row['bytes'] == 36*row['count']*row['frames'], 'duplicate or short probe')
        seen.add(key)
        total += row['frames']
        volume += row['bytes']
        require(row['health']['state'] == row['wide']['state'], 'different endpoint')
        rows = [dict(zip(d['columns'], r, strict=True)) for r in row['frames_observed']]
        require(len(rows) == row['frames'] and
                all(r['frame'] == str(i) and r['same'] == '1' for i, r in enumerate(rows)),
                'incomplete or unequal frames')
        for k in ('health', 'wide'):
            require(row[k]['exit'] == 0 and row[k]['end']['changed'] == '0' and
                    int(row[k]['end']['frames_with_outside']) == sum(int(r['outside']) > 0 for r in rows),
                    'inconsistent probe status')
    require((len(seen), total, volume) == (19, 1192, 1030953456), 'unexpected probe matrix')
    trial, = [v for v in read('gpu')['fluid'] if v['runtime'].keys() == d['runtimes'].keys()]
    require(all(trial['runtime'][k]['PhysX_64.dll'] == h for k, h in d['runtimes'].items()),
            'different particle runtime')
    return dict(probes=len(seen), frames=total, bytes_per_backend=volume)


def tanks():
    data = read('tank')
    summary = {}
    for size in ('100000', '500000'):
        group = data['series'][size]
        main = group['main']['monitor']
        require(group.keys() == {'cuda', 'm210', 'main', 'raw', 'health', 'hcurl'}, 'versions')
        for v, pair in group.items():
            monitor = pair['monitor']
            rows = [dict(zip(monitor['columns'], x, strict=True)) for x in monitor['frames']]
            require([int(x['frame']) for x in rows] == list(range(152)), 'dam sequence')
            require(sum(int(x['outside']) > 0 for x in rows) == monitor['outside_frames']
                    and int(rows[-1]['outside']) == int(monitor['state']['outside']), 'outside count')
            for sample in pair.values():
                require(sample['exit'] == int(int(sample['state']['outside']) > 0), 'original dam decision')
            if v != 'cuda':
                require(monitor['same_as_plain'] and monitor['exit'] == 1 and monitor['first'] is None
                        and monitor['frames'] == main['frames'], 'different Vulkan dam observation')
        repeat = [r for r in data['cuda_repeat'] if str(r['n']) == size]
        require([x['round'] for x in repeat] == list(range(6)) and
                all(x['exit'] == int(int(x['state']['outside']) > 0) for x in repeat),
                'incomplete CUDA repeat')
        summary[size] = dict(vulkan_end_outside=int(main['state']['outside']),
                             cuda_repeat_failures=sum(x['exit'] for x in repeat))
    return summary


def coupling():
    counts = {}
    for key, expected in [('coupling', (160, 360)), ('wide-coupling', (24, 114)), ('peers', (48, 112))]:
        doc = read(key)
        runs = [r for values in doc['runs'].values() for r in values]
        pairs = [q for case in doc['comparison'].values() for rows in case.values() for q in rows]
        require((len(runs), len(pairs)) == expected and all(
            r['exit'] == 0 and r['gpu'] == 1 and not r['validation'] for r in runs), 'coupling matrix '+key)
        require(all(not p['bit_exact'] and p['first'] is not None and p['peak'] is not None for p in pairs),
                'unexpected comparison '+key)
        counts[key] = dict(runs=len(runs), frames=sum(r['frames'] for r in runs), differing_pairs=len(pairs))
    return counts


if __name__ == '__main__':
    print(json.dumps(dict(files=inventory(), native=native(), particles=particles(),
                          dam=tanks(), coupling=coupling()), indent=2, allow_nan=False))
    print('Evidence consistency only. See Validation.zh-CN.md for retained failures.')
