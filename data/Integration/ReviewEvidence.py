# SPDX-License-Identifier: Apache-2.0
"""Check the integration evidence archive, including recorded negative results.

A zero return means that the evidence is consistent, not CUDA parity.
Use Study.py for paired timings and FieldStudy.py for per-frame FEM checks.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import struct
import zipfile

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


def tiles():
    """Audit the historical tiles record, separately from both current native runs."""
    reference = 'ref/surface-tiles-v1.ref'
    history = 'history/tiles209.fp32'
    expected = json.loads((HERE.parent/'references.json').read_bytes())['sha256'][reference]
    with zipfile.ZipFile(DATA/'tiles.zip') as archive:
        require(sorted(archive.namelist()) == [history, reference], 'unexpected tiles inputs')
        a, b = (archive.read(k) for k in (reference, history))
    require(hashlib.sha256(a).hexdigest() == expected and hashlib.sha256(b).hexdigest() ==
            'ff5b2779af0d5e1b4baaf0e1f2802c9714ef6b55c0eebc0bbdb99cf51520465d', 'tiles inputs changed')
    source = struct.Struct('<90112f')
    cuda, history = source.unpack(a), source.unpack(b)
    require(all(map(math.isfinite, cuda)) and all(map(math.isfinite, history)), 'nonfinite tiles input')
    index = max(range(len(cuda)), key=lambda i: abs(cuda[i]))
    flagged = sorted({i//704 for i, value in enumerate(cuda) if abs(value)>1e4})
    diff = [abs(x-y) for x, y in zip(cuda, history)]
    over = sum(x>1e-5 for x in diff)
    require(over == 4394 and len(flagged) == 22, 'unexpected historical tiles differences')
    return dict(cuda_peak=cuda[index], cuda_peak_mode_frame_field=[index//704, index%704//44, index%44],
                cuda_modes_above_1e4=flagged, historical_vulkan_abs_max=max(map(abs, history)),
                historical_peak_delta=max(diff), historical_above_1e_minus_5=over)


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


def endpoints():
    """Compare same-round changes with the full observed span of each DLL's repeats."""
    study = runpy.run_path(str(HERE/'Study.py'))
    folder = HERE/'timings'
    index = json.loads((folder/'index.json').read_bytes())
    result = {}
    count = 0
    for name, expected in index['sha256'].items():
        if not name.startswith('final20-'):
            continue
        raw = (folder/(name+'.json')).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, name)
        doc = json.loads(raw)
        left, right = doc['backends']
        jobs = study['verify'](doc)
        table = study['compare'](jobs, left, right, 'mean_us')
        for case, group in jobs.items():
            count += 1
            changed = table[case]['state_changes']
            if not changed:
                continue
            record = result[case+'/'+str(doc['warmup'])+'/'+str(doc['frames'])] = {}
            for key, rounds in sorted(changed.items()):
                a, b = [[float(group[i, label]['state'][key]) for i in range(doc['rounds'])]
                        for label in (left, right)]
                require(all(map(math.isfinite, a+b)), 'invalid endpoint '+case)
                diff = [abs(x-y) for x, y in zip(a, b, strict=True)]
                record[key] = dict(changes=len(rounds), rounds=len(a), preview=[min(a), max(a)],
                                   rebuilt=[min(b), max(b)], paired_peak=max(diff),
                                   span_preview=max(a)-min(a), span_rebuilt=max(b)-min(b))
    prior = read('post')['final20']['state_differences']
    require(count == 20 and sorted(result) == sorted(prior), 'state difference report changed')
    return result


def release_checks(outputs):
    groups = read('release-checks')
    require(groups.keys() == {'steady54', 'rigid47', 'mixed48', 'flow52', 'sdf47', 'sparse56'},
            'unexpected check groups')
    counts = {}
    for name, group in groups.items():
        a, b = group['backends']
        cases = group['cases']
        require(group['mode'] == 'check' and group['rounds'] == 1 and group['passed'] and
                len(group['runs']) == 2*len(cases) and
                all(group['files'][b+'/'+file] == h for file, h in outputs.items()),
                'invalid release checks '+name)
        signatures = 0
        changes = []
        for i, case in enumerate(cases):
            left, right = group['runs'][2*i:2*i+2]
            require((left['backend'], right['backend']) == (a, b), 'incorrect order '+case)
            for sample in (left, right):
                spec = f"{sample['scene']}:{sample['count']}:{sample['solver']}"
                require(spec == (case if case.count(':') == 2 else case+':pgs') and
                        sample['passed'] and not sample['validation'] and not sample['exit'],
                        'failed check '+case)
            if name in ('steady54', 'rigid47', 'mixed48', 'sparse56'):
                require(left['trajectory'] == right['trajectory'], 'different FRAME47 signatures '+case)
                signatures += group['warmup']+group['frames']
            if left['state'] != right['state'] or left.get('extra') != right.get('extra'):
                changes.append(case)
        counts[name] = dict(pairs=len(cases), signature_frames=signatures, endpoint_or_extra_changes=changes)
    return counts


def release():
    """Bind the published paired samples and the verification receipts to the strict DLLs."""
    builds = read('builds')
    inputs = builds['inputs']
    meta = read('post')
    outputs = read('final-strict')['binaries']
    require(len(outputs) == 4 and outputs == inputs['final']['dlls'] == meta['final20']['hashes'],
            'different final binaries')
    shaders = inputs['final']['shaders']
    require(len(shaders) == 155 and builds['spirv_audit']['code'] == 0 and
            all(inputs[k]['shaders'] == shaders for k in ('health', 'wide')), 'different shader set')
    for name, runtime in read('widetraces')['runtimes'].items():
        require(inputs[name]['dlls']['PhysX_64.dll'] == runtime, 'different probe library '+name)
    special = meta['special']
    require(len(special) == 14 and all(t['exit'] == 0 and t['passed'] for t in special.values())
            and meta['comparison'] == 'different-core', 'unexpected integration outcome')
    require(meta['special_files']['Ccd/DirectCcdReuse-baseline.raw'] ==
            meta['special_files']['Ccd/DirectCcdReuse-current.raw'], 'different CCD trace')
    tables = read('gpu')['tables']
    for key in ('Neighbor', 'Density', 'Projection', 'Shell', 'GroupContact'):
        client = special[key]['client']
        sample = tables['density' if key == 'Density' else client]
        require(sample['sha256'] == meta['special_files'][key+'/'+client+'.csv'],
                'different dedicated check '+key)
    for name, entry in meta['archives'].items():
        record = entry['result']
        require(record['manifest_verified'] and not record['missing_evidence'] and
                record['original_exit'] == (0 if name == 'finalspecial' else 10), 'return archive '+name)
    require(meta['archives'].keys() == {'final20', 'final19', 'finaljets', 'finalspecial'}
            and sum(row['cases'] for row in meta['final19'].values()) == 19, 'return package set')
    index = json.loads((HERE/'timings/index.json').read_bytes())
    counts = {}
    for key, expected in index['sha256'].items():
        family = key.split('-', 1)[0]
        if family not in ('final20', 'finaljets', 'releaseconfirm'):
            continue
        data = (HERE/'timings'/(key+'.json')).read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, 'changed timing '+key)
        block = json.loads(data)
        label, = set(block['backends']) - {'preview-89cc79b'}
        require(label in (meta['final20']['label'], 'rebuilt') and block['passed'] and
                all(block['files'][label][k] == v for k, v in outputs.items()), 'timed DLLs '+key)
        counts[family] = counts.get(family, 0) + len(block['runs'])
    require(counts['final20'] == 344 and counts['finaljets'] == 36, 'missing final samples')
    return dict(special=len(special), modules=len(shaders), processes=counts, checks=release_checks(outputs),
                endpoint_differences=endpoints(),
                source=builds['source'], original_exit=meta['exits']['full20'])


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
    print(json.dumps(dict(files=inventory(), native=native(), release=release(), tiles=tiles(), particles=particles(),
                          dam=tanks(), coupling=coupling()), indent=2, allow_nan=False))
    print('Evidence consistency only. See Validation.zh-CN.md for retained failures.')
