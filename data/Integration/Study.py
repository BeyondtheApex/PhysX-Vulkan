# SPDX-License-Identifier: Apache-2.0
"""Recompute paired frame-time ratios and inspect state differences without a GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
import statistics

HERE = Path(__file__).resolve().parent
DATA = HERE/'timings'
INTERVAL = runpy.run_path(str(HERE.parents[1]/'physx/tests/vulkan/perf/Assess.py'))['interval']
METRICS = ('mean_us', 'p50_us', 'p95_us', 'p99_us', 'cpu_us', 'cpu_cycles', 'first_us', 'setup_us')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def metric(samples):
    values = sorted(samples)
    require(values and all(x > 0 and math.isfinite(x) for x in values), 'invalid frame samples')
    result = {'mean_us': statistics.fmean(values)}
    for p in (50, 95, 99):
        result['p%d_us' % p] = values[math.ceil(len(values) * p / 100) - 1]
    return result


def verify(data):
    lanes, rounds = data['backends'], data['rounds']
    require(len(lanes) > 1 and len(set(lanes)) == len(lanes) and rounds > 1, 'invalid comparison')
    require(data['mode'] == 'time' and data['warmup'] >= 0 and data['frames'] > 0, 'invalid trial')
    require(set(data['files']) == set(lanes), 'missing runtime hashes')
    require(set(data['devices']) == ({'vulkan', 'cuda'} if 'cuda' in lanes else {'vulkan'}), 'missing device')
    sdk = {'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll', 'PhysXFoundation_64.dll'}
    clients = {}
    for name, hashes in data['files'].items():
        require(sdk <= hashes.keys() and all(re.fullmatch('[0-9a-f]{64}', x) for x in hashes.values()),
                'incomplete runtime manifest '+name)
        if name != 'cuda':
            for k, h in hashes.items():
                if k.endswith(('.exe', '.spv')):
                    require(clients.setdefault(k, h) == h, 'different Vulkan clients '+k)
        else:
            require('PhysXGpu.dll' in hashes, 'incomplete CUDA runtime')
    jobs = {}
    for name in data['cases']:
        require(name not in jobs, 'repeated case')
        jobs[name] = {(i, b): None for i in range(rounds) for b in lanes}
    expect = [(name, i, b) for name in jobs for i in range(rounds)
              for b in (lanes if i % 2 == 0 else lanes[::-1])]
    require(expect and len(expect) == len(data['runs']), 'incomplete trial')
    require(data['passed'] == all(r['passed'] for r in data['runs']), 'inconsistent process status')
    logs = set()
    flags = set()
    for expected, r in zip(expect, data['runs']):
        case, i, lane = expected
        require((r['case'], r['round'], r['backend']) == expected, 'trial order')
        require(r['log'] not in logs, 'repeated log '+r['log'])
        logs.add(r['log'])
        require(r['client'] in data['files'][lane], 'missing client identity')
        if lane != 'cuda':
            require(r['client'] in clients, 'unknown Vulkan client')
            if case.startswith('directcached/'):
                flags.add(r['readback_flags'])
                require(len(flags) == 1, 'changed readback memory flags')
            if r['client'] == 'AnimationBench.exe':
                require('Animation.spv' in data['files'][lane], 'missing animation shader')
        require(r['passed'] == (r['exit'] == 0), 'inconsistent exit code')
        require(re.fullmatch('[0-9a-f]{64}', r['sha256']), 'missing original log hash')
        require(r['state'] and len(r['samples']) == data['frames'], 'missing state or frames')
        require(all(math.isfinite(float(x)) for x in r['state'].values()), 'nonfinite state')
        require(all(math.isclose(r['metrics'][k], value, rel_tol=1e-12)
                    for k, value in metric(r['samples']).items()), 'frame statistics')
        jobs[case][i, lane] = r
    return jobs


def compare(jobs, base, test, metric_name):
    require(base != test, 'identical backends')
    rows = {}
    for name, runs in jobs.items():
        rounds = len(set(n for n, _ in runs))
        failed = sum(not row['passed'] for row in runs.values())
        if failed:
            rows[name] = dict(failed=failed, rounds=rounds)
            continue
        pairs, changed = [], {}
        for i in range(rounds):
            a, b = runs[i, base], runs[i, test]
            x, y = a['metrics'][metric_name], b['metrics'][metric_name]
            require(0 <= x < math.inf and 0 <= y < math.inf, 'invalid metric')
            pairs.append((x, y))
            for key in sorted(set(a['state']) | set(b['state'])):
                if a['state'].get(key) != b['state'].get(key):
                    changed.setdefault(key, []).append(i)
        # On Windows an individual process may accumulate zero reported CPU ticks.
        # Do not drop that pair or create a ratio by adding an artificial offset.
        series = INTERVAL(pairs) if all(x and y for x, y in pairs) else {}
        series.update(rounds=rounds, base=statistics.median(x for x, _ in pairs),
                      test=statistics.median(y for _, y in pairs), state_changes=changed,
                      changed_rounds=len({i for values in changed.values() for i in values}))
        rows[name] = series
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--base', default='main')
    parser.add_argument('--test', default=None)
    parser.add_argument('--metric', choices=METRICS, default='mean_us')
    parser.add_argument('--group', action='append', help='select a group in timings/index.json')
    parser.add_argument('--case', help='substring of scene/count/solver')
    args = parser.parse_args()
    index = read(DATA/'index.json')
    test = args.test or index['reviewed']
    groups = args.group or list(index['sha256'])
    require(len(set(groups)) == len(groups), 'duplicate group')
    require(index['same_vulkan_uuid'] is True, 'inconsistent original Vulkan device')
    results = set()
    seen, frames, printed = 0, 0, 0
    if not args.verify:
        print('group case pairs', args.base, test, 'test/base [95% CI] state_changes')
    for key in groups:
        require(key in index['sha256'] and re.fullmatch('[A-Za-z0-9_-]+', key), 'unknown group '+key)
        path = DATA/(key+'.json')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == index['sha256'][key], 'changed group '+key)
        data = read(path)
        require(all(index['devices'][k] == v for k, v in data['devices'].items()), 'device changed '+key)
        require(data['result_hash'] not in results, 'duplicate source result '+key)
        results.add(data['result_hash'])
        jobs = verify(data)
        seen += len(data['runs'])
        frames += len(data['runs']) * data['frames']
        if args.verify or not {args.base, test} <= set(data['backends']):
            continue
        for name, series in compare(jobs, args.base, test, args.metric).items():
            if args.case and args.case not in name:
                continue
            printed += 1
            if series.get('failed'):
                print(key, name, 'REJECTED', series['failed'], 'failed processes. No timing claim.')
                continue
            ratio = ('{ratio:.4f} [{lo:.4f},{hi:.4f}]'.format(**series)
                     if 'ratio' in series else 'undefined (zero sample)')
            print(key, name, '{rounds} {base:.2f} {test:.2f}'.format(**series),
                  ratio, series['changed_rounds'])
    if args.verify:
        if not args.group:
            require(seen == index['processes'] and frames == index['sampled_frames'], 'inconsistent totals')
        print('Verified', len(groups), 'timing groups,', seen, 'process records and', frames, 'frames.')
        return 0
    require(printed, 'no matching pairs')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
