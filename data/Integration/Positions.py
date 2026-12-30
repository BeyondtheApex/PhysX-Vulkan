# SPDX-License-Identifier: Apache-2.0
"""Recompute the six-version position-balanced follow-up independently of initial screens."""
import collections
import hashlib
from pathlib import Path
import runpy

STUDY = runpy.run_path(str(Path(__file__).with_name('Study.py')))
DATA, read, require = (STUDY[x] for x in ('DATA', 'read', 'require'))
LANES = ['main', 'resident', 'optim', 'side', 'raw', 'health']


def groups(folder=DATA):
    index = read(folder/'index.json')
    refs = index['sha256']
    keys = [key for key in refs if key.startswith('balance-')]
    require(keys and all(k.endswith(('0', '2', '4')) for k in keys), 'missing or unknown block')
    seen = set()
    for prefix in sorted({k[:-1] for k in keys}):
        expected, series = {}, {}
        positions = collections.defaultdict(collections.Counter)
        for i, offset in enumerate([0, 2, 4]):
            label = prefix+str(offset)
            path = folder/(label+'.json')
            require(hashlib.sha256(path.read_bytes()).hexdigest() == refs[label], 'hash '+label)
            data = read(path)
            for k in ('devices', 'files', 'cases', 'frames', 'warmup'):
                require(expected.setdefault(k, data[k]) == data[k], 'changed '+k)
            require(data['devices']['vulkan'] == index['devices']['vulkan'], 'device')
            require(data['rounds'] == 4 and data['passed'], 'failed block')
            require(data['backends'] == LANES[offset:]+LANES[:offset], 'unbalanced order')
            require(data['result_hash'] not in seen, 'repeated source')
            seen.add(data['result_hash'])
            jobs = STUDY['verify'](data)
            for j, item in enumerate(data['runs']):
                positions[item['case'], item['backend']][j % len(LANES)] += 1
            for name, rows in jobs.items():
                out = series.setdefault(name, {})
                for (r, backend), item in rows.items():
                    out[4*i+r, backend] = item
        for name, rows in series.items():
            for lane in LANES:
                require(positions[name, lane] == {j: 2 for j in range(6)}, 'position count')
            require(len(rows) == 72, 'incomplete position grid')
        yield prefix, series


def comparisons(jobs):
    for base, test in ([('main', lane) for lane in LANES[1:]]+
                       [('resident', 'optim'), ('optim', 'health'), ('side', 'health'), ('raw', 'health')]):
        mean, tail = (STUDY['compare'](jobs, base, test, k) for k in ['mean_us', 'p95_us'])
        for case in jobs:
            yield case, test+'/'+base, mean[case], tail[case]


if __name__ == '__main__':
    print('group case comparison pairs mean [95% CI] p95 [95% CI] state_changes')
    for group, jobs in groups():
        for name, pair, m, p in comparisons(jobs):
            ci = '{ratio:.4f} [{lo:.4f}, {hi:.4f}]'
            print(group, name, pair, m['rounds'], ci.format(**m), ci.format(**p), m['changed_rounds'])
