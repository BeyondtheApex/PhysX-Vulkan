# SPDX-License-Identifier: Apache-2.0
"""Reproduce the historical screening rule and check that no flagged case was omitted."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
STUDY = runpy.run_path(str(HERE/'Study.py'))
DATA = STUDY['DATA']
compare, require = STUDY['compare'], STUDY['require']


def trigger(mean, p95):
    return (mean['ratio'] >= 1.03 or mean['lo'] > 1 or
            (p95['ratio'] >= 1.10 and p95['lo'] > 1))


def ci(row):
    return '{ratio:.4f} [{lo:.4f}, {hi:.4f}]'.format(**row)


def run(folder):
    idx = json.loads((folder/'index.json').read_bytes())
    review = idx['reviewed']
    flagged, diagnostic, repeats = [], set(), {}
    counts = defaultdict(Counter)
    for group, sha in idx['sha256'].items():
        path = folder/(group+'.json')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, group)
        family = group.split('-', 1)[0]
        if family not in ('full', 'extended', 'parents', 'additional', 'boundary', 'confirm'):
            continue
        doc = json.loads(path.read_bytes())
        require(all(idx['devices'][k] == v for k, v in doc['devices'].items()), 'device changed '+group)
        jobs = STUDY['verify'](doc)
        require(doc['passed'], 'incomplete comparison '+group)
        files = tuple(sorted(doc['files'][review].items()))
        for case, values in jobs.items():
            key = case, doc['warmup'], doc['frames'], files
            if family == 'confirm':
                require(key not in repeats and doc['backends'][0] == review, group)
                repeats[key] = group, doc, values
                continue
            pairs = [('main', review)]
            if family == 'full':
                pairs += [('main', 'raw'), ('raw', review)]
            for base, test in pairs:
                mean, tail = [compare({case: values}, base, test, k)[case] for k in ('mean_us', 'p95_us')]
                if base == 'main' and test == review:
                    direction = 'faster' if mean['hi'] < 1 else 'slower' if mean['lo'] > 1 else 'open'
                    counts[family][direction] += 1
                if trigger(mean, tail) or group == 'extended-rigid47':
                    flagged.append((group, key, base, test, mean, tail, doc))
                    diagnostic.add(key)
    require(set(counts) == {'full', 'parents', 'extended', 'boundary', 'additional'}, 'missing families')
    require(diagnostic == set(repeats), 'flagged and repeated workloads differ')
    result = []
    for group, key, base, test, mean, tail, src in flagged:
        name, other, rows = repeats[key]
        case = key[0]
        require(other['rounds'] == (16 if 'raw' in other['backends'] else 12), name)
        for label in (base, test):
            require(src['files'][label] == other['files'][label], 'binaries changed '+name)
            if case.startswith('directcached/'):
                before = {r['readback_flags'] for r in src['runs'] if r['backend'] == label and r['case'] == case}
                after = {r['readback_flags'] for (i, b), r in rows.items() if b == label}
                require(before == after, 'readback flags changed '+name)
        x, y = [compare({case:rows}, base, test, k)[case] for k in ('mean_us', 'p95_us')]
        result.append(dict(original=group, repeat=name, case=case, pair=test+'/'+base,
                           mean=mean, tail=tail, recheck_mean=x, recheck_tail=y))
    return counts, len(repeats), result


def release(folder):
    """Check reverse-first repeats of the published pair separately from the initial series."""
    idx = json.loads((folder/'index.json').read_bytes())
    original, repeated = {}, {}
    for group, sha in idx['sha256'].items():
        family, _, suite = group.partition('-')
        if family not in ('final20', 'finaljets', 'releaseconfirm'):
            continue
        path = folder/(group+'.json')
        require(hashlib.sha256(path.read_bytes()).hexdigest() == sha, group)
        doc = json.loads(path.read_bytes())
        require(doc['passed'] and doc['devices'] == {'vulkan': idx['devices']['vulkan']}, group)
        jobs = STUDY['verify'](doc)
        retest = family == 'releaseconfirm'
        base, test = doc['backends'][::-1] if retest else doc['backends']
        require(base == 'preview-89cc79b' and
                (test == 'rebuilt' if suite == 'flow52' else test.startswith('local-')), group)
        mean, tail = [compare(jobs, base, test, k) for k in ('mean_us', 'p95_us')]
        store = repeated if retest else original
        for case in jobs:
            key = (suite, case)
            require(key not in store, 'duplicate input '+str(key))
            store[key] = group, doc, mean[case], tail[case]
    require(Counter(t[0].split('-', 1)[0] for t in original.values()) == {'final20':20, 'finaljets':3},
            'missing release comparisons')
    flagged = {k for k, (_, _, a, b) in original.items() if trigger(a, b)}
    require(set(repeated) == flagged, 'incomplete release repeats')
    rows = []
    for key in sorted(flagged):
        group, first, mean, tail = original[key]
        name, other, x, y = repeated[key]
        require(other['rounds'] == (16 if group.startswith('final20-') else 12), name)
        require(all(first[k] == other[k] for k in ('warmup', 'frames', 'files', 'devices'))
                and first['backends'] == other['backends'][::-1], 'changed repeat inputs '+name)
        if key[1].startswith('directcached/'):
            def flags(data):
                return {r['readback_flags'] for r in data['runs'] if r['case'] == key[1]}
            require(flags(first) == flags(other), 'different readback memory')
        rows.append(dict(original=group, repeat=name, case=key[1], mean=mean, tail=tail,
                         recheck_mean=x, recheck_tail=y))
    return rows


def main():
    counts, n, rows = run(DATA)
    print(json.dumps(counts, sort_keys=True))
    print(len(rows), 'comparisons including the supplementary rigid47 series,', n, 'distinct confirmations.')
    for row in rows:
        print('screen' if trigger(row['mean'], row['tail']) else 'supplement', row['original'],
              row['case'], row['pair'], ci(row['mean']), '->', row['repeat'],
              ci(row['recheck_mean']), 'p95', ci(row['tail']), '->', ci(row['recheck_tail']))
    if any(k.startswith('final20-') for k in json.loads((DATA/'index.json').read_bytes())['sha256']):
        extra = release(DATA)
        print('Separate release repeats:', len(extra))
        for row in extra:
            print(row['original'], row['case'], ci(row['mean']), '->', ci(row['recheck_mean']),
                  'p95', ci(row['tail']), '->', ci(row['recheck_tail']))


if __name__ == '__main__':
    main()
