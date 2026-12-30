# SPDX-License-Identifier: Apache-2.0
"""Verify historical paired estimates or find a past decision. Python 3.10+, offline."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
interval = runpy.run_path(str(HERE.parents[2] / 'physx/tests/vulkan/perf/Assess.py'))['interval']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(data):
    records = data['records']
    hashes = {item['sha256'] for item in records.values()}
    require(len(hashes) == len(records) == 215, 'expected unique historical records')
    require(all(item['valid'] and item['runs'] == item['log_hashes_checked']
                for item in records.values()), 'missing log checks')
    require(sum(x['runs'] for x in records.values()) == 7203, 'unexpected sample count')
    labels = {}
    for group in data['groups']:
        for name in group['labels']:
            require(name not in labels, 'duplicate label '+name)
            labels[name] = group
    indexed = {key: [] for key in labels}
    seen = Counter()
    samples = {}
    cases = 0
    for number, block in enumerate(data['comparisons']):
        ref, test = block['base'], block['test']
        require(ref != test, block['group'])
        batch = records[block['group']]
        require(batch['mode'] == 'time' and batch['rounds'] == block['rounds'] >= 2, block['group'])
        for key in ('base', 'test'):
            require(block[key] in batch['backends'], 'backend '+block[key])
            require(re.fullmatch('[0-9a-f]{64}', block[key+'_dll']), 'runtime hash')
            indexed[block[key]].append(number)
        require(all(records[k]['mode'] == 'check' for k in block['checks']) and
                len(block['checks']) == len(set(block['checks'])), 'check batch')
        require(len({r['case'] for r in block['results']}) == len(block['results']), 'duplicate case')
        for r in block['results']:
            pairs = r['pairs']
            require(0 <= r['state_deltas'] <= len(pairs) == block['rounds'], r['case'])
            require(all(len(p) == 2 and all(x > 0 and math.isfinite(x) for x in p) for p in pairs), r['case'])
            for side, name in enumerate((ref, test)):
                key = (block['group'], r['case'], name)
                values = [p[side] for p in pairs]
                if key not in samples:
                    seen[block['group']] += len(values)
                require(samples.setdefault(key, values) == values, 'inconsistent shared samples')
            for k, v in interval(pairs).items():
                require(math.isclose(v, r[k], rel_tol=1e-10, abs_tol=1e-12), r['case']+' '+k)
            cases += 1
    require(len(indexed) == 136 and indexed == data['by_label'], 'label coverage')
    require(len(data['comparisons']) == 274 and cases == 919, 'incomplete comparisons')
    require(len(seen) == 103 and sum(seen.values()) == 6094 and
            seen == {k: v['runs'] for k, v in records.items() if v['mode'] == 'time' and v['rounds'] > 1},
            'missing multi-round process')
    require(len(data['cumulative_patches']) == 181, 'incomplete patch index')
    return labels


def main():
    data = json.loads((HERE/'Registry.json').read_text(encoding='utf-8'))
    labels = verify(data)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=sorted(labels))
    parser.add_argument('--base', help='keep only this reference backend')
    parser.add_argument('--decision', choices=sorted({g['decision'] for g in labels.values()}))
    parser.add_argument('--verify', action='store_true', help='validate index and recompute paired intervals')
    args = parser.parse_args()
    if args.verify:
        print('Verified 215 unique records, 136 labels, 274 comparisons and 919 estimates.')
        print('All 6094 process means from the 103 multi-round timing batches are represented.')
        print('Original logs are not part of this offline recalculation.')
    if not (args.label or args.decision or args.base):
        if not args.verify:
            print(dict(Counter(row['decision'] for row in labels.values())))
            print(' '.join(sorted(labels)))
        return 0
    matches = 0
    for label, group in sorted(labels.items()):
        if args.label and label != args.label or args.decision and group['decision'] != args.decision:
            continue
        blocks = (data['comparisons'][idx] for idx in data['by_label'][label])
        selected = [b for b in blocks if (not args.base or args.base == b['base'])
                    and (b['test'] == label or args.label)]
        if args.base and not selected:
            continue
        matches += 1
        print(label, group['decision'], *group['related'])
        print(group['reason'])
        for block in selected:
            print(block['group'], block['test']+'/'+block['base'], block['rounds'], 'pairs',
                  block['from_report'] or '(recomputed from the same run)')
            for row in block['results']:
                print('  {case} {ratio:.4f} [{lo:.4f}, {hi:.4f}] state_changes={state_deltas}'.format(**row))
    return int(not matches)


if __name__ == '__main__':
    raise SystemExit(main())
