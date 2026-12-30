# SPDX-License-Identifier: Apache-2.0
"""Summarize completed JointSampler TSV files. Preserve QPC and TID in all exports."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import statistics

INVALID = (1 << 32)-1
STATES = {0: 'initialized', 1: 'ready', 2: 'running', 3: 'standby', 4: 'terminated',
          5: 'waiting', 6: 'transition', 7: 'deferred-ready', 8: 'gate-wait', 9: 'swap'}


def rows(path):
    groups = defaultdict(list)
    for line in path.read_bytes().decode('utf-8', 'replace').splitlines():
        kind, *fields = line.split('\t')
        groups[kind].append(fields if kind == 'IP' else list(map(int, fields)))
    return groups


def parse(path):
    g = rows(path)
    freq, t0, t1, pid, main, interval, snapshot, count, state_count, marks = g['INFO'][0]
    if count != len(g['SAMPLE']) or state_count != len(g['STATE']) or marks != len(g['MARK']):
        raise ValueError('Truncated records in ' + str(path))
    if not freq or t0 >= t1 or not count:
        raise ValueError('No valid timing region')
    symbols = {}
    for row in g['IP']:
        i, _ip, module, offset, func, _disp, _src, _line, _kind = row
        symbols[int(i)] = module+'!'+(func if func != '?' else '+'+offset)
    threads = {}
    for tid, a, b, c0, c1, k0, k1, u0, u1, s0, s1, valid0, valid1, skipped in g['THREAD']:
        valid = valid0 & valid1
        threads[tid] = dict(tid=tid, owner=tid == main, firstQpc=a, lastQpc=b, budgetSkips=skipped,
                            cycles=c1-c0 if valid & 2 and c1 >= c0 else None,
                            kernel_ms=(k1-k0)*.0001 if valid & 1 else None,
                            user_ms=(u1-u0)*.0001 if valid & 1 else None,
                            switches_candidate=(s1-s0)&INVALID if INVALID not in (s0, s1) else None,
                            states=Counter(), waitReason=Counter(), cycleSamples=0, waitProbes=0)
    queries = set()
    for a, b, tid, state, reason, _switch in g['STATE']:
        if a < t0 or b > t1:
            continue
        queries.add((a,b))
        row = threads[tid]
        row['states'][STATES.get(state, str(state))] += 1
        if state == 5:
            row['waitReason'][str(reason)] += 1
    leaf, physical, waiting = Counter(), Counter(), Counter()
    depths, pauses = [], []
    for _i, tid, _prior, a, b, _cycles, _copied, blocked, *stack in g['SAMPLE']:
        if a < t0 or b > t1:
            continue
        names = [symbols[i] for i in stack]
        row = threads[tid]
        pauses.append((b-a)*1e6/freq)
        depths.append(len(stack))
        if blocked:
            row['waitProbes'] += 1
            waiting[' <- '.join(names[:6])] += 1
        else:
            row['cycleSamples'] += 1
            leaf[names[0]] += 1
            for name in names:
                if name.lower().startswith('physx'):
                    physical[name] += 1
                    break
    if not depths:
        raise ValueError('No complete capture windows')
    return dict(file=str(path), pid=pid, main=main, qpcHz=freq, begin=t0, end=t1, ms=(t1-t0)*1000/freq,
                interval_us=interval, stateInterval_us=snapshot, marks=marks,
                samples=len(depths), medianDepth=statistics.median(depths), depthAbove1=sum(d>1 for d in depths),
                medianSample_us=statistics.median(pauses), totalSample_us=sum(pauses),
                stateQueries=len(queries), totalQuery_us=sum(b-a for a,b in queries)*1e6/freq,
                loss=dict(zip(('open', 'nativeState', 'context', 'hitCapacity', 'stateCapacity', 'markCapacity'),
                              g['LOSS'][0])), symbols=bool(g['SYMBOLS'][0][0]),
                thread=sorted(threads.values(), key=lambda t: t['cycles'] or 0, reverse=True),
                cycleGatedLeaf=leaf.most_common(24), firstPhysXFrame=physical.most_common(24),
                waitProbeStacks=waiting.most_common(12))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('files', type=Path, nargs='+')
    print(json.dumps([parse(path) for path in p.parse_args().files], ensure_ascii=True, indent=2))
