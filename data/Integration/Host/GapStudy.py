# SPDX-License-Identifier: Apache-2.0
"""Recompute observed Vulkan completion -> next CPU submit gaps.

GapStudy.py capture TRACE.sqlite --warmup N [--cpu cpu.tsv] [--details]
GapStudy.py replay gaps.json [--host host.json] [--details]

The replay file supplements host.json. Windows are in ns from QueueTrace's
origin, API spans are [start, end, class] relative to each frame. CPU marks
are ticks from the first measured mark. Samples are [begin, end, queue
thread index or -1, fixed symbol class] in ticks from their own left mark.
No timestamps are aligned by the position of a GPU event in a frame.
The only reported gaps contain both submits and workloads in one measured
frame. "wait" includes the clipped API calls, not a claim about any fence
handle. "record" includes descriptor updates. "overlap" is between classes.
"uncovered" means no observed Vulkan API, not idle time. Samples are not
durations or scheduling events. The next_submitter counts are a subset.
"""
import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import runpy
import sqlite3
from statistics import median

HERE = Path(__file__).resolve().parent
QUEUE = runpy.run_path(str(HERE.parent/'QueueTrace.py'))
CPU = runpy.run_path(str(HERE/'Cpu.py'))
SUBMIT = QUEUE['SUBMIT']
NS = 1_000_000_000
CLASSES = ('wait', 'record', 'other', 'overlap', 'uncovered')
SYMBOLS = ('PxSyncImpl::wait', 'waitForSubmission', 'ComputePass::finish',
           'SceneDynamics::collide', 'SceneDynamics::solve', 'RigidPartition::',
           'SceneBodies::publish', 'SceneBodies::stage', 'SceneShapes::collect',
           'SceneContactRead::capture', 'packShape', 'packBody', 'IslandSim::',
           'ScAfterIntegrationTask', 'Context::submit', 'PxBroadcastingAllocator::')
TAGS = SYMBOLS + ('other_physx', 'no_physx', 'wait_probe')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def api_class(name):
    if name in ('vkWaitForFences', 'vkWaitSemaphores', 'vkWaitSemaphoresKHR',
                'vkDeviceWaitIdle', 'vkQueueWaitIdle'):
        return 0
    if name.startswith('vkCmd') or name in ('vkBeginCommandBuffer', 'vkEndCommandBuffer',
                                           'vkResetCommandBuffer', 'vkUpdateDescriptorSets'):
        return 1
    return 2


def coverage(start, end, calls):
    """Partition wall time, not thread time. Concurrent classes have no priority."""
    changes = []
    for a, b, kind in calls:
        a, b = max(a, start), min(b, end)
        if a < b:
            changes.extend(((a, kind, 1), (b, kind, -1)))
    counts, total = [0]*3, [0]*5
    last = start
    for t, kind, delta in sorted(changes):
        active = [i for i, count in enumerate(counts) if count]
        index = (active[0] if len(active) == 1 else 3) if active else 4
        total[index] += t-last
        counts[kind] += delta
        last = t
    total[4] += end-last
    return dict(zip(CLASSES, total))


def select(events, windows):
    """Require adjacent CPU submit calls AND adjacent unambiguous GPU work."""
    require(windows and all(a < b and (not i or windows[i-1][1] <= a)
                            for i, (a, b) in enumerate(windows)), 'bad measured frames')
    starts = [a for a, _ in windows]
    submitted = [r for r in events if r[0] in SUBMIT]
    frames, slots = [], Counter()
    for _, a, b, *_ in submitted:
        i = bisect_right(starts, a)-1
        if i < 0 or b > windows[i][1]:
            i = -1
        frames.append((i, slots[i]))
        slots[i] += 1
    counts = dict(frames=len(windows), submits=len(submitted)-slots[-1],
                  pairs=0, unresolved=0, crossing=0, already_started=0)
    gaps = []
    for j, (left, right) in enumerate(zip(submitted, submitted[1:])):
        frame, slot = frames[j]
        if frame < 0 or frame != frames[j+1][0]:
            continue
        counts['pairs'] += 1
        # Same restrictions as QueueTrace.summarize. Never bridge a missing
        # submission, another workload or overlapping host submit calls.
        if (left[5] is None or right[5] is None or left[2] > right[1] or
                right[4] != left[4]+1 or right[5][0] < left[5][1]):
            counts['unresolved'] += 1
            continue
        a, b = windows[frame]
        if left[5][0] < a or right[5][1] > b:
            counts['crossing'] += 1
            continue
        done, submit = left[5][1], right[1]
        if submit <= done:
            counts['already_started'] += 1
            continue
        gaps.append((frame, slot, done-a, submit-a, right[3]))
    counts.update(gaps=len(gaps), covered_frames=len({g[0] for g in gaps}))
    return counts, gaps


def clock_ok(windows, marks, hz):
    # NVTX push precedes the left QPC stamp, pop follows the right one.
    # Reject the whole mapping if any frame contradicts a common offset
    # at the recorded tick rate. Keep the wider per-frame bounds below.
    if hz <= 0 or len(windows) != len(marks):
        return False
    low = high = None
    for i, ((a, b), (first, last)) in enumerate(zip(windows, marks)):
        if first >= last or (i and first <= marks[i-1][1]):
            return False
        lo, hi = a*hz-first*NS, b*hz-last*NS
        low = lo if low is None else max(low, lo)
        high = hi if high is None else min(high, hi)
    return low is not None and low <= high


def envelope(width, ticks, hz, start, end):
    # The sample includes suspend through resume. Use the earliest possible
    # start from the left mark and latest possible end from the right mark.
    # Round outwards and allow one tick plus 1 ns at either boundary.
    return ((start-1)*NS//hz-1, width-(ticks-end-1)*NS//hz+1)


def physx_tag(name):
    return next((s for s in SYMBOLS if s in name), 'other_physx')


def stack_tag(symbols, stack, blocked):
    if blocked:
        return 'wait_probe'
    for ip in stack:
        module, name = symbols[ip]
        if module.lower().startswith('physx'):
            return physx_tag(name)
    return 'no_physx'


def sampler(tsv, windows, warmup, owner, aliases):
    if tsv is None:
        return dict(status='no_cpu')
    data = CPU['rows'](tsv)
    hz, begin, end, pid, main, _, _, count, _, nmarks = data['INFO'][0]
    raw = data['MARK']
    require(len(raw) == nmarks == 2*len(windows) and len(data['SAMPLE']) == count,
            'incomplete sampler file')
    # The Windows exports used here pack pid/tid in the low two 24-bit
    # fields. If this cannot be cross-checked, publish only API occupancy.
    mask = (1 << 24)-1
    if (owner is None or owner & mask != main or
            any(t is None or (t >> 24) & mask != pid for t in [owner, *aliases])):
        return dict(status='identity_mismatch')
    tids = {t & mask: index for t, index in aliases.items()}
    if len(tids) != len(aliases):
        return dict(status='ambiguous_thread')
    marks = []
    for i, (left, right) in enumerate(zip(raw[::2], raw[1::2])):
        if (left[1:] != [main, warmup+i, 0] or right[1:] != [main, warmup+i, 1]
                or not begin <= left[0] < right[0] <= end):
            return dict(status='mark_mismatch')
        marks.append([left[0]-raw[0][0], right[0]-raw[0][0]])
    if not clock_ok(windows, marks, hz):
        return dict(status='clock_mismatch')
    symbols = {int(i): (module, name) for i, _, module, _, name, *_ in data['IP']}
    starts = [r[0] for r in raw[::2]]
    samples = [[] for _ in windows]
    seen = set()
    for number, tid, _, a, b, _, _, blocked, *stack in data['SAMPLE']:
        require(a <= b and stack and number not in seen and blocked in (0, 1), 'bad sample')
        seen.add(number)
        i = bisect_right(starts, a)-1
        if i >= 0 and b <= raw[2*i+1][0]:
            samples[i].append([a-starts[i], b-starts[i], tids.get(tid, -1),
                               stack_tag(symbols, stack, blocked)])
    return dict(status='aligned', hz=hz, marks=marks, samples=samples)


def capture(db, warmup, tsv=None):
    events = QUEUE['analyze'](db)['events']
    api = list(db.execute("""select value,start,end,globalTid from VULKAN_API a
        left join StringIds s on s.id=a.nameId order by start,a.rowid"""))
    require(all(name for name, *_ in api), 'unnamed Vulkan calls')
    queue = [row for row in api if row[0] in SUBMIT or row[0] == 'vkWaitForFences']
    base = queue[0][1]
    aliases = {}
    require(len(queue) == len(events), 'queue length')
    for (name, start, end, tid), event in zip(queue, events):
        require(event[:4] == [name, start-base, end-base, aliases.setdefault(tid, len(aliases))],
                'different queue origin')
    columns = {c[1] for c in db.execute('pragma table_info(NVTX_EVENTS)')}
    identity = 'globalTid' if 'globalTid' in columns else 'NULL'
    end_identity = 'endGlobalTid' if 'endGlobalTid' in columns else 'NULL'
    owners, windows = set(), []
    for a, b, label, tid, tail in db.execute(f"""select start,end,coalesce(text,value),
            {identity},{end_identity} from NVTX_EVENTS f left join StringIds s on s.id=f.textId
            order by start"""):
        match = re.fullmatch(r'physx\.frame\.(\d+)', label or '')
        if not match:
            continue
        require(int(match[1]) == len(windows) and b is not None and a < b and
                (not windows or a-base >= windows[-1][1]), 'invalid NVTX frames')
        owners.add(tid)
        if tail is not None:
            owners.add(tail)
        windows.append([a-base, b-base])
    require(0 <= warmup < len(windows), 'missing measured frames')
    windows = windows[warmup:]
    owner = next(iter(owners)) if len(owners) == 1 else None
    try:
        cpu = sampler(tsv, windows, warmup, owner, aliases)
    except (IndexError, KeyError, ValueError):
        # A truncated TSV must neither manufacture sample attribution nor
        # suppress an independently valid Vulkan interval.
        cpu = dict(status='invalid_sampler')
    # Retain all API spans in frames which contain a full observed gap.
    # This permits an independent check against host.json's per-frame union.
    _, gaps = select(events, windows)
    calls = [[] for _ in windows]
    covered = {g[0] for g in gaps}
    starts = [a for a, _ in windows]
    for name, start, end, _ in api:
        if not name.startswith('vk'):
            continue
        i = max(0, bisect_right(starts, start-base)-1)
        while i < len(windows) and windows[i][0] < end-base:
            a, b = windows[i]
            if i in covered and start-base < b:
                calls[i].append([max(start-base-a, 0), min(end-base, b)-a, api_class(name)])
            i += 1
    return events, dict(warmup=warmup, windows=windows, calls=calls, cpu=cpu)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def extract(path, warmup, tsv=None):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        events, data = capture(db, warmup, tsv)
    data.update(export=digest(path), source_log=digest(tsv) if tsv else None)
    return events, data


def study(events, data, details=False, reference=None):
    windows, calls, cpu = (data[k] for k in ('windows', 'calls', 'cpu'))
    warmup = data['warmup']
    stats, gaps = select(events, windows)
    covered = {g[0] for g in gaps}
    require(len(calls) == len(windows), 'wrong API frame count')
    aligned = cpu['status'] == 'aligned'
    aliases = {ev[3] for ev in events} | {-1}
    if aligned:
        require(clock_ok(windows, cpu['marks'], cpu['hz']) and
                len(cpu['samples']) == len(windows), 'inconsistent clock or samples')
    if reference:
        require(data['export'] == reference['export'] and data['source_log'] == reference['source_log']
                and warmup == int(reference['params'][2])
                and len(windows) == int(reference['params'][3]) == len(reference['frames'])-warmup,
                'unrelated capture')
    projected = [[] for _ in windows]
    for i, (a, b) in enumerate(windows):
        width = b-a
        require(all(0 <= s <= e <= width and kind in (0, 1, 2) for s, e, kind in calls[i]),
                'invalid API range')
        if reference:
            frame = reference['frames'][i+warmup]
            require(frame['frame'] == i+warmup and width == frame['wall_ns'], 'window mismatch')
            if i in covered:
                expected = Counter()
                for api, (count, _) in frame['api'].items():
                    expected[api_class(api)] += count
                require(len(calls[i]) == frame['api_events'] and
                        Counter(c[2] for c in calls[i]) == expected and
                        width-coverage(0, width, calls[i])['uncovered'] == frame['api_union_ns'],
                        'API mismatch')
        if not aligned:
            continue
        ticks = cpu['marks'][i][1]-cpu['marks'][i][0]
        for s, e, tid, tag in cpu['samples'][i]:
            require(0 <= s <= e <= ticks and tag in TAGS and tid in aliases, 'bad in-frame sample')
            projected[i].append((*envelope(width, ticks, cpu['hz'], s, e), tid, tag))
        if reference:
            host = reference['host']
            row = host['frames'][i]
            expected = Counter()
            for name, number in row['physx'].items():
                expected[physx_tag(name)] += number
            if row['blocked']:
                expected['wait_probe'] = row['blocked']
            missing = sum(row['threads'].values())-sum(row['physx'].values())
            if missing:
                expected['no_physx'] = missing
            require(host['qpcHz'] == cpu['hz'] and row['frame'] == i+warmup
                    and round(ticks*NS/cpu['hz']) == row['qpc_ns'] and row['nvtx_ns'] == width
                    and Counter(s[3] for s in projected[i]) == expected,
                    'sample mismatch')
    totals, tags, submitters = Counter(), Counter(), Counter()
    uncertain, accepted = set(), set()
    rows, lengths = [], []
    for i, slot, start, end, thread in gaps:
        occ = coverage(start, end, calls[i])
        totals.update(occ)
        lengths.append(end-start)
        local, on_thread = Counter(), Counter()
        for number, (a, b, who, tag) in enumerate(projected[i]):
            key = i, number
            if start < a and b < end:
                require(key not in accepted, 'duplicate sample')
                accepted.add(key)
                local[tag] += 1
                if who == thread:
                    on_thread[tag] += 1
            elif a <= end and b >= start:
                uncertain.add(key)
        tags.update(local)
        submitters.update(on_thread)
        if details:
            row = dict(frame=i+warmup, after_submit=slot, start_ns=start, end_ns=end, api_ns=occ)
            if aligned:
                row.update(samples=local, next_submitter=on_thread)
            rows.append(row)
    total = sum(lengths)
    require(sum(totals.values()) == total and not accepted.intersection(uncertain), 'overlapping gaps')
    stats.update(total_ns=total, median_ns=median(lengths) if lengths else None,
                 api_ns=dict(totals) if lengths else None, clock=cpu['status'])
    if aligned:
        stats.update(samples=tags, next_submitter=submitters, boundary=len(uncertain),
                     outside=sum(map(len, projected))-len(accepted)-len(uncertain))
    if details:
        stats['rows'] = rows
    return stats


def replay(bundle, host, details=False):
    runs = {name: row for name, row in host['runs'].items() if 'queue' in row}
    require(bundle['version'] == 1 and runs and runs.keys() == bundle['runs'].keys(), 'wrong workload set')
    results = {name: study(row['queue']['events'], bundle['runs'][name], details, row)
               for name, row in runs.items()}
    if 'summary' in bundle:
        computed = {name: {k: v for k, v in result.items() if k != 'rows'}
                    for name, result in results.items()}
        require(computed == bundle['summary'], 'gap summary mismatch')
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest='mode', required=True)
    raw = commands.add_parser('capture', help='read a single original SQLite export')
    raw.add_argument('trace', type=Path)
    raw.add_argument('--warmup', type=int, required=True)
    raw.add_argument('--cpu', type=Path, help='optional JointSampler TSV from this process')
    raw.add_argument('--payload', action='store_true', help='emit sanitized input for a replay bundle')
    offline = commands.add_parser('replay', help='join the published gap evidence and host traces')
    offline.add_argument('file', type=Path)
    offline.add_argument('--host', type=Path, default=HERE.parent/'evidence'/'host.json')
    for command in (raw, offline):
        command.add_argument('--details', action='store_true', help='include individual gaps in frame-local ns')
    args = p.parse_args()
    if args.mode == 'capture':
        events, data = extract(args.trace, args.warmup, args.cpu)
        result = data if args.payload else study(events, data, args.details)
    else:
        result = replay(json.loads(args.file.read_bytes()), json.loads(args.host.read_bytes()), args.details)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
