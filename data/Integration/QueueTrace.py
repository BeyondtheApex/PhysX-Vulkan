# SPDX-License-Identifier: Apache-2.0
"""Inspect one Nsight Systems SQLite export from a single-queue Vulkan client.

The input is process-wide and can include setup and teardown. Only match a
single workload to a single API call, never by ordinal or nearest timestamp.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import statistics

SUBMIT = ('vkQueueSubmit', 'vkQueueSubmit2', 'vkQueueSubmit2KHR')


def describe(values):
    if not values:
        return {'n': 0}
    return dict(n=len(values), median_us=statistics.median(values)/1000,
                total_us=sum(values)/1000)


def analyze(db):
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    api = db.execute("""select value, start, end, contextId, correlationId, endCorrelationId, globalTid
        from VULKAN_API a join StringIds s on s.id=a.nameId order by start, a.rowid""")
    durations = defaultdict(list)
    queue = []
    threads = {}
    calls = Counter()
    for name, start, end, context, first, last, tid in api:
        if end < start:
            raise ValueError('invalid API interval')
        if not name.startswith('vk'):
            continue
        durations[name].append(end-start)
        if name not in SUBMIT and name != 'vkWaitForFences':
            continue
        key = (context, first, last)
        if name in SUBMIT:
            calls[key] += 1
        queue.append((name, start, end, key, threads.setdefault(tid, len(threads))))
    if not calls:
        raise ValueError('no submissions')
    if len({k[0] for k in calls}) != 1:
        raise ValueError('more than one submission context')
    work = defaultdict(list)
    intervals = []
    if 'VULKAN_WORKLOAD' in tables:
        queues = db.execute('select distinct gpu, contextId, globalTid from VULKAN_WORKLOAD').fetchall()
        if len(queues) > 1:
            raise ValueError('multiple GPU activity tracks')
        for position, (name, start, end, context, first, last) in enumerate(db.execute("""
                select value,start,end,contextId,correlationId,endCorrelationId
                from VULKAN_WORKLOAD w left join StringIds s on s.id=w.nameId order by start,w.rowid""")):
            if end < start:
                raise ValueError('invalid GPU interval')
            intervals.append((start, end))
            if name in SUBMIT and end > start:
                work[context, first, last].append((start, end, position))
    # Exclude both sides of any overlap, including a long earlier record
    # which spans an otherwise plausible gap between two short records.
    overlapping = set()
    frontier = None
    for i, (a, b) in enumerate(intervals):
        if ((frontier is not None and frontier > a) or
                (i+1 < len(intervals) and intervals[i+1][0] < b)):
            overlapping.add(i)
        frontier = b if frontier is None else max(frontier, b)
    base = min(q[1] for q in queue)
    records = []
    for name, start, end, key, thread in queue:
        span = position = None
        if (name in SUBMIT and None not in key and key[1] == key[2] and
                calls[key] == 1 and len(work[key]) == 1 and work[key][0][0] >= start
                and work[key][0][2] not in overlapping):
            a, b, position = work[key][0]
            span = [a-base, b-base]
        records.append([name, start-base, end-base, thread, position, span])
    return dict(apis={k: describe(v) for k, v in sorted(durations.items())},
                workloads=sum(map(len, work.values())), observed_records=len(intervals),
                overlapping_records=len(overlapping),
                columns=['api', 'start_ns', 'end_ns', 'thread_index', 'gpu_order', 'workload_ns_or_null'],
                events=records, **summarize(records))


def summarize(records):
    submitted = [q for q in records if q[0] in SUBMIT]
    adjacent, host, pending = [], [], []
    for left, right in zip(submitted, submitted[1:]):
        # If either workload is missing, this is not an observed interval.
        if left[-1] is None or right[-1] is None or left[2] > right[1]:
            continue
        if right[4] != left[4]+1:
            continue
        done, next_start = left[-1][1], right[-1][0]
        if next_start < done:
            continue
        adjacent.append(next_start-done)
        if right[1] > done:
            host.append(right[1]-done)
        else:
            pending.append(done-right[1])
    waits = [b[1]-a[2] for a, b in zip(records, records[1:])
             if a[0] == 'vkWaitForFences' and b[0] in SUBMIT and b[1] >= a[2] and a[3] == b[3]]
    return dict(submits=len(submitted), matched=sum(r[-1] is not None for r in submitted),
                consecutive_workloads=describe(adjacent), before_cpu_submit=describe(host),
                cpu_submit_started_before_completion=describe(pending), wait_return_to_submit=describe(waits))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path, help='SQLite export or the published nsys.json')
    p.add_argument('--events', action='store_true', help='include relative event timestamps from SQLite')
    args = p.parse_args()
    if args.path.suffix == '.json':
        result = {}
        for name, run in json.loads(args.path.read_bytes())['runs'].items():
            if 'queue' not in run:
                continue
            data = run['queue']
            result[name] = summarize(data['events'])
            if not all(data.get(k) == v for k, v in result[name].items()):
                raise ValueError('inconsistent queue summary '+name)
        if not result:
            raise ValueError('no queue traces')
    else:
        with closing(sqlite3.connect(args.path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            result = analyze(db)
        if not args.events:
            del result['events']
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
