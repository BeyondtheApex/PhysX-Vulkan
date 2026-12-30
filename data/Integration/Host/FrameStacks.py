# SPDX-License-Identifier: Apache-2.0
"""Associate bounded samples with individual measured frames, without inferring attribution in gaps."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import runpy
import sqlite3

HERE = Path(__file__).resolve().parent
cpu = runpy.run_path(str(HERE/'Cpu.py'))
read_frames = runpy.run_path(str(HERE.parent/'FrameMarks.py'))['read_frames']


def correlate(source, frames, warmup):
    doc = cpu['parse'](source)
    raw = cpu['rows'](source)
    symbols = {int(i): (mod+'!'+name if name != '?' else mod+'!unresolved')
               for i, _, mod, _, name, *_ in raw['IP']}
    ids = {}
    threads = []
    for i, row in enumerate(doc['thread']):
        ids[row['tid']] = i
        threads.append({k: v for k, v in row.items() if k not in ['tid', 'firstQpc', 'lastQpc']})
    marks = raw['MARK']
    if len(marks) != 2*(len(frames)-warmup) or not marks:
        raise ValueError('missing CPU frame markers')
    rows = []
    captured = set()
    for j in range(0, len(marks), 2):
        index = warmup+j//2
        first, last = marks[j], marks[j+1]
        a, b = first[0], last[0]
        if (first[1:] != [doc['main'], index, 0] or last[1:] != [doc['main'], index, 1]
                or not doc['begin'] <= a < b <= doc['end'] or (j and a <= marks[j-1][0])
                or frames[index]['frame'] != index):
            raise ValueError('inconsistent CPU marker')
        width = round((b-a)*1e9/doc['qpcHz'])
        record = dict(frame=index, qpc_ns=width, nvtx_ns=frames[index]['wall_ns'],
                      threads=Counter(), leaf=Counter(), physx=Counter(), blocked=0)
        for i, tid, prior, start, end, cycles, size, blocked, *ips in raw['SAMPLE']:
            if start < a or end > b:
                continue
            if not ips or i in captured:
                raise ValueError('missing or duplicated stack')
            captured.add(i)
            if blocked:
                record['blocked'] += 1
                continue
            names = [symbols[x] for x in ips]
            record['threads'][ids[tid]] += 1
            record['leaf'][names[0]] += 1
            name = next((s for s in names if s.lower().startswith('physx')), None)
            if name:
                record['physx'][name] += 1
        rows.append(record)
    out = {k: doc[k] for k in ('interval_us', 'stateInterval_us', 'samples', 'medianDepth',
           'depthAbove1', 'medianSample_us', 'totalSample_us', 'stateQueries', 'totalQuery_us',
           'loss', 'symbols', 'qpcHz')}
    out.update(frames=rows, workers=threads, outside_frames=doc['samples']-len(captured))
    if out['outside_frames'] < 0:
        raise ValueError('extra samples')
    return out


def summarize(data):
    keys = ['leaf', 'physx']
    result = {key: Counter() for key in keys}
    differences = []
    n = wait = 0
    for record in data['frames']:
        if sum(record['threads'].values()) != sum(record['leaf'].values()):
            raise ValueError('different sample counts')
        for key in keys:
            result[key].update(record[key])
        n += sum(record['leaf'].values())
        wait += record['blocked']
        differences.append(abs(record['qpc_ns']-record['nvtx_ns']))
    if n+wait+data['outside_frames'] != data['samples'] or sum(result['physx'].values()) > n:
        raise ValueError('inconsistent totals')
    return dict(cycle_samples=n, wait_probes=wait, dropped_from_frames=data['outside_frames'],
                physx=sum(result['physx'].values()), peak_window_difference_ns=max(differences),
                first_physx=result['physx'].most_common(10), leaf=result['leaf'].most_common(10))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path, help='local cpu.tsv or published host.json')
    p.add_argument('--sqlite', type=Path, help='Nsight Systems export for this TSV')
    p.add_argument('--warmup', type=int)
    args = p.parse_args()
    if args.sqlite:
        if args.warmup is None:
            p.error('specify --warmup for local captures')
        with closing(sqlite3.connect(args.sqlite.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            result = correlate(args.file, read_frames(db), args.warmup)
    else:
        d = json.loads(args.file.read_bytes())
        result = {name: summarize(row['host']) for name, row in d['runs'].items()}
        if not result:
            raise ValueError('empty host comparison')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
