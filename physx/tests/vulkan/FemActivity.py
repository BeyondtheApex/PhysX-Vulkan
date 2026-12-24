# SPDX-License-Identifier: Apache-2.0
"""Read public FEM reference counters and sleep flags without invoking a GPU."""
import argparse
import csv
import math
from pathlib import Path
from struct import Struct


def layout(name):
    # Each actor ends with bounds, wake counter, asleep. Compound records
    # concatenate whole actor blocks, not just the per-vertex arrays.
    volumes = {
        'mesh': 'mesh', 'field': 'field', 'sdfpair': 'sdf-pair',
        'driverfilter': 'driver-filter', 'anchor': 'anchor',
        'tetpair': 'tet-pair', 'tetrepeat': 'tet-pair-repeat',
    }
    if name in volumes:
        return 'volume-' + volumes[name] + '-v1.ref', 72
    base = name.replace('repeat', '-repeat')
    base = {'worldpin': 'world', 'staticpin': 'static', 'offsetpin': 'offset'}.get(base, base)
    if base in ('self', 'maskself'):
        n = 6
    elif base.startswith('layers'):
        n = 128
    elif base.startswith('grid'):
        n = 18
    elif 'net' in base or base == 'patch' or base == 'far':
        n = 25
    else:
        n = 3
    return 'surface-' + base + '-v1.ref', 12 * n + 8


def activity(summary, refs):
    result = []
    with summary.open(encoding='utf-8-sig') as source:
        for row in csv.DictReader(source, delimiter='\t'):
            name = row['name']
            path, width = layout(name)
            size = int(row['components'])
            if size <= 0 or size % width:
                raise ValueError((name, size, width))
            frame = Struct(f'<{4 * (width - 2)}xff')
            data = (refs / path).read_bytes()
            if len(data) != size * 4:
                raise ValueError((path, len(data), size))
            minimum, maximum, asleep = math.inf, 0, 0
            for wake, flag in frame.iter_unpack(data):
                if flag not in (0, 1) or wake < 0 or not math.isfinite(wake):
                    raise ValueError((path, wake, flag))
                minimum = min(minimum, wake)
                maximum = max(maximum, wake)
                asleep += int(flag)
            result.append(dict(name=name, reference=path, values=size, over=int(row['above_1e_5']),
                               records=size//width, sleeping=asleep, min_counter=minimum, max_counter=maximum))
    if not result or len(result) != len({r['name'] for r in result}):
        raise ValueError('Expected a nonempty summary with distinct case names')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('refs', type=Path)
    parser.add_argument('report', type=Path)
    args = parser.parse_args()
    result = activity(args.summary, args.refs)
    with args.report.open('x', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=result[0].keys(), delimiter='\t')
        writer.writeheader()
        writer.writerows(result)
    for title, group in [('all', result), ('over', [r for r in result if r['over']])]:
        print(title, len(group), 'groups', sum(r['records'] for r in group), 'actor frames',
              sum(r['sleeping'] for r in group), 'asleep', 'min counter', min((r['min_counter'] for r in group), default=None))
