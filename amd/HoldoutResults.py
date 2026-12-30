# SPDX-License-Identifier: Apache-2.0
"""Re-read raw evidence for the five archived holdout clients."""
import hashlib
from pathlib import Path
import re
import runpy

BASE, TEST = 'preview-89cc79b', 'rebuilt'
parse = runpy.run_path(str(Path(__file__).resolve().parents[1]/'physx/tests/vulkan/perf/Run.py'))['parse']


def require(condition, name):
    if not condition:
        raise ValueError(name)


def evidence(group, raw, row, cfg):
    name = row['log']
    require(row['exit'] == 0 and row['passed'] and hashlib.sha256(raw).hexdigest() == row['sha256'], name)
    original = parse(raw, cfg['frames'], False, cfg['mode'])
    require(all(row[k] == value for k, value in original.items()), 'log and result disagree '+name)
    text = raw.decode('utf-8-sig').replace('\r\n', '\n')
    require(not re.search(r'VUID-|SYNC-HAZARD|UNASSIGNED-|Validation (?:Warning|Error)', text), name)
    state = row['state']
    result = dict(state=state, sha256=row['sha256'])
    if group == 'flow52':
        require({'sigHi', 'sigLo'} <= set(state) and int(state['particles']) == row['count']
                and not int(state['outside']) and float(state['meanNear']) >= 6
                and int(state['floorNear']) > 0 and int(state['crossPairs']) > 0, name)
    elif group == 'sdf47':
        signature = f'SDF47 base_triangles=96 lid_triangles=128 dual={int(row["scene"] == "dual")}'
        require(text.splitlines().count(signature) == 1 and int(state['moving']) == row['count']
                and float(state['minY']) > 0, name)
        if cfg['mode'] == 'check':
            details = re.findall(r'^SDF47_CONTACT frames=(\d+) contact_frames=(\d+) '
                                 r'steady_pairs=(\d+) tail_pairs=(\d+)\s*$', text, re.M)
            require(len(details) == 1, 'missing contact counters '+name)
            f, active, pairs, tail = map(int, details[0])
            require(f == cfg['frames'] and 0 < active <= f and 0 < tail <= pairs <= int(state['reportedPairs']),
                    'no sustained contacts '+name)
            result['contact'] = [f, active, pairs, tail]
    elif cfg['mode'] == 'check':
        seq = re.findall(r'^FRAME47 (\d+) ([0-9a-fA-F]{16})$', text, re.M)
        require([int(i) for i, _ in seq] == list(range(cfg['frames']+cfg['warmup'])), name)
        result['signatures'] = [s for _, s in seq]
    return result


def compare(observed):
    differences = []
    for (case, i), pair in observed.items():
        a, b = pair[BASE], pair[TEST]
        delta = {k: [a['state'].get(k), b['state'].get(k)] for k in a['state'].keys() | b['state'].keys()
                 if a['state'].get(k) != b['state'].get(k)}
        first = next((j for j, (x, y) in enumerate(zip(a.get('signatures', []), b.get('signatures', [])))
                      if x != y), None)
        if first is not None or delta or a.get('contact') != b.get('contact'):
            differences.append(dict(case=case, round=i, first_frame=first, state=delta,
                                    contact=[a.get('contact'), b.get('contact')]))
    return differences
