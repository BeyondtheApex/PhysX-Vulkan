# SPDX-License-Identifier: Apache-2.0
"""Audit local outputs from SceneConsumerBench and the repository Run.py."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import runpy

HERE = Path(__file__).resolve().parent
NAMES = ('AnimationBench.exe', 'Animation.spv', 'PhysX_64.dll', 'PhysXCommon_64.dll',
         'PhysXCooking_64.dll', 'PhysXFoundation_64.dll', 'consumer.mode')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def verify(root, folder, perf):
    # Only the local, trusted SDK supplies parser code. Never import from a result folder.
    parse = runpy.run_path(str(perf/'Run.py'))['parse']
    analyze = runpy.run_path(str(perf/'Assess.py'))['analyze']
    manifest = read(root/'consumer.json')
    require(digest((root/'AnimationBench.cpp').read_bytes()) == manifest['source'].lower(), 'client source drift')
    patch = (root/'SceneConsumer.patch').read_bytes()
    require(digest(patch) == manifest['patch'].lower(), 'build patch mismatch')
    # Git permits both an empty line and a single context marker for an empty context line.
    def unified(raw):
        return raw.replace(b'\r\n', b'\n').replace(b'\n \n', b'\n\n')
    require(unified(patch) == unified((HERE/'SceneConsumer.patch').read_bytes()), 'different source patch')
    data = read(folder/'result.json')
    options = data['settings']
    mode = options['mode']
    require(mode in ('check', 'diag', 'time') and data.get('passed'), 'failed or incomplete trial')
    backends = options['backends']
    rounds = options['rounds']
    require(rounds > 0 and len(set(backends)) == len(backends) >= 2, 'expected paired backends')
    total = options['warmup'] + options['frames']
    stage = {}
    binaries = {k.replace('\\', '/'): v for k, v in data['sha256'].items()}
    expected = {}
    for b in backends:
        m = re.fullmatch(r'(side_|old_)?(batch|separate)(_snapshot)?', b)
        require(m and not b.startswith('old_batch'), 'unexpected backend '+b)
        stage[b] = (m[2], 'snapshot' if m[3] else 'frame')
        require(set(p.name for p in (root/b).iterdir()) == set(NAMES), 'unexpected file set '+b)
        for name in NAMES:
            key = b+'/'+name
            actual = digest((root/key).read_bytes())
            require(manifest['files'][key] == actual, 'manifest mismatch '+key)
            if name != 'consumer.mode':
                expected[key] = actual
        require(tuple((root/b/'consumer.mode').read_text('ascii').split()) == stage[b], 'wrong mode '+b)
    require(expected == binaries, 'binary drift between build and trial')
    for name in NAMES[:2]:
        require(len({expected[b+'/'+name] for b in backends}) == 1, 'different '+name)
    workload, = {item[1] for item in stage.values()}
    require(options.get('cases'), 'pass explicit cases to Run.py')
    cases = []
    for case in options['cases']:
        scene, n, *solver = case.split(':')
        require(scene == 'animation' or (scene == 'animstack' and workload == 'frame'), 'invalid scene '+case)
        cases.append((scene, int(n), solver[0] if solver else 'pgs'))
    order = [(s, n, solver, rnd, b) for s, n, solver in cases for rnd in range(rounds)
             for b in (backends if not rnd % 2 else backends[::-1])]
    require(order == [(r['scene'], r['count'], r['solver'], r['round'], r['backend'])
                      for r in data['runs']], 'missing, duplicate or reordered runs')
    device, = {r['device'] for r in data['runs']}
    signatures = {}
    conflicts = []
    for row in data['runs']:
        scene, n, solver, rnd, b = (row[k] for k in ('scene', 'count', 'solver', 'round', 'backend'))
        path = f'{scene}-{n}-{solver}-{rnd}-{b}.log'
        require(row['log'] == path and row['passed'] and not row['exit'], 'failed trial '+path)
        raw = (folder/path).read_bytes()
        require(digest(raw) == row['sha256'], 'raw mismatch '+path)
        observed = parse(raw, options['frames'], False, mode)
        require(all(row[k] == value for k, value in observed.items()), 'parsed fields mismatch '+path)
        lines = raw.decode('utf8', 'replace').splitlines()
        require(not any('Validation Warning' in line for line in lines), 'validation warning '+path)
        def one(prefix):
            payload, = [s[len(prefix):] for s in lines if s.startswith(prefix)]
            return payload
        which = stage[b][0]
        require(one('CONSUMER ') == f'mode={which} workload={workload} export={int(not b.startswith("old_"))}',
                'incorrect actual mode '+path)
        count = total if which == 'separate' else 0
        require(one('COMPLETED ') == f'timeline={total} read_submissions={total} extra_consumer_submissions={count}',
                'incomplete submissions '+path)
        state = observed['state']
        fields = dict(bodies=n, slots=3, checked_requests=total, checked_matrices=n*total,
                      pose_B=28*n, matrix_B=48*n, validation_download_B=(48*n+4)*total)
        require(all(int(state[k]) == v for k, v in fields.items()), 'incomplete validation '+path)
        signature = None
        if mode != 'time':
            signature = one('MATRIX_SHA256 ')
            require(re.fullmatch(r'[a-f0-9]{64}', signature), 'bad matrix digest '+path)
        else:
            require(not any(s.startswith('MATRIX_SHA256 ') for s in lines), 'instrumented trial '+path)
        key = f'{scene}/{n}/{solver}'
        result = dict(state=state, matrix_sha256=signature)
        target = signatures.setdefault(key, result)
        if target != result:
            conflicts.append(dict(trial=path, observed=result))
    pairs = {}
    for prefix in ('', 'side_'):
        suffix = '_snapshot' if workload == 'snapshot' else ''
        a, b = prefix+'separate'+suffix, prefix+'batch'+suffix
        if {a, b} <= set(backends):
            require(all(expected[a+'/'+k] == expected[b+'/'+k] for k in NAMES[2:6]), 'runtime pair mismatch')
            if mode == 'time' and not conflicts:
                pairs[prefix+'paired'] = analyze(folder, a, b)
    return dict(passed=not conflicts, mode=mode, workload=workload, runs=len(order),
                device=device, signatures=signatures, conflicts=conflicts, pairs=pairs)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--perf', type=Path, default=HERE.parent, help='trusted SDK tests/vulkan/perf directory')
    p.add_argument('result', type=Path, help='one Run.py output directory')
    args = p.parse_args()
    report = verify(args.root, args.result, args.perf)
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))
    raise SystemExit(0 if report['passed'] else 1)
