# SPDX-License-Identifier: Apache-2.0
"""Pair a fresh Vulkan build with the frozen preview on the 19 release holdouts."""
import argparse
import importlib.util
import os
from pathlib import Path, PureWindowsPath
import re
import runpy
import shutil
import subprocess
import sys
import time
import zipfile

HERE = Path(__file__).resolve().parent
PERF = HERE.parent/'physx/tests/vulkan/perf'
spec = importlib.util.spec_from_file_location('measure', HERE/'MeasureBuild.py')
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)
amd = measure.amd
require, read, write, digest = amd.require, amd.read, amd.write, amd.digest
BASE, TEST = 'preview-89cc79b', 'rebuilt'
GROUPS = ('steady54', 'rigid47', 'mixed48', 'flow52', 'sdf47')


holdouts = runpy.run_path(str(HERE/'HoldoutResults.py'))


def inspect(group, folder, config, actual, gpu, device):
    data = read(folder/'result.json')
    cfg = data['settings']
    fields = ('rounds', 'warmup', 'frames', 'mode', 'cases')
    require(data['passed'] and all(cfg[k] == config[k] for k in fields) and
            cfg['backends'] == [BASE, TEST] and cfg['device'] == device, 'incorrect schedule')
    require({PureWindowsPath(k).as_posix(): v for k, v in data['sha256'].items()} == actual,
            'measured runtime drift')
    expected = [(case, i, who) for case in cfg['cases'] for i in range(cfg['rounds'])
                for who in ((BASE, TEST) if i % 2 == 0 else (TEST, BASE))]
    require(len(data['runs']) == len(expected), 'incomplete group')
    observed = {}
    for (case, i, who), row in zip(expected, data['runs']):
        scene, n, *suffix = case.split(':')
        require((row['scene'], row['count'], row['solver'], row['round'], row['backend']) ==
                (scene, int(n), (suffix or ['pgs'])[0], i, who), 'incorrect run order')
        require(row['device'] == gpu and row['cmd'][-2:] == ['--device', str(device)], 'GPU changed')
        observed.setdefault((case, i), {})[who] = holdouts['evidence'](group, (folder/row['log']).read_bytes(), row, cfg)
    differences = holdouts['compare'](observed)
    result = dict(cases=len(cfg['cases']), processes=len(expected), differences=differences)
    if cfg['mode'] == 'time':
        result['paired'] = runpy.run_path(str(PERF/'Assess.py'))['analyze'](folder, BASE, TEST)
    return result


def stage(kit, group, target, dlls, hashes, index):
    orig = kit/group/'candidate'
    expected = {}
    for name in (BASE, TEST):
        dest = target/name
        dest.mkdir(parents=True)
        for path in orig.iterdir():
            item = path.name
            require(item in amd.DLLS or item in ('AnimationBench.exe', 'Animation.spv',
                                                 'RigidBench.exe', 'FluidBench.exe'), item)
            use_local = name == TEST and item in amd.DLLS
            key = f'{group}/candidate/{item}'
            expected[name+'/'+item] = hashes[item] if use_local else index['sha256'][key]
            shutil.copyfile(dlls/item if use_local else path, dest/item)
        require(all((dest/dll).is_file() for dll in amd.DLLS), 'missing DLLs')
    require(measure.inventory(target) == expected, 'staged files differ')
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True, help='directory with the original holdouts archive')
    p.add_argument('--build', type=Path, required=True, help='complete Rebuild.ps1 output directory')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('verify', 'check', 'time'), required=True)
    p.add_argument('--groups', choices=GROUPS, nargs='+', default=GROUPS)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--require-amd', action='store_true')
    p.add_argument('--expect-uuid', type=str.lower)
    a = p.parse_args()
    if not 0 <= a.device < 0xffffffff or len(set(a.groups)) != len(a.groups):
        p.error('select a valid device index and unique groups')
    if a.mode == 'verify' and (a.require_amd or a.expect_uuid):
        p.error('verify does not select a GPU')
    if a.expect_uuid and not re.fullmatch('[0-9a-f]{32}', a.expect_uuid):
        p.error('expected a 32-digit hex UUID')
    out = a.out.resolve()
    archive = Path(str(out)+'.zip')
    if out.exists() or archive.exists() or any(out.is_relative_to(x.resolve()) for x in (a.assets, a.build)):
        p.error('choose a fresh output outside the inputs')
    out.mkdir(parents=True)
    status = out/'summary.json'
    runtime = out/'runtime'
    info = dict(mode=a.mode, requested_device=a.device, commands={}, groups={}, errors=[], plan=list(a.groups),
                suite='holdouts19', require_amd=a.require_amd, expected_uuid=a.expect_uuid,
                tools={p.name: digest(p) for p in (Path(__file__), HERE/'MeasureBuild.py', HERE/'RunAMD.py', HERE/'HoldoutResults.py',
                                                  PERF/'Run.py', PERF/'Assess.py')})
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(
        ('CUDA', 'VK_LAYER_', 'VK_LOADER_LAYERS_', 'VK_INSTANCE_LAYERS'))}
    win = Path(os.environ['SystemRoot'])
    env['PATH'] = os.pathsep.join(map(str, [win/'System32', win]))

    def execute(key, program, *args):
        command = [sys.executable, '-IB', '-X', 'utf8', str(program), *map(str, args)]
        print(time.strftime('%H:%M:%S'), key, flush=True)
        log = out/(key+'.log')
        with log.open('xb') as stream:
            rc = subprocess.run(command, cwd=out, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        info['commands'][key] = dict(exit=rc, command=command, log_sha256=digest(log))
        write(status, info)
        require(rc == 0, f'{key} exit {rc}')

    code = 13
    try:
        filename = amd.PREFIX+'holdouts.zip'
        source = a.assets/filename
        sha = digest(source)
        require(amd.checksums(HERE.parent/'data/HOLDOUTS.sha256') == {filename.lower(): sha},
                'unexpected holdouts archive')
        info['archive'] = sha
        kit = amd.unpack(source, runtime/'kit', 'Offline54.py')
        execute('verify-kit', kit/'Offline54.py', '--verify-only')
        index = read(kit/'index.json')
        require(set(index['cases']) == set(GROUPS), 'holdout inventory')
        ref = read(amd.REFERENCE)
        shutil.copyfile(amd.REFERENCE, out/'RTX3070.json')
        require(index['commit'] == ref['candidate'], 'wrong control')
        folder, hashes = measure.rebuild(a.build.resolve(), out, ref, info)
        target = runtime/'pairs'
        staged = {k: stage(kit, k, target/k, folder, hashes, index) for k in a.groups}
        info.update(staged=staged, control=index['commit'])
        code = 10 if info['strict']['exit'] else 0
        if a.mode != 'verify':
            tool = PERF/'Run.py'
            first = a.groups[0]
            case = index['cases'][first][0]
            start = read(kit/first/'history-time.json')['settings']
            execute('probe', tool, '--root', target/first, '--device', a.device, '--backends', BASE,
                    '--cases', case, '--mode', 'time', '--warmup', start['warmup'], '--frames', start['frames'], '--rounds', 1,
                    '--out', out/'probe')
            gpu = amd.probe_identity(read(out/'probe/result.json'), BASE, a)
            previous = info['strict'].get('replay_devices', info['strict']['native_devices'])
            info.update(actual_gpu=gpu, same_device_as_strict=(previous == ['Regression GPU '+gpu]))
            for group in a.groups:
                try:
                    cfg = read(kit/group/'history-time.json')['settings']
                    cfg.update(mode=a.mode, rounds=1 if a.mode == 'check' else cfg['rounds'])
                    require(cfg['cases'] == index['cases'][group], 'workload changed')
                    execute(group, tool, '--root', target/group, '--device', a.device,
                            '--backends', BASE, TEST, '--mode', a.mode, '--cases', *cfg['cases'],
                            '--rounds', cfg['rounds'], '--warmup', cfg['warmup'], '--frames', cfg['frames'],
                            '--out', out/group)
                    info['groups'][group] = inspect(group, out/group, cfg, staged[group], gpu, a.device)
                except Exception as exc:
                    info['errors'].append(group+' '+repr(exc))
                    code = 12
                write(status, info)
            if not code and (not info['same_device_as_strict'] or any(x['differences'] for x in info['groups'].values())):
                code = 11
        require(all(measure.inventory(target/k) == v for k, v in staged.items()), 'runtime changed')
        require(all(digest(folder/k) == v for k, v in hashes.items()), 'local build changed')
    except (KeyboardInterrupt, Exception) as exc:
        info['errors'].append(repr(exc))
        code = 13
    finally:
        info.update(exit_code=code, passed=code == 0, requires_review=code != 0)
        write(status, info)
        files = [f for f in out.rglob('*') if f.is_file() and not f.is_relative_to(runtime) and f.suffix != '.zip']
        checks = out/'result-sha256.json'
        write(checks, {f.relative_to(out).as_posix(): digest(f) for f in files})
        with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for path in [*files, checks]:
                z.write(path, path.relative_to(out).as_posix())
        print(archive, 'exit', code, info['errors'], flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
