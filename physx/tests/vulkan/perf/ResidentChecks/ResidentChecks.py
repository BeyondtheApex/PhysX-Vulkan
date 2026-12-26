# SPDX-License-Identifier: Apache-2.0
"""Run or recheck a standalone Vulkan ResidentChecks bundle.

ResidentChecks.py --out NEW [--device 0] [--uuid HEX] [--validation]
ResidentChecks.py --verify RESULTS [--bin BUNDLE] [--uuid HEX]
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
V1_FILES = ('Accel.exe', 'Sweep.exe', 'LeanContacts.exe', 'ResidentChecks.py', 'README.zh-CN.md',
            'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll', 'PhysXFoundation_64.dll')
FILES = V1_FILES + ('CrossFrame.exe',)
# d858764 runner, LF and CRLF checkouts. For replay only.
V1_RUNNERS = {'c1d92bb2212f792f15c40d96d32ad3a4974ccd4be7e451c9d64afdeaa0253e94',
              'a8a4eff32272a59e6fef0c3a398e4c6bd64c6476784d4339a91820f2c1ae2151'}
CASES = {f'accel-{s}-{w}': ['Accel.exe', s, w]
         for s in ('pgs', 'tgs', 'every') for w in ('0', '4', '8')}
for solver in ('pgs', 'tgs'):
    CASES['sweep-' + solver] = ['Sweep.exe', solver]
    CASES['lean-' + solver] = ['LeanContacts.exe', solver, 'lean-' + solver + '.bin']
V1_CASES = CASES.copy()
for solver in ('pgs', 'tgs'):
    for scene in ('direct', 'mirror'):
        CASES[f'cross-{solver}-{scene}'] = ['CrossFrame.exe', solver, scene]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text('utf-8-sig'))


def check_runner(hashes, version):
    allowed = V1_RUNNERS if version == 1 else {sha(Path(__file__).read_bytes())}
    require(hashes['ResidentChecks.py'] in allowed, 'runner mismatch')


def package(root, version=2):
    expected = load(root / 'ResidentChecks.sha256.json')
    actual = {name: sha((root / name).read_bytes()) for name in (V1_FILES if version == 1 else FILES)}
    require(actual == expected, 'ResidentChecks package mismatch')
    check_runner(actual, version)
    return actual


def decode_contacts(data):
    # Sorted records from LeanContacts.cpp. The 17 skipped bytes in the
    # patch cover material flags, internal flags, indices and reserved words.
    row = struct.Struct('<I11fHB17x5f12fI')
    require(row.size == 140 and len(data) == 4097 * row.size, 'bad payload size')
    expected = {(4 * (i % 96) - 190, 4 * (i // 96) - 120)
                for i in range(1, 5121) if i % 5 != 4}
    expected.add((0, 120))
    last, positive, anchors = -1, 0, 0
    low, high = math.inf, 0.
    for k, fields in enumerate(row.iter_unpack(data)):
        ref, scale, normal, material = fields[0], fields[1:5], fields[5:8], fields[8:12]
        start, count = fields[12:14]
        x, y, z, separation, impulse = fields[14:19]
        friction, n = fields[19:31], fields[31]
        require(last < ref < 0xffffffff, f'row {k} invalid shape ordering')
        last = ref
        require(scale == (1., 1., 1., 1.) and material == (0., .5, .5, 0.)
                and (start, count) == (0, 1), f'row {k} unexpected patch')
        require(all(math.isfinite(v) for v in (*normal, x, y, z, separation, impulse)),
                f'row {k} nonfinite contact')
        require(max(abs(normal[0]), abs(normal[1] + 1.), abs(normal[2])) < 1e-5,
                f'row {k} wrong contact normal')
        key = round(x), round(z)
        require(key in expected and max(abs(x-key[0]), abs(z-key[1]), abs(y-1.0625),
                                        abs(separation+.0625)) < 1e-4, f'row {k} wrong sphere or penetration')
        expected.remove(key)
        require(impulse >= 0 and n <= 2, f'row {k} invalid impulse or anchor count')
        require(all(math.isfinite(v) for v in (*friction[:3*n], *friction[6:6+3*n])),
                f'row {k} nonfinite friction anchor')
        positive += int(impulse > 0)
        anchors += n
        low, high = min(low, impulse), max(high, impulse)
    require(not expected and positive, 'missing contacts or no normal response')
    return dict(rows=4097, positive=positive, anchors=anchors, minImpulse=low, maxImpulse=high,
                bytes=len(data), sha256=sha(data))


def decode_cross(lines, solver, scene):
    # CONFIG, GPU, alternating STEP/SNAPSHOT, RESULT. Reject any extra diagnostics.
    require(len(lines) == 47 and lines[0].startswith('CONFIG ') and lines[1].startswith('Regression GPU ')
            and lines[-1] == f'RESULT solver={solver} scene={scene} success=1 sdkErrors=0',
            'incomplete cross-frame log, unexpected output or SDK error')
    direct = int(scene == 'direct')
    positive = []
    for frame in range(22):
        live = 4097 - int(5 <= frame < 9) - int(6 <= frame < 8)
        mode = 0 if direct else 1 if 11 <= frame <= 12 else 2 if 15 <= frame <= 17 else 0
        step, snapshot = lines[2+2*frame:4+2*frame]
        require(step == f'STEP direct={direct} frame={frame} live={live} mode={mode}',
                f'wrong step at frame {frame}')
        match = re.fullmatch(rf'SNAPSHOT pairs={live} positive=([0-9]+) bytes={16+208*live}', snapshot)
        require(match and int(match[1]) <= (0 if mode == 1 else live),
                f'wrong snapshot at frame {frame}')
        positive.append(int(match[1]))
    require(any(positive), 'no normal response')
    return dict(scene=scene, frames=22, positivePerFrame=positive)


def parse(raw, args, device, validation, out):
    text = raw.decode('utf-8', 'replace')
    require(not re.search(r'VUID-|SYNC-HAZARD|Validation Error|VK_ERROR_', text, re.I),
            'Vulkan diagnostic in log')
    lines = text.splitlines()

    def one(prefix):
        matches = [line for line in lines if line.startswith(prefix)]
        require(len(matches) == 1, 'missing or duplicate ' + prefix)
        return matches[0]

    requested = 'auto' if device is None else str(device)
    require(one('CONFIG ') == f'CONFIG device={requested} validation={int(validation)}',
            'wrong device request or validation mode')
    gpu = re.fullmatch(r'Regression GPU vendor=([a-f0-9]{4,8}) device=([a-f0-9]{4,8}) '
                       r'driver=([a-f0-9]{8}) api=([a-f0-9]{8}) uuid=([a-f0-9]{32}) name=(.+)',
                       one('Regression GPU '))
    require(gpu, 'invalid Vulkan device identity')
    identity = dict(zip(('vendor', 'device', 'driver', 'api', 'uuid', 'name'), gpu.groups()))
    client, solver = args[:2]
    state = dict(gpu=identity, solver=solver)
    if client == 'Accel.exe':
        workers = args[2]
        require(one('RESULT ') == f'RESULT solver={solver} workers={workers} bodies=8209 frames=96 '
                'accel=1 sdkErrors=0', 'wrong acceleration case or SDK errors')
        state.update(workers=int(workers), bodies=8209, frames=96)
    elif client == 'Sweep.exe':
        require(one('Sweep ') == 'Sweep 80 frames 8194 actors found=16388 persist=131104 lost=16388',
                'wrong sweep event counts')
        require(one('RESULT ') == f'RESULT solver={solver} sweep=1 sdkErrors=0', 'wrong sweep result')
        state.update(frames=80, actors=8194, found=16388, persist=131104, lost=16388)
    elif client == 'CrossFrame.exe':
        state.update(decode_cross(lines, solver, args[2]))
    elif client == 'LeanContacts.exe':
        nodes = re.fullmatch(r'NODES live=4097 first=([0-9]+) last=([0-9]+) empty=0 multi=0 expected=4097',
                             one('NODES '))
        require(nodes and int(nodes[1])+4097 <= int(nodes[2]) < 0xffffffff, 'expected sparse node range')
        require(one('CONTACTS ') == 'CONTACTS pairs=4097 bytes=852192 status=0', 'invalid contact header')
        require(one('RESULT ') == f'RESULT solver={solver} shapes=1 sdkErrors=0', 'wrong shape result')
        dump = decode_contacts((out / args[2]).read_bytes())
        require(one('PAYLOAD ') == 'PAYLOAD rows={rows} positive={positive} anchors={anchors}'.format(**dump),
                'contact field totals disagree with log')
        state.update(contacts=dump, first=int(nodes[1]), last=int(nodes[2]))
    else:
        raise ValueError('unknown client')
    return state


def command(case, device, validation):
    args = CASES[case].copy()
    if device is not None:
        args += ['--device', str(device)]
    if validation:
        args.append('--validation')
    return args


def verify(out, root=None, uuid=None):
    result = load(out / 'result.json')
    version = result['version']
    require(result['suite'] == 'ResidentChecks' and type(version) is int and version in (1, 2)
            and result['passed'] is True and 'error' not in result, 'unsuccessful or incomplete run')
    files, cases = (V1_FILES, V1_CASES) if version == 1 else (FILES, CASES)
    hashes = result['sha256']
    require(isinstance(hashes, dict) and set(hashes) == set(files)
            and all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes.values()),
            'invalid package digest list')
    check_runner(hashes, version)
    if root:
        require(hashes == package(root, version), 'result is from another build')
    device, validation = result['device'], result['validation']
    require(device is None or type(device) is int and 0 <= device < 0xffffffff, 'invalid index')
    require(type(validation) is bool and isinstance(result['cases'], dict)
            and set(result['cases']) == set(cases), 'bad case matrix')
    for case, args in cases.items():
        row = result['cases'][case]
        require(row['command'] == command(case, device, validation) and type(row['exit']) is int and row['exit'] == 0
                and row['passed'] is True and 'error' not in row, case + ' execution failed')
        raw = (out / (case + '.log')).read_bytes()
        require(row['sha256'] == sha(raw), case + ' log digest mismatch')
        state = parse(raw, args, device, validation, out)
        if 'contacts' in state:
            require(row['dump_sha256'] == state['contacts']['sha256'], case + ' payload digest mismatch')
        require(row['state'] == state and result['gpu'] == state['gpu'], case + ' record mismatch')
        for target in (uuid, result['expected_uuid']):
            require(target is None or target == state['gpu']['uuid'], case + ' GPU UUID mismatch')
    return result['gpu'], len(cases)


def run(args):
    root, out = (args.bin or HERE).resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(suite='ResidentChecks', version=2, passed=False, cases={}, gpu=None, device=args.device,
                  expected_uuid=args.uuid, validation=args.validation)
    def checkpoint():
        temp = out / 'result.partial'
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), 'utf-8')
        temp.replace(out / 'result.json')
    checkpoint()
    try:
        result['sha256'] = package(root)
        env = {k:v for k,v in os.environ.items() if not k.upper().startswith('CUDA')}
        if os.name == 'nt':
            import ctypes
            win = Path(os.environ['SystemRoot'])
            env['PATH'] = os.pathsep.join(map(str, (win / 'System32', win)))
            # Children inherit the process error mode. Keep missing runtime
            # and crash errors on the unattended status/log path.
            kernel = ctypes.windll.kernel32
            kernel.SetErrorMode(kernel.GetErrorMode() | 0x0001 | 0x0002 | 0x8000)
        if args.validation:
            env['VK_LAYER_VALIDATE_SYNC'] = '1'
        for case, spec in CASES.items():
            cmd = command(case, args.device, args.validation)
            row = result['cases'][case] = dict(command=cmd, passed=False, exit=None)
            log = out / (case + '.log')
            try:
                with log.open('xb') as stream:
                    row['exit'] = sp.run([str(root / cmd[0]), *cmd[1:]], cwd=out, env=env,
                        stdin=sp.DEVNULL, stdout=stream, stderr=sp.STDOUT, timeout=args.timeout,
                        creationflags=getattr(sp, 'CREATE_NO_WINDOW', 0)).returncode
                require(row['exit'] == 0, f"process exit {row['exit']}")
                state = row['state'] = parse(log.read_bytes(), spec, args.device, args.validation, out)
                if result['gpu'] is None:
                    result['gpu'] = state['gpu']
                require(state['gpu'] == result['gpu'], 'GPU changed between cases')
                require(args.uuid is None or args.uuid == state['gpu']['uuid'], 'GPU UUID mismatch')
                row['passed'] = True
            except (ValueError, OSError, sp.TimeoutExpired) as exc:
                row['error'] = str(exc)
            if spec[0] == 'LeanContacts.exe' and (out / spec[2]).is_file():
                row['dump_sha256'] = sha((out / spec[2]).read_bytes())
            if log.exists():
                row['sha256'] = sha(log.read_bytes())
            checkpoint()
            print(case, row.get('error', 'PASS'), flush=True)
        require(all(row['passed'] for row in result['cases'].values()), 'resident checks failed')
        require(package(root) == result['sha256'], 'package changed during execution')
        result['passed'] = True
        checkpoint()
        return verify(out, root, args.uuid)
    except Exception as exc:
        result.update(passed=False, error=str(exc))
        checkpoint()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='create a fresh results directory')
    mode.add_argument('--verify', type=Path, help='recheck saved logs without running the GPU')
    parser.add_argument('--bin', type=Path, help='bundle directory, optional binary check for --verify')
    parser.add_argument('--device', type=int, help='Vulkan physical device index, automatic by default')
    parser.add_argument('--uuid', type=str.lower, help='require this 32-digit Vulkan UUID')
    parser.add_argument('--validation', action='store_true', help='request Khronos validation and synchronization checks')
    parser.add_argument('--timeout', type=int, help='positive per-case timeout in seconds, default 300')
    args = parser.parse_args()
    if args.verify and (args.device is not None or args.validation or args.timeout is not None):
        parser.error('--device, --validation and --timeout apply to --out only')
    if args.device is not None and not 0 <= args.device < 0xffffffff:
        parser.error('invalid physical device index')
    if args.uuid is not None and not re.fullmatch('[0-9a-f]{32}', args.uuid):
        parser.error('expected 32 hexadecimal digits')
    if args.timeout is not None and args.timeout < 1:
        parser.error('timeout must be positive')
    args.timeout = args.timeout or 300
    try:
        gpu, count = verify(args.verify, args.bin, args.uuid) if args.verify else run(args)
        print(f'PASS ResidentChecks {count}/{count}', gpu['uuid'])
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print('FAIL ResidentChecks', exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
