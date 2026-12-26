# SPDX-License-Identifier: Apache-2.0
"""Run the standalone Vulkan mixed CCD regression, or verify a saved result offline.

Build.ps1 -Build BUILD -Output NEW -Client MixedCcd
python -IB NEW/MixedCcd.py --out results [--device 0] [--uuid HEX] [--validation]
python -IB NEW/MixedCcd.py --verify results [--bin NEW]

The client uses a private scene accessor. Keep its four matching PhysX DLLs,
MixedCcd.py and MixedCcd.sha256.json together. Execution requires the x64
MSVC runtime and a Vulkan driver. Only --validation requires validation layers.
No Python packages, CUDA, desktop session or network connection are needed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
FILES = ('MixedCcd.exe', 'MixedCcd.py', 'PhysX_64.dll', 'PhysXCommon_64.dll',
         'PhysXCooking_64.dll', 'PhysXFoundation_64.dll')
CASES = {f'{s}-{w}': [s, w] for s in ('pgs', 'tgs') for w in ('0', '4')}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    return json.loads(path.read_text('utf-8-sig'))


def package(root):
    expected = load(root / 'MixedCcd.sha256.json')
    actual = {name: sha((root / name).read_bytes()) for name in FILES}
    require(actual == expected, 'MixedCcd package mismatch')
    require(actual['MixedCcd.py'] == sha(Path(__file__).read_bytes()), 'runner mismatch')
    return actual


def parse(raw, solver, workers, device, validation):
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
    speed = re.fullmatch(r'LINK defaultMax=(\S+) testMax=(\S+)', one('LINK '))
    require(speed and math.isfinite(float(speed[1])) and float(speed[2]) == 512,
            'unexpected link speed configuration')
    found = re.fullmatch(r'SWEEP frame=(\d+) frozen=0 found=580 ccd=580 hitRigid=513 hitLinks=67 '
                         r'badRigid=0 badLinks=0 badThaw=0 x=(\S+) tipX=(\S+)', one('SWEEP '))
    require(found, 'unexpected CCD events, thaw, or raycast result')
    frame, x, tip = int(found[1]), float(found[2]), float(found[3])
    require(1 <= frame < 144 and -2 < x < 0 and -2 < tip < 0, 'invalid sweep frame or position')
    settled = [line for line in lines if line.startswith('SETTLE ')]
    expected = [f'SETTLE frame={i} frozen=0' for i in range(0, frame - 1, 32)]
    expected.append(f'SETTLE frame={frame-1} frozen=257')
    require(settled == expected, 'incomplete freeze sequence')
    require(one('RESULT ') == f'RESULT solver={solver} workers={workers} mixed=1 sdkErrors=0',
            'solver, worker count or SDK status mismatch')
    return dict(gpu=identity, freeze=frame-1, sweep=frame, found=580, ccd=580,
                rigid=513, links=67, thawed=257, x=x, tipX=tip)


def command(case, device, validation):
    args = ['MixedCcd.exe', *CASES[case]]
    if device is not None:
        args += ['--device', str(device)]
    if validation:
        args.append('--validation')
    return args


def verify(out, root=None, uuid=None):
    result = load(out / 'result.json')
    require(result['version'] == 1 and result['passed'] is True, 'unsuccessful or incomplete run')
    hashes = result['sha256']
    require(set(hashes) == set(FILES) and all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes.values()),
            'invalid package digest list')
    if root:
        require(hashes == package(root), 'result is from another build')
    device, validation = result['device'], result['validation']
    require(device is None or type(device) is int and 0 <= device < 0xffffffff, 'invalid index')
    require(type(validation) is bool and set(result['cases']) == set(CASES), 'bad case matrix')
    for case, args in CASES.items():
        row = result['cases'][case]
        require(row['command'] == command(case, device, validation) and row['exit'] == 0
                and row['passed'] is True and 'error' not in row, case + ' execution failed')
        raw = (out / (case + '.log')).read_bytes()
        require(row['sha256'] == sha(raw), case + ' log digest mismatch')
        state = parse(raw, *args, device, validation)
        require(row['state'] == state and result['gpu'] == state['gpu'], case + ' record mismatch')
        for target in (uuid, result['expected_uuid']):
            require(target is None or target == state['gpu']['uuid'], case + ' GPU UUID mismatch')
    return result['gpu']


def run(args):
    root, out = (args.bin or HERE).resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(version=1, passed=False, cases={}, gpu=None, device=args.device,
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
                    row['exit'] = sp.run([str(root / cmd[0]), *cmd[1:]], cwd=root, env=env,
                        stdin=sp.DEVNULL, stdout=stream, stderr=sp.STDOUT, timeout=args.timeout,
                        creationflags=getattr(sp, 'CREATE_NO_WINDOW', 0)).returncode
                require(row['exit'] == 0, f"process exit {row['exit']}")
                state = row['state'] = parse(log.read_bytes(), *spec, args.device, args.validation)
                if result['gpu'] is None:
                    result['gpu'] = state['gpu']
                require(state['gpu'] == result['gpu'], 'GPU changed between cases')
                require(args.uuid is None or args.uuid == state['gpu']['uuid'], 'GPU UUID mismatch')
                row['passed'] = True
            except (ValueError, OSError, sp.TimeoutExpired) as exc:
                row['error'] = str(exc)
            if log.exists():
                row['sha256'] = sha(log.read_bytes())
            checkpoint()
            print(case, row.get('error', 'PASS'), flush=True)
        require(all(row['passed'] for row in result['cases'].values()), 'mixed CCD cases failed')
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
        gpu = verify(args.verify, args.bin, args.uuid) if args.verify else run(args)
        print('PASS mixed CCD 4/4', gpu['uuid'])
        return 0
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print('FAIL mixed CCD', exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
