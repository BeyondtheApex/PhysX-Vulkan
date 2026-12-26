# SPDX-License-Identifier: Apache-2.0
"""Build one isolated public Vulkan client in a fresh output directory."""
from pathlib import Path
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import Replay as audit

SDK_MANIFEST = 'b977d76ed182e5309f31d3ba289143863198028858e3486fdfa06505328b4cf0'
LIBS = ['PhysXCooking_64', 'PhysXExtensions_static_64', 'PhysX_64',
        'PhysXCommon_64', 'PhysXFoundation_64', 'PhysXPvdSDK_static_64']
DLLS = ['PhysX_64.dll', 'PhysXCooking_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll']


def sdk_files(sdk):
    raw = (sdk/'manifest.json').read_bytes()
    audit.require(audit.sha(raw) == SDK_MANIFEST, 'Expected SDK 89cc79b from the preview')
    manifest = json.loads(raw)
    hashes = manifest['sha256']
    names = [f'lib/{name}.lib' for name in LIBS] + [f'bin/{name}' for name in DLLS]
    headers = {path.relative_to(sdk).as_posix() for path in (sdk/'include').rglob('*') if path.is_file()}
    audit.require(headers == {name for name in hashes if name.startswith('include/')}, 'Unexpected header inventory')
    for filename in sorted(headers) + names:
        audit.require(audit.sha((sdk/filename).read_bytes()) == hashes[filename], 'SDK mismatch: '+filename)
    return hashes


def execute(cmd, out, log):
    with (out/log).open('xb') as stream:
        result = subprocess.run(cmd, cwd=out, stdout=stream, stderr=subprocess.STDOUT)
    (out/(log+'.exit.txt')).write_text(str(result.returncode)+'\n', encoding='ascii')
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk', type=Path, required=True, help='Extracted preview SDK')
    parser.add_argument('--ref', type=Path, help='M210 surface-height-v1.ref or ref directory')
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--device', type=int, required=True, help='Vulkan physical device index')
    args = parser.parse_args()
    if not 0 <= args.device < 0xffffffff:
        parser.error('invalid device index')
    sdk, out = args.sdk.resolve(), args.out.resolve()
    audit.require(not out.is_relative_to(sdk) and not out.is_relative_to(ROOT), 'Use a separate output directory')
    compiler = shutil.which('cl.exe')
    audit.require(os.name == 'nt' and compiler and os.getenv('VULKAN_SDK'), 'Need x64 Native Tools and Vulkan SDK')
    vulkan = Path(os.environ['VULKAN_SDK']).resolve()
    audit.require((vulkan/'Lib/vulkan-1.lib').is_file(), 'missing Vulkan loader import library')
    audit.check_files()
    reference = audit.reference(args.ref)
    hashes = sdk_files(sdk)
    out.mkdir(parents=True, exist_ok=False)
    (out/audit.NAME).write_bytes(reference[0])
    for dll in DLLS:
        shutil.copyfile(sdk/'bin'/dll, out/dll)
        audit.require(audit.sha((out/dll).read_bytes()) == hashes['bin/'+dll], dll)
    cmd = [compiler, '/O2', '/MD', '/EHsc', '/std:c++17', '/utf-8', '/DNDEBUG',
           '/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1', '/DNOMINMAX',
           '/I'+str(sdk/'include'), '/I'+str(vulkan/'Include'), str(ROOT/'fixture/Capture.cpp'),
           '/FoCapture.obj', '/FeCapture.exe', '/link', '/MACHINE:X64', '/LIBPATH:'+str(sdk/'lib'),
           *[name+'.lib' for name in LIBS], str(vulkan/'Lib/vulkan-1.lib')]
    code = execute(cmd, out, 'build.log')
    if code:
        print('Build failed. See build.log')
        return 2
    actual = out/'actual.fp32'
    code = execute([str(out/'Capture.exe'), '--device', str(args.device)], out, 'capture.log')
    log = (out/'capture.log').read_text(encoding='utf-8', errors='replace')
    print(log)
    info = {'device_index': args.device, 'sdk_manifest': SDK_MANIFEST,
            'capture_exit': code, 'reference': audit.sha(reference[0]),
            'files': {name: audit.sha((out/name).read_bytes()) for name in
                      [*DLLS, 'Capture.exe', 'capture.log', actual.name] if (out/name).is_file()}}
    if actual.is_file() and actual.stat().st_size == 4*audit.N:
        info['comparison'] = audit.analyze(out/audit.NAME, actual)['separate_capture']
    (out/'result.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    if code not in (0,7):
        return code if 1 <= code <= 255 else 6
    if ('Regression GPU vendor=' not in log or 'comparison' not in info or
            re.search(r'Validation Error|SYNC-HAZARD|VUID-', log, re.I)):
        return 6
    detail = info['comparison']['vs_stock']
    expected = 'Surface height full: {over}/{checked} above 1e-5, max {peak[diff]:.9g}, parity '.format(**detail)
    expected += 'passed' if detail['passed'] else 'FAILED'
    if expected not in log or code != (0 if detail['passed'] else 7):
        return 6
    return code


if __name__ == '__main__':
    raise SystemExit(main())
