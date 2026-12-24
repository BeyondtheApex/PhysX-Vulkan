# SPDX-License-Identifier: Apache-2.0
"""Isolate particle heightfield count overwrite in a private CUDA build.
Run the Vulkan client with --mixed-field on each .ref, keeping the official
field trace separate from the two independent controls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe


def record(folder, exe, mode, name):
    path = folder / name
    with path.with_suffix('.log').open('xb') as log:
        subprocess.run([exe, mode, path], cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    if path.stat().st_size != 2 * 12 * 129 * 8 * 4:
        raise ValueError('Incomplete trace: ' + name)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path, help='Pinned CUDA Ninja release build')
    parser.add_argument('reference', type=Path, help='CUDA ParticleTerrainClient executable')
    parser.add_argument('output', type=Path, help='New diagnostic directory')
    parser.add_argument('--arch', type=int)
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    exe = args.reference.resolve(strict=True)
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for mode in ('field', 'quad'):
        name = 'stock-' + mode + '.ref'
        hashes[name] = record(folder, exe, '--mixed-' + mode, name)

    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'particleSystemHFMidPhaseCG.cu')
    source = Path(unit['file']).read_text(encoding='utf8')
    # One SDF plus two terrain triangles fits the twelve-contact limit.
    # Only remove the non-atomic store clobbering the earlier atomic add.
    store = 'sScratch->oneWayContactCounts[particleIndex] = contactWritten;'
    if source.count(store) != 1:
        raise ValueError('Expected one assignment in particleSystemHFMidPhaseCG.cu')
    probe = folder / 'probe'
    probe.mkdir()
    build_gpu_probe(build, probe, unit, source.replace(store, ''), args.arch)
    for name in (exe.name, 'PhysX_64.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(exe.parent / name, probe)
    name = 'diagnostic-field.ref'
    hashes[name] = record(folder, probe / exe.name, '--mixed-field', name)
    (folder / 'manifest.json').write_text(json.dumps({'arch': args.arch, 'sha256': hashes}, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
