# SPDX-License-Identifier: Apache-2.0
"""Capture tetrahedral SDF reflections, element filters and filter release.

Keep the official CUDA trace and a radius-only CUDA control separate.
Neither a control match nor a geometric check replaces the raw comparison.
"""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe
from VolumeTerrainOrder import HERE, copy_runtime, unit

STRIDE = 16*16 + 8 + 13
FRAMES = 4
COUNT = 8


def build_control(build, folder, arch, zero=False):
    u = unit(build, 'softbodySoftbodyMidPhase.cu')
    src = Path(u['file'])
    header = src.parent / 'sdfCollision.cuh'
    text = header.read_text(encoding='utf8')
    key = 'boundingSphereRadius /= PxMin(scale1.scale.x, PxMin(scale1.scale.y, scale1.scale.z));'
    pos = text.index(key, text.index('findInterestingTets('), text.index('findInterestingTrianglesA('))
    text = text[:pos] + 'boundingSphereRadius /= scale1.scale.abs().minElement();' + text[pos+len(key):]
    (folder / header.name).write_text(text, encoding='utf8')
    source = src.read_text(encoding='utf8')
    if zero:
        # Optional, independent zero-isosurface probe. This is never part
        # of the radius-only control or the official CUDA binary.
        pos = source.index(';', source.index('sep = doTetrahedronSDFCollision(')) + 1
        source = source[:pos] + r"""
            if(sep==0.f && contactPos==contactPos.maximum(sdfTexture.sdfBoxLower).minimum(sdfTexture.sdfBoxHigher))
            {
                const PxVec3 g=PxVolumeGrad(sdfTexture, contactPos).getNormalized();
                const PxReal h=sdfTexture.sdfDx;
                printf("Zero %u p %.9g %.9g %.9g n %.9g %.9g %.9g g %.9g %.9g %.9g h %.9g pair %.9g %.9g\n",
                       ind,contactPos.x,contactPos.y,contactPos.z,contactDir.x,contactDir.y,contactDir.z,
                       g.x,g.y,g.z,h,PxSdfDistance(sdfTexture,contactPos-h*g),PxSdfDistance(sdfTexture,contactPos+h*g));
                contactDir=g;
            }
""" + source[pos:]
    build_gpu_probe(build, folder, u, source, arch)


def build_client(build, folder, cuda, library=None):
    folder.mkdir()
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent, folder)
    shutil.copy2(library or binary, folder / binary.name)
    source = Path(unit(build, 'softbodySoftbodyMidPhase.cu' if cuda else 'VolumeRigid.cpp')['file'])
    sdk = next(p for p in source.parents if (p / 'include/PxPhysicsAPI.h').is_file())
    if cuda:
        shutil.copy2(binary.parent / 'PhysXGpu.dll', folder)
        opts = ['/DTEST_CUDA']
    else:
        vk = Path(os.environ['VULKAN_SDK'])
        opts = ['/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1', '/I'+str(vk / 'Include'),
                vk / 'Lib/vulkan-1.lib']
    src = Path(__file__).resolve().with_suffix('.cpp')
    subprocess.run(['cl', '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/W4', '/WX',
                    '/DNDEBUG', '/I'+str(HERE), '/I'+str(sdk / 'include'), *opts, src, '/Feclient.exe',
                    '/link', '/LIBPATH:'+str(binary.parent), 'PhysX_64.lib', 'PhysXCommon_64.lib',
                    'PhysXCooking_64.lib', 'PhysXFoundation_64.lib', 'PhysXExtensions_static_64.lib'],
                   cwd=folder, check=True)


def run(folder, start, device):
    output = folder / f'{start}.bin'
    log = folder / f'{start}.log'
    cmd = [folder / 'client.exe', output, str(start)]
    if device is not None:
        cmd.extend(['--device', str(device)])
    with log.open('xb') as f:
        subprocess.run(cmd, cwd=folder, env=dict(os.environ, VK_LAYER_VALIDATE_SYNC='1'),
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    text = log.read_text(encoding='utf8', errors='replace')
    if any(marker in text for marker in ('VUID-', 'Validation Error', 'SYNC-HAZARD', 'invalid parameter')):
        raise ValueError(f'Check {log}')
    values = array('f', output.read_bytes())
    if len(values) != COUNT*FRAMES*STRIDE or not all(map(math.isfinite, values)):
        raise ValueError(output)
    leading = {}
    for line in text.splitlines():
        if line.startswith('Leading '):
            mode, *ids = map(int, line.split()[1:])
            if len(ids) != 4 or len(set(ids)) != 4 or min(ids) < 0 or max(ids) >= 16:
                raise ValueError(line)
            leading[mode] = ids
    return values, leading


def compare(a, b, start):
    delta = [abs(x-y) for x,y in zip(a,b)]
    first = next((i for i,v in enumerate(delta) if v > 1e-5), None)
    where = None if first is None else [start+first//(FRAMES*STRIDE), first//STRIDE%FRAMES,
                                        first%STRIDE, a[first], b[first]]
    return dict(total=len(a), unequal=sum(v != 0 for v in delta), over=sum(v > 1e-5 for v in delta),
                peak=max(delta), first_over=where)


def geometry(data, leading, start):
    # The box spans x in [-2.5,0] for every sign pattern. On the first
    # step an unfiltered leading vertex must move toward positive x.
    # On frame 2 the release makes all four query vertices active.
    filtered = (start >> 3) & 3
    failures = []
    samples, velocity = [], []
    for i in range(COUNT):
        initial = (i-3)/512 if start==512 else (0.0 if start & 32 else -.015625)
        ids = leading[start+i]
        velocity.append([data[STRIDE*FRAMES*i+64+4*v] for v in ids])
        for f in (0,2):
            base = STRIDE*(FRAMES*i+f)
            x = [data[base+4*v] for v in ids]
            samples.append(x)
            for j,p in enumerate(x):
                masked = filtered and not f and j in (0,2)
                if (abs(p-initial) > 1e-5 if masked else p <= initial):
                    failures.append([start+i,f,j,p])
    return dict(failures=failures, leading_x=samples, first_vx=velocity)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cuda','vulkan','output'):
        p.add_argument(name, type=Path)
    p.add_argument('--arch', type=int)
    p.add_argument('--device', type=int)
    p.add_argument('--library', type=Path, help='private Vulkan PhysX_64.dll matching the given build')
    p.add_argument('--blocks', type=int, nargs='+', default=[8])
    p.add_argument('--zero', action='store_true', help='also capture a separate CUDA zero-normal control')
    args = p.parse_args()
    if any(n < 0 or n > 512 or n % 8 for n in args.blocks) or len(set(args.blocks)) != len(args.blocks):
        p.error('Use unique multiples of eight in [0,512]')
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    build_client(args.cuda.resolve(), dest / 'stock', True)
    build_client(args.vulkan.resolve(), dest / 'vulkan', False, args.library)
    versions = ['stock','vulkan','radius']
    if args.zero:
        versions.append('zero')
    for version in versions[2:]:
        folder = dest / version
        folder.mkdir()
        for item in (dest / 'stock').iterdir():
            if item.name == 'client.exe' or item.name.endswith('_64.dll'):
                shutil.copy2(item, folder)
        build_control(args.cuda.resolve(), folder, args.arch, version=='zero')
    result = {'dlls': {}, 'blocks': {}}
    for version in versions:
        binary = dest / version / ('PhysX_64.dll' if version == 'vulkan' else 'PhysXGpu.dll')
        result['dlls'][version] = hashlib.sha256(binary.read_bytes()).hexdigest()
    failed = False
    for n in args.blocks:
        rows = {key: run(dest / key, n, args.device if key=='vulkan' else None) for key in versions}
        report = {key: compare(rows[key][0], rows['vulkan'][0], n) for key in versions if key != 'vulkan'}
        report['geometry'] = {key: geometry(*row,n) for key,row in rows.items()}
        report['sha256'] = {key:hashlib.sha256(row[0].tobytes()).hexdigest() for key,row in rows.items()}
        result['blocks'][n] = report
        print(n, {k:v for k,v in report.items() if k in versions}, flush=True)
        failed |= bool(report['stock']['over'] or report['radius']['over'] or report['geometry']['vulkan']['failures'])
    (dest / 'summary.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
    if failed:
        raise SystemExit(7)


if __name__ == '__main__':
    main()
