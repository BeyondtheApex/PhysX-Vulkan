# SPDX-License-Identifier: Apache-2.0
"""Replay net and boxnet 110 with and without one frame of a public triangle filter.

Run from a Windows x64 developer shell. Use two existing Release Ninja builds,
a directory containing the two full CUDA references and a new output directory.
--watch separately links a CUDA library with diagnostic printf calls.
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

from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes

HERE = Path(__file__).resolve().parent
WIDTH = 308
SIZE = WIDTH * 16
MODE = 110


def build_client(build, dest, cuda):
    cache = (build / 'CMakeCache.txt').read_text(encoding='utf8').splitlines()
    root, = (Path(s.split('=', 1)[1]) for s in cache if s.startswith('PHYSX_ROOT_DIR:'))
    dll, = build.glob('lib/bin/*/release/PhysX_64.dll')
    dest.mkdir()
    for lib in dll.parent.glob('PhysX*_64.dll'):
        shutil.copy2(lib, dest)
    args = ['cl', '/nologo', '/EHsc', '/MD', '/W4', '/WX', '/wd4505', '/O2', '/std:c++17',
            '/DNDEBUG', '/I' + str(root / 'include'), '/I' + str(HERE)]
    if cuda:
        shutil.copy2(dll.parent / 'PhysXGpu.dll', dest)
        args += ['/DTEST_CUDA']
    else:
        vk = Path(os.environ['VULKAN_SDK'])
        args += ['/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1',
                 '/I' + str(vk / 'Include'), vk / 'Lib/vulkan-1.lib']
    args += [HERE / 'SurfaceNetProbe.cpp', '/Feprobe.exe', '/link', '/LIBPATH:' + str(dll.parent),
             'PhysX_64.lib', 'PhysXFoundation_64.lib', 'PhysXCommon_64.lib',
             'PhysXCooking_64.lib', 'PhysXExtensions_static_64.lib']
    subprocess.run(args, cwd=dest, check=True)


def watch(build, cuda, folder, arch):
    folder.mkdir()
    for item in [cuda / 'probe.exe', *cuda.glob('PhysX*_64.dll')]:
        shutil.copy2(item, folder)
    commands = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in commands if Path(u['file']).name == 'femClothPrimitives.cu')
    src = Path(unit['file'])
    text = src.read_text(encoding='utf8')
    pos = text.index('PxgOutputIndex indexer(mask, writer.totalContactCount);',
                     text.index('static __device__ void convexTriangleContactGen('))
    text = text[:pos] + r"""
                        if(threadIdx.x==0)
                            printf("FACE %u %u %08x %u\n",triangleId,faceIndex,mask,__popc(mask));
                        """ + text[pos:]
    for box in (True, False):
        start = text.index('void clothBoxTriangleCollision(' if box else 'void cloth_SphereContactGenLaunch(')
        pos = text.index('if (skipTriangle)' if box else 'if (!skipTriangle)', start)
        trace = r"""
    if(threadIdx.x==0 && triangleIdx==1)
    {
        float4 a=cloth.mPosition_InvMass[triIdx.x], b=cloth.mPosition_InvMass[triIdx.y], c=cloth.mPosition_InvMass[triIdx.z];
        printf("TRI %u %u-%u-%u skip %u xyz %f %f %f %f %f %f %f %f %f\n",triangleIdx,triIdx.x,triIdx.y,triIdx.z,(unsigned)skipTriangle,a.x,a.y,a.z,b.x,b.y,b.z,c.x,c.y,c.z);
    }
    """
        if not box:
            trace = trace.replace('threadIdx.x==0 && ', '').replace('triangleIdx','triangleId').replace('cloth.', 'femCloth.')
        text = text[:pos] + trace + text[pos:]
    pos = text.index('const PxU32 numPairs = PxMin(numMidphasePairsFound, stackSize);',
                     text.index('void cloth_boxTriangleContactGenLaunch('))
    text = text[:pos] + r"""
    if(threadIdx.x==0 && globalWarpIdx==0)
        printf("START npairs %u\n",numMidphasePairsFound);
    """ + text[pos:]
    start = text.index('void cloth_SphereContactGenLaunch(')
    pos = text.index('const PxU32 numPairs = PxMin(midPhasePairsFound, stackSize);', start)
    text = text[:pos] + r"""
    if(globalThreadIdx==0)
        printf("START npairs %u\n",midPhasePairsFound);
    """ + text[pos:]
    pos = text.index('PxU32 inclusiveSum = warpScan<',start)
    text = text[:pos] + r"""
    if(numContacts)
        printf("SPHERE %u %u\n",triangleId,numContacts);
    """ + text[pos:]
    obj = folder / (src.name + '.obj')
    compile_gpu_probe(folder, unit, text, arch, obj)
    link_gpu_probes(build, folder, {obj.name: obj})


def load(path, full=False):
    buf = path.read_bytes()
    if len(buf) != SIZE*4*(128 if full else 1):
        raise ValueError(f'Unexpected byte count in {path}')
    if full:
        buf = buf[MODE*SIZE*4:(MODE+1)*SIZE*4]
    values = array('f', buf)
    if not all(map(math.isfinite, values)):
        raise ValueError(f'Nonfinite sample in {path}')
    return values


def compare(a, b):
    d = [abs(x-y) for x, y in zip(a, b)]
    return dict(count=len(d), over=sum(x > 1.e-5 for x in d), peak=max(d),
                first=next((divmod(i, WIDTH) for i, v in enumerate(d) if v), None),
                bitwise=a.tobytes()==b.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['cuda', 'vulkan', 'references', 'output']:
        parser.add_argument(key, type=Path)
    parser.add_argument('--device', type=int)
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--arch', type=int)
    args = parser.parse_args()
    cuda = args.cuda.resolve(strict=True)
    refs = args.references.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    build_client(cuda, out/'cuda', True)
    build_client(args.vulkan.resolve(strict=True), out/'vulkan', False)
    names = ['cuda', 'vulkan']
    if args.watch:
        watch(cuda, out/'cuda', out/'watch', args.arch)
        names.append('watch')
    report = {}
    for shape in ['net', 'boxnet']:
        fields = {name: load(refs/f'surface-{shape}{suffix}-v1.ref', True)
                  for name, suffix in [('first', ''), ('second', '-repeat')]}
        comparisons = {'first vs second': compare(fields['first'], fields['second'])}
        for name in names:
            dest = out/name
            for mode in ['raw', 'filter']:
                path = dest/(shape+'-'+mode+'.bin')
                cmd = [dest/'probe.exe', path, mode, shape]
                if name=='vulkan' and args.device is not None:
                    cmd += ['--device', str(args.device)]
                with path.with_suffix('.log').open('xb') as log:
                    subprocess.run(cmd, cwd=dest, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   env={**os.environ, 'VK_LAYER_VALIDATE_SYNC': '1'})
                key = name+'-'+mode
                fields[key] = load(path)
                for reference in ['first', 'second'] + (['cuda-'+mode] if name!='cuda' else []):
                    comparisons[key+' vs '+reference] = compare(fields[key], fields[reference])
        report[shape] = dict(sha256={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in fields.items()},
                             comparisons=comparisons)
        for key, stats in comparisons.items():
            print(shape, key, stats)
    (out/'measurements.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
