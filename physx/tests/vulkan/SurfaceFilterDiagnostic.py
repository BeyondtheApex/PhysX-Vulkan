# SPDX-License-Identifier: Apache-2.0
"""Isolate missing cloth filter lookups and stale adaptive pair history in CUDA.

Uses only the existing maskduo and maskself fixtures. Every triangle in
these two fixtures has its own three vertices. Inferring the source face
from all three vertex keys is therefore unambiguous for the edge test here,
but is not a general solution for shared vertices. No stock files are changed.
"""
import argparse
from array import array
import json
import math
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes, split

HERE = Path(__file__).resolve().parent
SAMPLE = [0, 3, 5, 9, 15, 16, 23]
CASES = {'maskduo': ('Pair', '4', 128, 88), 'maskself': ('Self', 'maskself', 64, 80)}


def once(text, key, replacement):
    if text.count(key) != 1:
        raise ValueError(f'Unexpected number of occurrences of {key}')
    return text.replace(key, replacement)


def apply_filter(text):
    key = 'struct ClothTreeVertexTraverser'
    helper = """
static __device__ bool maskVT(const PxgNonRigidFilterPair* keys, PxU32 count,
                              PxU32 ownerA, PxU32 vertex, PxU32 ownerB, PxU32 triangle)
{
    const PxU32 x=PxEncodeClothIndex(ownerA, vertex);
    const PxU32 y=PxEncodeClothIndex(ownerB, triangle);
    return find(keys,count,x,y)
        || find(keys,count,x,PxEncodeClothIndex(ownerB,PX_MAX_NB_DEFORMABLE_SURFACE_TRI))
        || find(keys,count,PxEncodeClothIndex(ownerA,PX_MAX_NB_DEFORMABLE_SURFACE_VTX),y);
}
"""
    text = once(text, key, helper + key)
    text = once(text, 'if(primitiveIndex < numTriangles)',
                '''if(primitiveIndex < numTriangles &&
          !maskVT(clothClothPairs,numClothClothPairs,clothId0,vertexIdx,clothId1,primitiveIndex))''')
    key = 'struct ClothTreeEdgeTraverser\n{'
    text = once(text, key, key + '\n    const PxgNonRigidFilterPair* keys; PxU32 numKeys;')
    text = once(text, 'if(primitiveIndex < numTriangles & (clothId0 != clothId1 | t0_index > primitiveIndex))',
                '''if((primitiveIndex < numTriangles & (clothId0 != clothId1 | t0_index > primitiveIndex)) &&
          !(maskVT(keys,numKeys,clothId0,t0_triVertIndices0.x,clothId1,primitiveIndex) &&
            maskVT(keys,numKeys,clothId0,t0_triVertIndices0.y,clothId1,primitiveIndex) &&
            maskVT(keys,numKeys,clothId0,t0_triVertIndices0.z,clothId1,primitiveIndex)))''')
    key = 'traverser.setEdge0('
    if text.count(key) != 2:
        raise ValueError('Expected self and inter-cloth edge dispatches')
    return text.replace(key, 'traverser.keys=clothClothPairs; traverser.numKeys=numClothClothPairs;\n        ' + key)


def reset_history(folder, unit):
    src = Path(unit['file'])
    key = 'mNbClothClothVertTriFilters = clothVertTriFilterIds.size();'
    # The test has one or two actors, with no sleeping or removed surfaces.
    reset = """
        for(PxU32 k=0;k<nbTotalFEMCloths;++k)
        {
            PxgFEMClothBuffer* buffer=mFEMClothDataBuffer[k];
            if(!buffer) continue;
            auto& prev=buffer->prevPositionInContactOffset;
            mCudaContext->memsetD32Async(prev.getDevicePtr(),0,prev.getSize()/sizeof(PxU32),bpStream);
        }
"""
    local = folder / src.name
    local.write_text(once(src.read_text(encoding='utf8'), key, key + reset), encoding='utf8')
    obj = folder / (src.name + '.obj')
    args = split(unit['command'])
    args = args[:next(i for i, arg in enumerate(args) if arg.startswith('/Fo'))]
    args += ['/I' + str(src.parent), '/c', '/Fo' + str(obj), str(local)]
    subprocess.run(args, cwd=folder, check=True)
    return obj


def prepare(build, out, arch, all_modes):
    commands = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))

    def unit(name):
        entry, = (u for u in commands if Path(u['file']).name == name)
        return entry

    cache = (build / 'CMakeCache.txt').read_text(encoding='utf8').splitlines()
    sdk, = (Path(s.split('=', 1)[1]) for s in cache if s.startswith('PHYSX_ROOT_DIR:'))
    dll, = build.glob('lib/bin/*/release/PhysX_64.dll')
    lookup = out/'lookup'
    lookup.mkdir()
    for name, _, _, _ in CASES.values():
        src = HERE / f'Surface{name}Reference.cpp'
        if not all_modes:
            # Keep run() and the exact simulation unchanged, restricting only the outer loop.
            text = src.read_text(encoding='utf8')
            i = text.index('for(PxU32 i=0;ok && i<', text.index('int main('))
            j = text.index('ok=run(', i)
            modes = ','.join(map(str, SAMPLE))
            src = lookup/src.name
            src.write_text(text[:i] + 'const PxU32 modes[]={' + modes + '}; for(PxU32 i:modes) if(ok) '
                           + text[j:], encoding='utf8')
        args = ['cl', '/nologo', '/EHsc', '/MD', '/O2', '/std:c++17', '/W4', '/WX', '/DNDEBUG',
                '/I' + str(sdk/'include'), '/I' + str(HERE), src, '/Fe' + name + '.exe', '/link',
                '/LIBPATH:' + str(dll.parent), 'PhysXCooking_64.lib', 'PhysX_64.lib',
                'PhysXFoundation_64.lib', 'PhysXCommon_64.lib', 'PhysXExtensions_static_64.lib']
        subprocess.run(args, cwd=lookup, check=True)
    for lib in dll.parent.glob('PhysX*_64.dll'):
        shutil.copy2(lib, lookup)
    entry = unit('femClothClothMidPhase.cu')
    src = Path(entry['file'])
    obj = lookup/(src.name + '.obj')
    compile_gpu_probe(lookup, entry, apply_filter(src.read_text(encoding='utf8')), arch, obj)
    link_gpu_probes(build, lookup, {obj.name: obj})
    refresh = out/'refresh'
    refresh.mkdir()
    for path in [*lookup.glob('PhysX*_64.dll'), *lookup.glob('*.exe')]:
        shutil.copy2(path, refresh)
    host = reset_history(refresh, unit('PxgSimulationCore.cpp'))
    link_gpu_probes(build, refresh, {obj.name: obj, host.name: host})


def read(path, count):
    values = array('f', path.read_bytes())
    if len(values) != count or not all(map(math.isfinite, values)):
        raise ValueError(f'Invalid capture {path}')
    return values


def compare(a, b, modes, width, suppress=False):
    expected = array('f')
    for i in modes:
        j = (i | 32) if suppress else i
        expected.extend(b[j*16*width:(j+1)*16*width])
    if len(expected) != len(a):
        raise ValueError('Reference length mismatch')
    d = [abs(x-y) for x, y in zip(a, expected)]
    return dict(count=len(d), over=sum(x>1.e-5 for x in d), peak=max(d),
                first=next(([modes[i//(width*16)], (i//width)%16, i%width]
                            for i, x in enumerate(d) if x), None),
                bitwise=a.tobytes()==expected.tobytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('cuda', type=Path)
    cli.add_argument('references', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--arch', type=int)
    cli.add_argument('--all', action='store_true', help='all 128 maskduo and 64 maskself modes')
    args = cli.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prepare(args.cuda.resolve(strict=True), out, args.arch, args.all)
    report = {}
    for case, (name, selector, count, width) in CASES.items():
        modes = list(range(count)) if args.all else SAMPLE
        names = [case] + (['pair-near'] if case=='maskduo' else ['maskcontrol', 'maskreset'])
        refs = {n: read(args.references/f'surface-{n}-v1.ref', count*16*width) for n in names}
        for variant in ['lookup', 'refresh']:
            folder = out/variant
            path = folder/(case+'.bin')
            with path.with_suffix('.log').open('xb') as log:
                subprocess.run([folder/(name+'.exe'), path, selector], cwd=folder,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            data = read(path, len(modes)*16*width)
            key = case+'-'+variant
            report[key] = {'modes': modes, 'comparisons': {}}
            for n, values in refs.items():
                row = compare(data, values, modes, width, n=='pair-near')
                report[key]['comparisons'][n] = row
                print(key, n, row, flush=True)
    (out/'measurements.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
