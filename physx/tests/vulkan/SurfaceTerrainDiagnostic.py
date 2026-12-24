# SPDX-License-Identifier: Apache-2.0
"""Independent cloth terrain controls, always separate from the stock CUDA captures.

Use an MSVC developer shell, the original Release Ninja GPU build, a stock
SurfacePinReference executable and a fresh output directory for each run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes, split


CASES = dict(enumerate(('ground', 'tiles', 'tilesnet', 'height', 'heightnet',
                       'masktiles', 'maskheight', 'masktilesnet', 'maskheightnet'), 31))
CASES[48] = 'groundmirror'


def adjust_contacts(text, options):
    if options.vertex:
        key = 'computeBarycentric(a1, b1, c1, deepestPoint, contact.barycentric);'
        pos = text.index(key, text.index('bool staticTriangleVsClothCollision('))
        text = text[:pos] + """if(deepestPoint==a1) contact.barycentric=make_float4(1.f,0.f,0.f,0.f);
        else if(deepestPoint==b1) contact.barycentric=make_float4(0.f,1.f,0.f,0.f);
        else if(deepestPoint==c1) contact.barycentric=make_float4(0.f,0.f,1.f,0.f);
        else """ + text[pos:]
    if getattr(options, 'watch', False):
        key = 'contact.position = clothTransform.transform(deepestPoint);'
        pos = text.index(key, text.index('bool staticTriangleVsClothCollision('))
        text = text[:pos] + r'''
        const float4 ww=contact.barycentric;
        if((deepestPoint==a1 && cloth->mPosition_InvMass[clothVertInd.x].w==0.f && (ww.y!=0.f || ww.z!=0.f))
         ||(deepestPoint==b1 && cloth->mPosition_InvMass[clothVertInd.y].w==0.f && (ww.x!=0.f || ww.z!=0.f))
         ||(deepestPoint==c1 && cloth->mPosition_InvMass[clothVertInd.z].w==0.f && (ww.x!=0.f || ww.y!=0.f)))
           printf("W %u %u %u x %.9g %.9g %.9g w %.9g %.9g %.9g sep %.9g\n",clothVertInd.x,clothVertInd.y,clothVertInd.z,deepestPoint.x,deepestPoint.y,deepestPoint.z,ww.x,ww.y,ww.z,sep);''' + '\n        ' + text[pos:]
    if options.reflection:
        # The mesh-space backface test already uses source winding. Restore
        # that orientation after a negative determinant transform.
        key = 'const uint4 triVertInd = trimeshVertIndices[meshTriangleIdx];'
        pos = text.index(key, text.index('void cloth_heightfieldContactGenLaunch('))
        text = text[:pos] + key[6:] + """
                if (trimeshScale.hasNegativeDeterminant())
                {
                    const PxU32 tmp = triVertInd.y;
                    triVertInd.y = triVertInd.z;
                    triVertInd.z = tmp;
                }""" + text[pos+len(key):]
    if options.filter:
        # Pass the same rigid/cloth filter table and apply the same three
        # vertex test as the adjacent triangle mesh narrow phase.
        start = text.index('void cloth_heightfieldContactGenLaunch(')
        pos = text.index('PxU8* PX_RESTRICT stackPtr,', start)
        text = text[:pos] + """PxgRigidFilterPair* filterPairs,
    const PxU32 nbFilterPairs,
    """ + text[pos:]
        pos = text.index('hasContact = staticTriangleVsClothCollision(', pos)
        text = text[:pos] + """const PxNodeIndex rigid = shapeToRigidRemapTable[ref];
            const bool skip = find(filterPairs, nbFilterPairs, rigid.getInd(), PxEncodeClothIndex(clothId, clothVertInd.x)) &&
                              find(filterPairs, nbFilterPairs, rigid.getInd(), PxEncodeClothIndex(clothId, clothVertInd.y)) &&
                              find(filterPairs, nbFilterPairs, rigid.getInd(), PxEncodeClothIndex(clothId, clothVertInd.z));
            if (!skip) """ + text[pos:]
    return text


def compile_host(folder, unit, text, obj):
    start = text.index('CUfunction fcCollisionKernelFunction', text.rindex('PxgFEMContactWriter writer', 0,
                       text.index('PxgKernelIds::CLOTH_HF_CG')))
    text = text[:start] + """CUdeviceptr pairs = simulationCore->getRigidClothFilters();
            const PxU32 nbPairs = simulationCore->getNbRigidClothFilters();
            """ + text[start:]
    pos = text.index('PX_CUDA_KERNEL_PARAM(gpuIntermStack)', start)
    text = text[:pos] + """PX_CUDA_KERNEL_PARAM(pairs),
                PX_CUDA_KERNEL_PARAM(nbPairs),
                """ + text[pos:]
    source = Path(unit['file'])
    local = folder / source.name
    local.write_text(text, encoding='utf8')
    args = split(unit['command'])
    args = args[:next(i for i, arg in enumerate(args) if arg.startswith('/Fo'))]
    args += ['/I'+str(source.parent), '/c', '/Fo'+str(obj), str(local)]
    subprocess.run(args, cwd=folder, check=True)


def prepare(build, folder, options):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    names = []
    watch = getattr(options, 'watch', False)
    if watch:
        names.append('FEMClothExternalSolve.cu')
    if options.vertex or options.reflection or options.filter or watch:
        names.append('femClothPrimitives.cu')
    if options.height:
        names.append('femClothHFMidPhase.cu')
    if options.filter:
        names.append('PxgNarrowphaseCore.cpp')
    replacements = {}
    for name in names:
        unit, = (u for u in units if Path(u['file']).name == name)
        source = Path(unit['file'])
        text = source.read_text(encoding='utf8')
        obj = folder / (name + '.obj')
        if name == 'PxgNarrowphaseCore.cpp':
            compile_host(folder, unit, text, obj)
        else:
            if name == 'FEMClothExternalSolve.cu':
                header = source.parent / 'deformableUtils.cuh'
                helper = header.read_text(encoding='utf8')
                key = 'accumulatedDeltaLambdaN += deltaLambdaN;'
                if helper.count(key) != 1:
                    raise ValueError('Expected one update of the accumulated contact impulse')
                patched = helper.replace(key, key + r'''
        if(unitResponse>0.f && unitResponse<1.e-8f)
            printf("M %.9g %.9g %.9g inv %.9g %.9g %.9g unit %.9g CN %.9g dn %.9g\n",bc.x,bc.y,bc.z,deformableVertexInvMasses.x,deformableVertexInvMasses.y,deformableVertexInvMasses.z,unitResponse,CN,deltaLambdaN);''')
                (folder / header.name).write_text(patched, encoding='utf8')
            elif name == 'femClothHFMidPhase.cu':
                header = source.parent / 'heightfieldUtil.cuh'
                patched, n = re.subn(r'const PxU32 (miny|maxy)\b', r'const PxReal \1', header.read_text(encoding='utf8'))
                if n != 4:
                    raise ValueError('Expected two height bounds in each of the count and write passes')
                (folder / header.name).write_text(patched, encoding='utf8')
            else:
                text = adjust_contacts(text, options)
            compile_gpu_probe(folder, unit, text, options.arch, obj)
        replacements[obj.name] = obj
    link_gpu_probes(build, folder, replacements)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('case', choices=CASES.values(), nargs='+')
    parser.add_argument('--arch', type=int)
    parser.add_argument('--vertex', action='store_true', help='Use exact coordinates for witnesses equal to a cloth vertex')
    parser.add_argument('--reflection', action='store_true', help='Correct winding after mesh reflection')
    parser.add_argument('--height', action='store_true', help='Keep floating-point field bounds')
    parser.add_argument('--filter', action='store_true', help='Apply rigid element filters to field contacts')
    parser.add_argument('--watch', action='store_true', help='Report frozen vertex weight errors and small positive effective inverse masses')
    parser.add_argument('--mode', type=int, help='Use a single 0..127 mode with a rebuilt SurfacePinReference executable')
    args = parser.parse_args()
    if args.mode is not None and not 0 <= args.mode < 128:
        parser.error('expected mode in 0..127')
    if args.watch and args.mode is None:
        parser.error('select one mode for the diagnostic printout')
    if not any((args.vertex, args.height, args.reflection, args.filter, args.watch)):
        parser.error('select at least one control')
    if len(set(args.case)) != len(args.case):
        parser.error('duplicate case')
    folder = args.output.resolve()
    exe = args.reference.resolve(strict=True)
    folder.mkdir(parents=True, exist_ok=False)
    prepare(args.build.resolve(strict=True), folder, args)
    for name in (exe.name, 'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(exe.parent / name, folder)
    manifest = dict(vertex=args.vertex, reflection=args.reflection, height=args.height, filter=args.filter, arch=args.arch, sha256={})
    if args.watch or args.mode is not None:
        manifest.update(watch=args.watch, mode=args.mode)
    for name in args.case:
        kind = next(key for key, value in CASES.items() if value == name)
        suffix = '' if args.mode is None else f'-mode{args.mode}'
        trace = folder / f'control-{name}{suffix}-v1.ref'
        cmd = [folder / exe.name, trace, str(kind)]
        if args.mode is not None:
            cmd.append(str(args.mode))
        if args.watch:
            with trace.with_suffix('.log').open('wb') as log:
                subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            subprocess.run(cmd, cwd=folder, check=True)
        width = 308 if 'net' in name else 44
        if trace.stat().st_size != (128 if args.mode is None else 1)*16*width*4:
            raise ValueError(f'Wrong control trace size {trace}')
        digest = hashlib.sha256(trace.read_bytes()).hexdigest()
        print(trace.name, digest, flush=True)
        manifest['sha256'][trace.name] = digest
        (folder / 'diagnostic.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
