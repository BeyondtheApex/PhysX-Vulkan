# SPDX-License-Identifier: Apache-2.0
"""Run isolated cloth/SDF or convex cap controls. The resulting traces are not stock CUDA.

Use a Release Ninja reference build, its SurfacePinReference executable,
and a new output directory. Leave the official sources and binaries intact.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


def split(command):
    count = ctypes.c_int()
    parse = ctypes.windll.shell32.CommandLineToArgvW
    parse.restype = ctypes.POINTER(ctypes.c_wchar_p)
    vec = parse(command, ctypes.byref(count))
    try:
        return vec[:count.value]
    finally:
        ctypes.windll.kernel32.LocalFree(vec)


def prepare(build, folder, vertex, normal, reflection, arch, cap=False):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'femClothPrimitives.cu')
    source = Path(unit['file'])
    text = source.read_text(encoding='utf8')
    if cap:
        # When lane 31 survives reduction the ballot is a negative signed int.
        # The indexer already reserved the output rows. The original positive
        # check then skips writes for every lane, leaving those rows stale.
        begin = text.index('static __device__ void convexTriangleContactGen(')
        end = text.index('void clothConvexCollision(', begin)
        key = 'if (mask > 0 && indexer.hasContact())'
        pos = text.index(key, begin, end)
        text = text[:pos] + key.replace('> 0', '!= 0') + text[pos+len(key):]
    kernel = text.index('void cloth_sdfMeshContactGenLaunch(')
    if vertex:
        key = 'computeBarycentric(v0, v1, v2, pos, tBarycentric);'
        offset = text.index(key, kernel)
        text = text[:offset] + """if(pos==v0) tBarycentric=make_float4(1.f,0.f,0.f,0.f);
                else if(pos==v1) tBarycentric=make_float4(0.f,1.f,0.f,0.f);
                else if(pos==v2) tBarycentric=make_float4(0.f,0.f,1.f,0.f);
                else """ + text[offset:]
    if reflection:
        # Distances and radii scale with a singular value, not the signed
        # scale. Keep signed coordinates and the inverse-transpose normal.
        key = 'PxMin(trimeshShape->scale.scale.x, PxMin(trimeshShape->scale.scale.y, trimeshShape->scale.scale.z))'
        offset = text.index(key, kernel)
        text = text[:offset] + 'trimeshShape->scale.scale.abs().minElement()' + text[offset+len(key):]
        header = source.parent / 'sdfCollision.cuh'
        helper = header.read_text(encoding='utf8')
        key = 'boundingSphereRadius /= PxMin(scale1.scale.x, PxMin(scale1.scale.y, scale1.scale.z));'
        offset = helper.index(key, helper.index('findInterestingTrianglesA('))
        helper = helper[:offset] + 'boundingSphereRadius /= scale1.scale.abs().minElement();' + helper[offset+len(key):]
        (folder / header.name).write_text(helper, encoding='utf8')
    if normal:
        # Only substitute at zero distance inside the support. Do not change
        # the search seed, iteration count, barycentric projection or culling.
        key = 'sep = doTriangleSDFCollision(sdfTexture, v0, v1, v2, pos, dir, cullScale);'
        offset = text.index(key, kernel) + len(key)
        text = text[:offset] + """
                if(sep==0.f && pos==pos.maximum(sdfTexture.sdfBoxLower).minimum(sdfTexture.sdfBoxHigher))
                    dir=PxVolumeGrad(sdfTexture, pos).getNormalized();
                """ + text[offset:]
    build_gpu_probe(build, folder, unit, text, arch)


def build_gpu_probe(build, folder, unit, text, arch):
    source = Path(unit['file'])
    obj = folder / 'probe.obj'
    compile_gpu_probe(folder, unit, text, arch, obj)
    link_gpu_probe(build, folder, source, obj)


def compile_gpu_probe(folder, unit, text, arch, obj):
    source = Path(unit['file'])
    local = folder / source.name
    local.write_text(text, encoding='utf8')
    args = split(unit['command'])
    args = args[:args.index('-x')]
    if arch:
        args = [s for s in args if not s.startswith('--generate-code=')]
        args.append(f'--generate-code=arch=compute_{arch},code=[compute_{arch},sm_{arch}]')
    args.extend(['-I'+str(source.parent), '-x', 'cu', '-c', str(local), '-o', str(obj)])
    subprocess.run(args, cwd=folder, check=True)


def link_gpu_probe(build, folder, source, obj):
    link_gpu_probes(build, folder, {source.name + '.obj': obj})


def link_gpu_probes(build, folder, replacements):
    graph = (build / 'build.ninja').read_text(encoding='utf8')
    target = ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release '
    block, = (s for s in graph.split('\n\n') if target in s)
    inputs = block.split(target, 1)[1].splitlines()[0].split(' |')[0].split()
    for name in replacements:
        if sum(Path(s).name == name for s in inputs) != 1:
            raise ValueError(f'Expected one input for {name}')
    objects = [replacements.get(Path(s).name, build / s) for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise ValueError('GPU build inputs unavailable')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = folder / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(folder / 'PhysXGpu.dll'), '/implib:' + str(folder / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arch', type=int)
    parser.add_argument('--vertex', action='store_true')
    parser.add_argument('--normal', action='store_true')
    parser.add_argument('--reflection', action='store_true')
    parser.add_argument('--face-only', action='store_true', help='Use the separate Cartesian face probe as reference')
    parser.add_argument('--cap', action='store_true', help='Test the signed ballot guard on the 32-sided convex cap')
    args = parser.parse_args()
    if args.cap and (args.vertex or args.normal or args.reflection or args.face_only):
        parser.error('--cap uses SurfacePinReference and cannot be combined with SDF controls')
    if not (args.cap or args.vertex or args.normal or args.reflection):
        parser.error('select at least one diagnostic option')
    folder = args.output.resolve()
    exe = args.reference.resolve(strict=True)
    folder.mkdir(parents=True, exist_ok=False)
    prepare(args.build.resolve(strict=True), folder, args.vertex, args.normal, args.reflection, args.arch, args.cap)
    for name in (exe.name, 'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(exe.parent / name, folder)
    manifest = {'vertex': args.vertex, 'normal': args.normal, 'reflection': args.reflection, 'arch': args.arch, 'sha256': {}}
    if args.face_only:
        log = folder / 'output.log'
        with log.open('wb') as out:
            result = subprocess.run([folder / exe.name], cwd=folder, stdout=out, stderr=subprocess.STDOUT)
        manifest['sha256'][log.name] = hashlib.sha256(log.read_bytes()).hexdigest()
        (folder / 'diagnostic.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
        raise SystemExit(result.returncode)
    if args.cap:
        manifest['cap'] = True
        cases = [(24, 'cap')]
    else:
        cases = enumerate(('fieldsurface','fieldnet','maskfieldsurface','maskfieldnet'), 42)
    for i, name in cases:
        trace = folder / f'control-{name}-v1.ref'
        subprocess.run([folder / exe.name, trace, str(i)], cwd=folder, check=True)
        count = 308 if 'net' in name else 44
        if trace.stat().st_size != 128*16*count*4:
            raise ValueError(f'Wrong control trace size {trace}')
        digest = hashlib.sha256(trace.read_bytes()).hexdigest()
        print(trace.name, digest, flush=True)
        manifest['sha256'][trace.name] = digest
    (folder / 'diagnostic.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
