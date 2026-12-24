# SPDX-License-Identifier: Apache-2.0
"""Isolated CUDA cloth/volume diagnostic. See MixedFEM.zh-CN.md."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
from SurfaceLinkBoundsDiagnostic import prepare as prepare_bounds, split


def compile_remap(build, folder):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'softbodyPrimitives.cu')
    source = Path(unit['file']).read_text(encoding='utf8')
    old = 'make_float4(0.f, 0.f, 0.f, 1.f), tBarycentric, pairInd0, pairInd1);'
    new = ('make_float4(0.f, 0.f, 0.f, 1.f), '
           'make_float4(contact.x, contact.y, contact.z, 0.f), pairInd0, pairInd1);')
    if source.count(old) != 1 or source.index(old) < source.index('void sbClothVertCollision('):
        raise RuntimeError('Unrecognized CUDA contact writer')
    local = folder / 'softbodyPrimitives.cu'
    local.write_text(source.replace(old, new), encoding='utf8')
    args = split(unit['command'])
    args = args[:args.index('-c')] + ['-c', local, '-o', 'point.obj', '-Xcompiler=-Fdpoint.pdb,-FS']
    subprocess.run(args, cwd=folder, check=True)


def link_probe(build, folder, bounds, remap, both):
    # Keep the exact object list of the independent first-refit probe.
    lines = (bounds / 'objects.rsp').read_text(encoding='mbcs').splitlines()
    i, = (i for i, item in enumerate(lines) if item.endswith('softbodyPrimitives.cu.obj"'))
    lines[i] = f'"{remap / "point.obj"}"'
    if not both:
        # Restore the stock cloth object for the remap-only control.
        graph = (build / 'build.ninja').read_text(encoding='utf8')
        marker = ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release '
        block, = (s for s in graph.split('\n\n') if marker in s)
        objects = block.split(marker, 1)[1].splitlines()[0].split(' |')[0].split()
        original, = (s for s in objects if Path(s).name == 'PxgFEMClothCore.cpp.obj')
        lines[lines.index(f'"{bounds / "probe.obj"}"')] = f'"{original}"'
    listing = folder / 'diagnostic.rsp'
    listing.write_text('\n'.join(lines) + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(folder / 'PhysXGpu.dll'), '/implib:' + str(folder / 'diagnostic.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def capture(build, client, folder, label, count):
    for name in ('PhysX_64.dll', 'PhysXFoundation_64.dll', 'PhysXCommon_64.dll', 'PhysXCooking_64.dll'):
        path = client.parent / name
        if not path.is_file():
            path, = (build / 'lib/bin').glob('*/release/' + name)
        shutil.copy2(path, folder)
    exe = folder / (label + '.exe')
    shutil.copy2(client, exe)
    ref = folder / (label + '.ref')
    with (folder / (label + '.log')).open('xb') as log:
        subprocess.run([exe, ref], cwd=folder, check=True, stdout=log, stderr=subprocess.STDOUT)
    data = ref.read_bytes()
    if len(data) != count * 4:
        raise RuntimeError(f'Incorrect client or incomplete trace: {ref}')
    print(ref, count, hashlib.sha256(data).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('contacts', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--callbacks', type=Path)
    parser.add_argument('--filters', type=Path)
    options = parser.parse_args()
    build = options.build.resolve(strict=True)
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bounds, remap, both = (out / s for s in ('bounds', 'remap', 'both'))
    for folder in (bounds, remap, both):
        folder.mkdir()
    prepare_bounds(build, bounds)
    compile_remap(build, remap)
    for folder in (remap, both):
        link_probe(build, folder, bounds, remap, folder == both)
        capture(build, options.contacts.resolve(strict=True), folder, 'contacts', 25984)
    if options.callbacks:
        capture(build, options.callbacks.resolve(strict=True), remap, 'callbacks', 6880)
    if options.filters:
        capture(build, options.filters.resolve(strict=True), remap, 'filters', 37120)


if __name__ == '__main__':
    main()
