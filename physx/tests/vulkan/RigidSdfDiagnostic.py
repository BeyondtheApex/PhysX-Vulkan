# SPDX-License-Identifier: Apache-2.0
"""Build a private CUDA midphase module for the SDF reflection and zero-normal controls."""
import argparse
import json
from pathlib import Path
import shutil
from SurfaceSdfDiagnostic import build_gpu_probe


def prepare(build, folder, reflection, normal, arch):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'convexMeshMidphase.cu')
    source = Path(unit['file'])
    text = source.read_text(encoding='utf8')
    header = source.parent / 'sdfCollision.cuh'
    helper = header.read_text(encoding='utf8')
    if reflection:
        # Keep all signed transforms. Only scalar culling tolerances and radii
        # use the minimum singular value, which cannot be negative.
        for shape in ('shape1', 'shape0'):
            scale = shape + '.scale.scale'
            key = f'cullScale /= PxMin({scale}.x, PxMin({scale}.y, {scale}.z));'
            if text.count(key) != 1:
                raise RuntimeError('Unexpected culling code')
            text = text.replace(key, f'cullScale /= {scale}.abs().minElement();')
        key = 'boundingSphereRadius /= PxMin(scale1.scale.x, PxMin(scale1.scale.y, scale1.scale.z));'
        pos = helper.index(key, helper.index('findInterestingTrianglesA('))
        helper = helper[:pos] + 'boundingSphereRadius /= scale1.scale.abs().minElement();' + helper[pos+len(key):]
    if normal:
        # In the field support, take the limiting normalized direction at
        # exactly zero distance. Leave every nonzero sample unchanged.
        key = 'dir = (sdfGradient.getNormalized() * PxAbs(dist) + diff).getNormalized();'
        pos = helper.index(key, helper.index('PxReal PxSdfSampleWithGrad(')) + len(key)
        helper = helper[:pos] + """
        if(dist == 0.f && diff.isZero())
            dir = sdfGradient.getNormalized();
""" + helper[pos:]
    (folder / header.name).write_text(helper, encoding='utf8')
    build_gpu_probe(build, folder, unit, text, arch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arch', type=int)
    parser.add_argument('--reflection', action='store_true')
    parser.add_argument('--normal', action='store_true')
    args = parser.parse_args()
    if not (args.normal or args.reflection):
        parser.error('select a diagnostic option')
    build = args.build.resolve(strict=True)
    executable = args.reference.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    prepare(build, output, args.reflection, args.normal, args.arch)
    for name in ('PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(executable.parent / name, output)
    shutil.copy2(executable, output)


if __name__ == '__main__':
    main()
