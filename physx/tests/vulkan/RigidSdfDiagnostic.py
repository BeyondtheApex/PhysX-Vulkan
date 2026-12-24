# SPDX-License-Identifier: Apache-2.0
"""Build a private CUDA midphase module for the SDF reflection and zero-normal controls."""
import argparse
import json
from pathlib import Path
import shutil
from SurfaceSdfDiagnostic import build_gpu_probe


def prepare(build, folder, reflection, normal, arch, consume_seed=False, trace_zero=False):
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
    if consume_seed:
        # Keep the original normals. Consume the winning candidate once,
        # even when dot(normal, normal) fails the loose threshold.
        key = 'accept2 = proj > PATCH_ACCEPTANCE_EPS2;'
        pos = text.index(key, text.index('bool myNormal = false;'))
        text = text[:pos] + key[:-1] + ' || myNormal;' + text[pos+len(key):]
    if trace_zero:
        # Observe the original direction for samples exactly on the isosurface.
        key = 'dir = (sdfGradient.getNormalized() * PxAbs(dist) + diff).getNormalized();'
        pos = helper.index(key, helper.index('PxReal PxSdfSampleWithGrad(')) + len(key)
        helper = helper[:pos] + r"""
        if(dist == 0.f && diff.isZero())
            printf("isozero point=%g,%g,%g grad=%g,%g,%g grad2=%g dir2=%g thread=%u\n",
                localPos.x,localPos.y,localPos.z,sdfGradient.x,sdfGradient.y,sdfGradient.z,
                sdfGradient.magnitudeSquared(),dir.magnitudeSquared(),threadIdx.x);
""" + helper[pos:]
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
    parser.add_argument('--consume-seed', action='store_true')
    parser.add_argument('--trace-zero', action='store_true')
    args = parser.parse_args()
    if args.trace_zero and args.normal:
        parser.error('use --trace-zero and --normal in separate runs')
    if not (args.normal or args.reflection or args.consume_seed or args.trace_zero):
        parser.error('select a diagnostic option')
    build = args.build.resolve(strict=True)
    executable = args.reference.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    prepare(build, output, args.reflection, args.normal, args.arch, args.consume_seed, args.trace_zero)
    for name in ('PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(executable.parent / name, output)
    shutil.copy2(executable, output)


if __name__ == '__main__':
    main()
