# SPDX-License-Identifier: Apache-2.0
"""Build a private PhysXGpu.dll with an isolated threshold or standalone SAP control.

Use an existing Release Ninja CUDA build, a CUDA broadphase client, and a fresh
output folder. Run the copied client in that directory with separate trace names.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe, link_gpu_probe, split


def enable_purge(build, folder, unit):
    # Standalone fetch omits the two purge calls made by PxgAABBManager.
    source = Path(unit['file'])
    text = source.read_text(encoding='utf8')
    start = text.index('void PxgCudaBroadPhaseSap::fetchBroadPhaseResults()')
    for kind in ('Found', 'Lost'):
        pos = text.index(f'//purgeDuplicate{kind}Pairs();', start)
        text = text[:pos] + text[pos+2:]
    local = folder / source.name
    local.write_text(text, encoding='utf8')
    args = split(unit['command'])
    obj = folder / 'probe.obj'
    args = args[:next(i for i, arg in enumerate(args) if arg.startswith('/Fo'))]
    args.extend(['/I' + str(source.parent), '/c', '/Fo' + str(obj), str(local)])
    subprocess.run(args, cwd=folder, check=True)
    link_gpu_probe(build, folder, source, obj)


def threshold(build, folder, unit, scan, merge, arch):
    text = Path(unit['file']).read_text(encoding='utf8')
    if scan:
        # The upper-bound search returns the last element for a node pair.
        # A different shape interaction with the same node pair may be at 0.
        key = 'else if (pos > 1)'
        pos = text.index(key, text.index('void setThresholdElementsMask('))
        text = text[:pos] + 'else if (pos > 0)' + text[pos+len(key):]
    if merge:
        # Preserve the aggregate impulse computed from every patch. Emit one
        # exceeded-threshold record per distinct shape interaction in the run.
        key = 'isExceededForce = accumulatedForce > (element.threshold * dt);'
        pos = text.index(key, text.index('void computeExceededForceThresholdElementIndice(')) + len(key)
        text = text[:pos] + """
            for(PxU32 j=workIndex; isExceededForce && j!=0; --j)
            {
                const Dy::ThresholdStreamElement& prior = gThresholdStream[j-1];
                if(!(prior == element))
                    break;
                if(prior.shapeInteraction == element.shapeInteraction)
                    isExceededForce = false;
            }
""" + text[pos:]
    build_gpu_probe(build, folder, unit, text, arch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--purge', action='store_true')
    parser.add_argument('--scan', action='store_true')
    parser.add_argument('--merge', action='store_true')
    parser.add_argument('--arch', type=int)
    args = parser.parse_args()
    if args.purge == (args.scan or args.merge):
        parser.error('select --purge alone or one or both of --scan and --merge')
    build = args.build.resolve(strict=True)
    executable = args.reference.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True)
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    name = 'PxgCudaBroadPhaseSap.cpp' if args.purge else 'accumulateThresholdStream.cu'
    unit, = (u for u in units if Path(u['file']).name == name)
    if args.purge:
        enable_purge(build, output, unit)
    else:
        threshold(build, output, unit, args.scan, args.merge, args.arch)
    for name in ('PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(executable.parent / name, output)
    shutil.copy2(executable, output)


if __name__ == '__main__':
    main()
