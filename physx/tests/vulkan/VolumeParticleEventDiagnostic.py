# SPDX-License-Identifier: Apache-2.0
"""Reproduce the PGS volume/particle stream dependency. See VolumeParticleEventDiagnostic.md."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
from ParticleLinkDiagnostic import split


def build_probe(build, folder):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'PxgSoftBodyCore.cpp')
    source = Path(unit['file']).read_text(encoding='utf8')
    boundary = 'solveSPContactsOutputSoftBodyDelta(dt, biasCoefficient/dt);'
    event = 'mCudaContext->streamWaitEvent(mStream, mSolveSoftBodyParticleEvent);'
    wait = 'synchronizeStreams(mCudaContext, mStream, particleStream);'
    if source.count(boundary) != 1 or wait not in source[:source.index(boundary)]:
        raise RuntimeError('Unrecognized CUDA solver')
    i = source.index(event, source.index(boundary)) + len(event)
    if source[i:].lstrip().startswith(wait):
        raise RuntimeError('PGS already has the reverse wait')
    # Mirror the TGS dependency. Leave the stock file and object untouched.
    local = folder / 'PxgSoftBodyCore.cpp'
    local.write_text(source[:i] + '\n\t\t\t\t' + wait + source[i:], encoding='utf8')
    args = [x for x in split(unit['command']) if not x.startswith(('/Fo', '/Fd'))]
    args = args[:args.index('-c')] + ['/Foprobe.obj', '/Fdprobe.pdb',
                                    '/I' + str(Path(unit['file']).parent), '-c', local]
    subprocess.run(args, cwd=folder, check=True)
    graph = (build / 'build.ninja').read_text(encoding='utf8')
    marker = ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release '
    block, = (s for s in graph.split('\n\n') if marker in s)
    inputs = block.split(marker, 1)[1].splitlines()[0].split(' |')[0].split()
    old, = (s for s in inputs if Path(s).name == 'PxgSoftBodyCore.cpp.obj')
    objects = [folder / 'probe.obj' if s == old else build / s for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise RuntimeError('Incomplete CUDA build')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = folder / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(folder / 'PhysXGpu.dll'), '/implib:' + str(folder / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def compare(a, b):
    differences = [abs(x-y) for x, y in zip(a, b)]
    return dict(peak=max(differences), outliers=sum(d > 1.e-6 for d in differences))


def run(exe, path, log, blocking=False):
    env = os.environ.copy()
    env.pop('CUDA_LAUNCH_BLOCKING', None)
    if blocking:
        env['CUDA_LAUNCH_BLOCKING'] = '1'
    with log.open('xb') as f:
        return subprocess.run([exe, path], cwd=exe.parent, env=env, stdout=f,
                              stderr=subprocess.STDOUT).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'cuda', 'vulkan', 'output'):
        parser.add_argument(name, type=lambda x: Path(x).resolve())
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument('--volume-only', action='store_true')
    fixture.add_argument('--multi-tet', action='store_true')
    fixture.add_argument('--ring', action='store_true')
    parser.add_argument('--runs', type=int, default=2)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error('At least two runs required')
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    probe = out / 'probe'
    probe.mkdir()
    build_probe(args.build, probe)
    for name in (args.cuda.name, 'PhysX_64.dll', 'PhysXCommon_64.dll',
                 'PhysXCooking_64.dll', 'PhysXFoundation_64.dll'):
        shutil.copy2(args.cuda.parent / name, probe)
    samples = 33280
    if args.volume_only:
        samples = 15360
    elif args.multi_tet:
        samples = 43008
    elif args.ring:
        samples = 57344
    traces, results = {}, {}
    failed = False
    for label, exe in [('stock', args.cuda), ('blocking', args.cuda), ('one-wait', probe / args.cuda.name)]:
        for i in range(1, args.runs+1):
            key = f'{label}-{i}'
            ref = out / (key + '.ref')
            if run(exe, ref, out / (key + '.log'), label == 'blocking') != 0:
                raise RuntimeError(f'Cannot capture {key}')
            data = ref.read_bytes()
            values = struct.unpack(f'<{samples}f', data)
            if not all(map(math.isfinite, values)):
                raise ValueError(f'Non-finite values in {key}')
            traces[key] = values
            log = out / (key + '-vulkan.log')
            code = run(args.vulkan, ref, log)
            result = results[key] = dict(sha256=hashlib.sha256(data).hexdigest(),
                                         vulkan_exit=code, log=log.name)
            if not (args.volume_only or args.multi_tet or args.ring):
                # Mode 2, frame 0. Gravity has no z component. Unit mass
                # vertices and particles, root mass 2 and child mass 1.
                v = values[3840:3960]
                result['z_momentum'] = sum(v[18:32:4]) + 2*v[82] + v[98] + v[114] + v[118]
            print(key, result, flush=True)
            failed |= code != 0
    comparisons = {a + ' vs ' + b: compare(traces[a], traces[b])
                   for a, b in itertools.combinations(traces, 2)}
    (out / 'summary.json').write_text(json.dumps(dict(traces=results, comparisons=comparisons),
                                                indent=2) + '\n', encoding='utf8')
    # A diagnostic match never suppresses an official mismatch.
    return 2 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
