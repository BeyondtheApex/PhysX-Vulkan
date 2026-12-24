# SPDX-License-Identifier: Apache-2.0
"""Compare stock and corrected CUDA child-array indexing without changing the reference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

sys.dont_write_bytecode = True
from ParticleLinkDiagnostic import split


def build_probe(build, folder):
    unit_name = 'articulationDirectGpuApi.cu'
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == unit_name)
    source = Path(unit['file']).read_text(encoding='utf8')
    for family, children in [('Spatial', 'Attachments'), ('Fixed', 'Joints')]:
        stride = 'maxTendon' + children
        old = f'&data[groupIndex * max{family}Tendons * {stride}]'
        if source.count(old) != 2:
            raise ValueError(f'Unexpected {family} API source')
        # Application blocks are indexed by request, tendon, child.
        # Only this middle index is missing from the stock getter and setter.
        source = source.replace(old, old[:-1] + f' + tendonIndex * {stride}]')
    local = folder / unit_name
    local.write_text(source, encoding='utf8')
    args = split(unit['command'])
    args = args[:args.index('-c')] + ['-c', local, '-o', 'probe.obj', '-Xcompiler=-Fdprobe.pdb,-FS']
    subprocess.run(args, cwd=folder, check=True)

    graph = (build / 'build.ninja').read_text(encoding='utf8')
    marker = ': CXX_SHARED_LIBRARY_LINKER__PhysXGpu_release '
    block, = (s for s in graph.split('\n\n') if marker in s)
    inputs = block.split(marker, 1)[1].splitlines()[0].split(' |')[0].split()
    old, = (s for s in inputs if Path(s).name == unit_name + '.obj')
    objects = [folder / 'probe.obj' if s == old else build / s for s in inputs]
    if any(not p.is_file() or p.suffix not in ('.obj', '.res') for p in objects):
        raise RuntimeError('Incomplete CUDA build')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', block).group(1)
    listing = folder / 'objects.rsp'
    listing.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/dll', '/incremental:no', '/delayload:nvcuda.dll',
                    '/out:' + str(folder / 'PhysXGpu.dll'), '/implib:' + str(folder / 'probe.lib'),
                    '@' + str(listing)], cwd=build, check=True)


def physics(data):
    if len(data) != 20 * 4 * 16:
        raise ValueError('Incomplete trace')
    residuals = dict(acceleration=0, pgs_position=0, fixed_moment=0)
    for mode in range(20):
        old_q, old_v = 0., 0.
        for q, v, a, load in struct.iter_unpack('<4f', data[64*mode:64*(mode+1)]):
            if not all(map(math.isfinite, (q, v, a, load))):
                raise ValueError('Non-finite motion')
            residuals['acceleration'] = max(residuals['acceleration'], abs(a - (v-old_v)*64))
            if not mode & 1:
                residuals['pgs_position'] = max(residuals['pgs_position'], abs(q - old_q - v/64))
            if not mode & 2:
                residuals['fixed_moment'] = max(residuals['fixed_moment'], abs(load - 4*a))
            old_q, old_v = q, v
    if max(residuals.values()) > 1.e-6:
        raise ValueError(f'Equation check failed: {residuals}')
    return residuals


def run(exe, path, log):
    with log.open('xb') as out:
        return subprocess.run([exe, path], cwd=exe.parent, stdout=out, stderr=subprocess.STDOUT).returncode


def main():
    ap = argparse.ArgumentParser()
    for name in ('build', 'cuda', 'vulkan', 'output'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--runs', type=int, default=3)
    args = ap.parse_args()
    if args.runs < 1:
        raise ValueError('At least one repeat required')
    build, cuda, vulkan = (p.resolve(strict=True) for p in (args.build, args.cuda, args.vulkan))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    probe = out / 'probe'
    probe.mkdir()
    build_probe(build, probe)
    for name in (cuda.name, 'PhysX_64.dll', 'PhysXCommon_64.dll',
                 'PhysXCooking_64.dll', 'PhysXFoundation_64.dll'):
        shutil.copy2(cuda.parent / name, probe)
    results = {}
    first = {}
    for label, exe in [('stock', cuda), ('indexed', probe / cuda.name)]:
        for number in range(1, args.runs+1):
            key = f'{label}-{number}'
            ref = out / (key + '.ref')
            if run(exe, ref, out / (key + '.log')):
                raise RuntimeError(f'CUDA run failed: {key}')
            data = ref.read_bytes()
            checks = physics(data)
            if data != first.setdefault(label, data):
                raise RuntimeError(f'Non-repeatable capture: {key}')
            chunks = [data[k:k+64] for k in range(0, len(data), 64)]
            # The stock setter aliases children of each pair. The isolated
            # variant should leave motion unchanged for all identity writes.
            expected = chunks[16:20] if label == 'stock' else chunks[:4]
            if chunks[8:12] != expected or chunks[12:16] != chunks[4:8]:
                raise ValueError(f'Control mismatch: {key}')
            if any(chunks[i] == chunks[i+16] for i in range(4)):
                raise ValueError('Distinct coefficients did not change motion')
            log = out / (key + '-vulkan.log')
            code = run(vulkan, ref, log)
            summary = re.search(r'Tendon motion full: 320 components, (\d+) outliers, peak ([0-9eE+.-]+), (\d+) bit differences',
                                log.read_text(errors='replace'))
            if not summary or code not in (0, 2):
                raise RuntimeError(f'Vulkan run failed: {key}')
            result = results[key] = dict(sha256=hashlib.sha256(data).hexdigest(), residuals=checks,
                                         vulkan_exit=code, outliers=int(summary[1]), peak=float(summary[2]),
                                         bit_differences=int(summary[3]))
            print(key, result, flush=True)
    different_modes = [i for i in range(20) if first['stock'][64*i:64*(i+1)] != first['indexed'][64*i:64*(i+1)]]
    if different_modes != [8, 9, 10, 11]:
        raise ValueError(f'Unexpected affected modes {different_modes}')
    (out / 'summary.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf8')
    # The diagnostic DLL is never a substitute for official acceptance.
    return 2 if any(item['vulkan_exit'] for item in results.values()) else 0


if __name__ == '__main__':
    sys.exit(main())
