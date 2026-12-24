# SPDX-License-Identifier: Apache-2.0
"""Compare stream and reduction controls for public boxnet and hullnet scenes.

Use build in an x64 MSVC developer shell with CUDA, Vulkan SDK and Ninja
Release object trees. Then run one or more mode lists into fresh directories.
Controls produce new DLLs. No modified library is a stock reference.
"""
import argparse
from array import array
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from types import SimpleNamespace

from SurfaceNetDiagnostic import build_client, SIZE, WIDTH, compare
from SurfaceNetTiming import add_event, once
from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes, split
from SurfaceTerrainDiagnostic import prepare
from SurfaceTerrainTiming import order_contacts
from VolumeTerrainOrder import copy_runtime, unit


VARIANTS = ('vk', 'cuda', 'cuda-event', 'cuda-order', 'cuda-both', 'vk-order')
CASES = ('boxnet', 'hullnet')
TERRAIN = ('tilesnet', 'heightnet', 'masktilesnet', 'maskheightnet')
GEOMETRY = ('cuda-geometry', 'cuda-geometry-order', 'cuda-geometry-both')


def ordered_shader(text):
    # The diagnostic runs the old serial accumulation independently of
    # the production incidence lists, even on devices with parallel atomics.
    text = once(text, 'bool orderedContacts() { return p.faceShapes!=0 && p.nodes==0; }',
                'bool orderedContacts() { return false; }')
    key = '    if(p.stage>=6) { solve(i); return; }'
    return once(text, key, r"""    if(p.stage==7)
    {
        if(i!=0) return;
        uint last[9]={0,0,0,0,0,0,0,0,0};
        uint total=min(pins[0].x,p.slots);
        [loop] for(uint sorted=0;sorted<total;++sorted)
        {
            uint best[9]={0,0,0,0,0,0,0,0,0};
            uint slot=0xffffffffu;
            [loop] for(uint c=0;c<total;++c)
            {
                uint at=rowIndex(c);
                uint id=pins[at].x;
                uint3 weights=(id>>31)!=0?pins[at+2].xyz:uint3(0);
                uint4 normal=pins[at+1]&0x7fffffffu;
                uint key[9]={id,weights.x,weights.y,weights.z,normal.x,normal.y,normal.z,normal.w,c};
                bool after=false,earlier=false;
                [unroll] for(int t=8;t>=0;--t)
                {
                    if(key[t]!=last[t]) after=key[t]>last[t];
                    if(key[t]!=best[t]) earlier=key[t]<best[t];
                }
                if((sorted==0 || after) && (slot==0xffffffffu || earlier))
                {
                    [unroll] for(uint t=0;t<9;++t) best[t]=key[t];
                    slot=c;
                }
            }
            if(slot==0xffffffffu){fail(8192);return;}
            [unroll] for(uint t=0;t<9;++t) last[t]=best[t];
            solve(slot);
        }
        return;
    }
""" + key)


def build_ordered_vulkan(build, folder):
    u = unit(build, 'SurfacePins.cpp')
    source = Path(u['file']).parent
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent, folder)
    shader = 'SurfacePins.slang'
    text = ordered_shader((source / shader).read_text(encoding='utf8'))
    (folder / shader).write_text(text, encoding='utf8')

    def run(cmd):
        subprocess.run(cmd, cwd=folder, check=True)
    run(['slangc', shader, '-I', source, '-entry', 'main', '-stage', 'compute',
         '-target', 'spirv', '-profile', 'spirv_1_5', '-emit-spirv-via-glsl',
         '-capability', 'GLSL_400+GL_ARB_gpu_shader5', '-fp-mode', 'precise', '-o', 'SurfacePins.spv'])
    run(['spirv-val', '--target-env', 'vulkan1.2', 'SurfacePins.spv'])
    run(['cmake', '-DINPUT=SurfacePins.spv', '-DOUTPUT=SurfacePins.inl', '-P', source / 'Embed.cmake'])
    shutil.copy2(u['file'], folder)
    flags = split(u['command'])
    flags = flags[:next(i for i, x in enumerate(flags) if x.startswith('/Fo'))]
    run([flags[0], '/I'+str(folder), *flags[1:], '/c', '/I'+str(source), '/Foprobe.obj', 'SurfacePins.cpp'])
    ninja = (build / 'build.ninja').read_text(encoding='utf8')
    link, = (b for b in ninja.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysX_release ' in b)
    objects = link.split(': CXX_SHARED_LIBRARY_LINKER__PhysX_release ')[1].splitlines()[0].split(' |')[0].split()
    old, = (p for p in objects if Path(p).name == 'SurfacePins.cpp.obj')
    objects[objects.index(old)] = str(folder / 'probe.obj')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', link).group(1)
    rsp = folder / 'link.rsp'
    rsp.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/DLL', '/incremental:no', '/OPT:REF',
                    '/OUT:'+str(folder / binary.name), '/IMPLIB:'+str(folder / 'probe.lib'),
                    '@'+str(rsp)], cwd=build, check=True)


def clone(src, dest):
    dest.mkdir()
    for path in (src / 'probe.exe', *src.glob('PhysX*_64.dll')):
        shutil.copy2(path, dest)


def build(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cuda = args.cuda.resolve(strict=True)
    vk = args.vulkan.resolve(strict=True)
    build_client(cuda, out / 'cuda', True)
    build_client(vk, out / 'vk', False)
    for name in ('cuda-event', 'cuda-order', 'cuda-both'):
        clone(out / 'cuda', out / name)
    event = add_event(out / 'cuda-event', unit(cuda, 'PxgSimulationController.cpp'))
    entry = unit(cuda, 'FEMClothExternalSolve.cu')
    solve = out / 'cuda-order' / 'FEMClothExternalSolve.cu.obj'
    source = Path(entry['file']).read_text(encoding='utf8')
    compile_gpu_probe(solve.parent, entry, order_contacts(source), args.arch, solve)
    link_gpu_probes(cuda, event.parent, {event.name: event})
    link_gpu_probes(cuda, solve.parent, {solve.name: solve})
    link_gpu_probes(cuda, out / 'cuda-both', {event.name: event, solve.name: solve})
    options = VARIANTS
    if args.terrain:
        options += GEOMETRY
        for name in GEOMETRY:
            clone(out / 'cuda', out / name)
        geometry = out / GEOMETRY[0]
        prepare(cuda, geometry, SimpleNamespace(vertex=True, height=True, filter=True,
                                               reflection=False, arch=args.arch))
        objects = {p.name: p for p in geometry.glob('*.obj')}
        objects[solve.name] = solve
        link_gpu_probes(cuda, out / GEOMETRY[1], objects)
        objects[event.name] = event
        link_gpu_probes(cuda, out / GEOMETRY[2], objects)
    (out / 'vk-order').mkdir()
    build_ordered_vulkan(vk, out / 'vk-order')
    shutil.copy2(out / 'vk' / 'probe.exe', out / 'vk-order')
    manifest = {str(p.relative_to(out)): sha256(p.read_bytes()).hexdigest()
                for name in options for p in (out/name).iterdir() if p.suffix in ('.dll', '.exe')}
    (out / 'runtime.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')


def read(path, count):
    data = array('f', path.read_bytes())
    if len(data) != SIZE * count or not all(map(math.isfinite, data)):
        raise ValueError(f'Unexpected trajectory data {path}')
    return [data[i:i + SIZE] for i in range(0, len(data), SIZE)]


def report(modes, left, right):
    result = []
    for x, y in zip(left, right, strict=True):
        row = compare(x, y)
        if row['over']:
            at = next(i for i, (a, b) in enumerate(zip(x, y)) if abs(a - b) > 1.e-5)
            row['first_over'] = [*divmod(at, WIDTH), x[at], y[at]]
        result.append(row)
    return dict(peak=max(r['peak'] for r in result), over=sum(r['over'] for r in result),
                values=len(modes) * SIZE,
                different={str(m): r for m, r in zip(modes, result, strict=True) if not r['bitwise']})


def capture(folder, base, case, modes, variant, device, label=None):
    binary = base / variant / 'probe.exe'
    target = folder / ((label or variant) + '.bin')
    log = target.with_suffix('.log')
    command = [binary, target, ','.join(map(str, modes)), case]
    if variant.startswith('vk') and device is not None:
        command += ['--device', str(device)]
    start = time.monotonic()
    with log.open('xb') as f:
        subprocess.run(command, cwd=binary.parent, stdout=f, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'VK_LAYER_VALIDATE_SYNC': '1'})
    seconds = round(time.monotonic() - start, 3)
    message = log.read_text(encoding='utf8', errors='replace')
    if any(term in message for term in ('VUID-', 'Validation Error', 'SYNC-HAZARD')):
        raise RuntimeError(f'Check validation log {log}')
    words = read(target, len(modes))
    return words, {'seconds': seconds, 'sha256': sha256(target.read_bytes()).hexdigest()}


def run(args):
    base = args.binaries.resolve(strict=True)
    refs = args.refs.resolve(strict=True)
    out = args.output.resolve()
    variants = args.variants
    modes = args.modes
    for items in (variants, args.cases, modes):
        if len(set(items)) != len(items):
            raise ValueError('Duplicate selection')
    if not all(0 <= m < 128 for m in modes):
        raise ValueError('Expected modes from 0 to 127')
    if any(v in GEOMETRY for v in variants) and any(c not in TERRAIN for c in args.cases):
        raise ValueError('Select only terrain cases for the geometry controls')
    manifest = json.loads((base / 'runtime.json').read_text(encoding='utf8'))
    if not set(variants).issubset(Path(p).parts[0] for p in manifest):
        raise ValueError('Rebuild with --terrain first')
    for rel, expected in manifest.items():
        if Path(rel).parts[0] in variants and sha256((base / rel).read_bytes()).hexdigest() != expected:
            raise ValueError('Executable or library modified since build')
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(base / 'runtime.json', out)
    compare_runs(args, base, refs, out, modes, [(name, name) for name in variants])


def compare_runs(args, base, refs, out, modes, recordings):
    mismatch = unstable = False
    for case in args.cases:
        folder = out / case
        folder.mkdir()
        values, files, tests = {}, {}, {}
        for tag, suffix in (('first', ''), ('repeat', '-repeat')):
            if suffix and case in ('masknet', 'masktilesnet', 'maskheightnet'):
                continue
            path = refs / f'surface-{case}{suffix}-v1.ref'
            full = read(path, 128)
            values[tag] = [full[i] for i in modes]
            files[tag] = {'sha256': sha256(path.read_bytes()).hexdigest(), 'name': path.name}
        for tag, variant in recordings:
            values[tag], files[tag] = capture(folder, base, case, modes, variant, args.device, tag)
            print(case, tag, files[tag]['seconds'], 's', flush=True)
        for i, name in enumerate(values):
            for peer in list(values)[:i]:
                r = report(modes, values[name], values[peer])
                tests[name + '-vs-' + peer] = r
                if name.startswith('vk') and not peer.startswith('vk'):
                    mismatch |= r['over'] != 0
                elif name == 'vk-repeat' and peer == 'vk':
                    unstable |= bool(r['different'])
                print(case, name, peer, r['over'], '/', r['values'], 'max', r['peak'],
                      'not bitwise', len(r['different']), flush=True)
        (folder / 'summary.json').write_text(json.dumps(dict(case=case, modes=modes, files=files,
                                                  comparisons=tests), indent=2), encoding='utf8')
    return 1 if unstable else 2 if mismatch else 0


GRIDS = CASES + TERRAIN + ('net', 'masknet', 'maskboxnet', 'maskhullnet', 'fieldnet', 'maskfieldnet')


def replay(args):
    """Build the public probe without CUDA and compare two independent processes."""
    out = args.output.resolve()
    refs = args.refs.resolve(strict=True)
    if len(set(args.cases)) != len(args.cases):
        raise ValueError('Duplicate selection')
    out.mkdir(parents=True, exist_ok=False)
    build_client(args.vulkan.resolve(strict=True), out / 'vk', False)
    manifest = {p.name: sha256(p.read_bytes()).hexdigest()
                for p in (out / 'vk').iterdir() if p.suffix in ('.dll', '.exe')}
    (out / 'runtime.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    modes = list(range(128))
    return compare_runs(args, out, refs, out, modes, [('vk', 'vk'), ('vk-repeat', 'vk')])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='command', required=True)
    p = sub.add_parser('build')
    p.add_argument('cuda', type=Path)
    p.add_argument('vulkan', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--arch', type=int)
    p.add_argument('--terrain', action='store_true', help='Also build the separate terrain controls')
    p = sub.add_parser('replay', help='Repeat all grid modes in two fresh Vulkan processes')
    p.add_argument('vulkan', type=Path)
    p.add_argument('refs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cases', nargs='+', choices=GRIDS, default=GRIDS)
    p.add_argument('--device', type=int)
    p = sub.add_parser('run')
    p.add_argument('binaries', type=Path)
    p.add_argument('refs', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--cases', nargs='+', choices=CASES+TERRAIN, default=CASES)
    p.add_argument('--variants', nargs='+', choices=VARIANTS+GEOMETRY, default=VARIANTS)
    p.add_argument('--modes', nargs='+', type=int, default=list(range(128)))
    p.add_argument('--device', type=int)
    args = cli.parse_args()
    if args.command == 'build':
        build(args)
    elif args.command == 'replay':
        raise SystemExit(replay(args))
    else:
        run(args)
