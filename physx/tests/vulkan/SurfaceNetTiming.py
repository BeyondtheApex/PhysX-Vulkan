# SPDX-License-Identifier: Apache-2.0
"""Test the CUDA cloth broad-phase/cloth-stream dependency with unfiltered inputs.

First run SurfaceNetDiagnostic.py --watch. Pass its output directory as 'base'.
This adds short bounded waits around existing arithmetic only in local CUDA copies.
The fenced variant reuses the very same kernel objects; the only additional
change is a stream event after the cloth BV32 refit. Timings depend on scheduling.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes, split
from SurfaceNetDiagnostic import load, compare

TIMER = r"""
static __device__ unsigned long long diagnosticTime()
{
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}
static __device__ void diagnosticWait(unsigned delayNs)
{
    const unsigned long long start=diagnosticTime();
    for(unsigned i=0;i<200000 && diagnosticTime()-start<delayNs;++i) {}
}
"""


def once(text, key, replacement):
    if text.count(key) != 1:
        raise ValueError('Unexpected source at ' + key)
    return text.replace(key, replacement)


def instrument(src, delay, tail):
    text = src.read_text(encoding='utf8')
    if src.name == 'femClothMidPhase.cu':
        key = 'struct ClothTreeTraverser'
        text = once(text, key, TIMER + key)
        start = text.index(key)
        end = text.index('template<unsigned int WarpsPerBlock>', start)
        key = 'intersect = triBoundingBox(worldV0, worldV1, worldV2).intersects(mBox);'
        insert = r"""
            if(primitiveIndex==1)
                printf("MID %llu %u %.5f %.5f %.5f\n",diagnosticTime(),(unsigned)intersect,worldV0.x,worldV1.x,worldV2.x);
"""
        text = text[:start] + once(text[start:end], key, key + insert) + text[end:]
        key = 's_warpScratch, aabb, tStackPtr, midphasePairsNum, cmIdx, stackSize));'
        return once(text, key, key + f'\n        diagnosticWait({tail*1000}u);')
    key = 'extern "C" __global__ __launch_bounds__(PxgFEMClothKernelBlockDim::CLOTH_PREINTEGRATION, 1)'
    text = once(text, key, TIMER + key)
    start = text.index(key)
    end = text.index('extern "C" __global__', start + len(key))
    part = text[start:end]
    key = 'if(globalThreadIndex < nbVerts)'
    part = once(part, key, f'diagnosticWait({delay*1000}u);\n    ' + key)
    key = 'positions[globalThreadIndex] = make_float4(pos.x, pos.y, pos.z, tPos.w);'
    part = once(part, key, key + r"""
            if(globalThreadIndex==19)
                printf("PRE %llu %.5f %.5f\n",diagnosticTime(),tPos.x,pos.x);
""")
    return text[:start] + part + text[end:]


def add_event(folder, unit):
    src = Path(unit['file'])
    key = 'mFEMClothCore->refitBound(nbActiveFEMCloths, bpStream);'
    event = 'synchronizeStreams(mSimulationCore->mCudaContext, bpStream, mFEMClothCore->getStream());'
    local = folder / src.name
    local.write_text(once(src.read_text(encoding='utf8'), key, key + '\n            ' + event), encoding='utf8')
    obj = folder / (src.name + '.obj')
    args = split(unit['command'])
    args = args[:next(i for i, arg in enumerate(args) if arg.startswith('/Fo'))]
    args += ['/I' + str(src.parent), '/c', '/Fo' + str(obj), str(local)]
    subprocess.run(args, cwd=folder, check=True)
    return obj


def prepare(build, base, out, args):
    watch = base / 'watch'
    commands = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))

    def unit(name):
        entry, = (u for u in commands if Path(u['file']).name == name)
        return entry

    prim = (watch / 'femClothPrimitives.cu.obj').resolve(strict=True)
    objects = {prim.name: prim}
    for variant in ['delayed', 'fenced']:
        folder = out / variant
        folder.mkdir()
        for p in [watch / 'probe.exe', *watch.glob('PhysX*_64.dll')]:
            shutil.copy2(p, folder)
        if variant == 'delayed':
            for name in ['femClothMidPhase.cu', 'FEMCloth.cu']:
                entry = unit(name)
                text = instrument(Path(entry['file']), args.delay_us, args.tail_us)
                obj = folder / (name + '.obj')
                compile_gpu_probe(folder, entry, text, args.arch, obj)
                objects[obj.name] = obj
        else:
            obj = add_event(folder, unit('PxgSimulationController.cpp'))
            objects[obj.name] = obj
        link_gpu_probes(build, folder, objects)


def capture(folder, shape, index, refs):
    path = folder / f'{shape}-{index}.bin'
    log = path.with_suffix('.log')
    with log.open('xb') as f:
        subprocess.run([folder / 'probe.exe', path, 'raw', shape], cwd=folder, check=True,
                       stdout=f, stderr=subprocess.STDOUT)
    actual = load(path)
    rows = log.read_text(encoding='utf8', errors='replace').splitlines()
    events = {tag: [r.split()[1:] for r in rows if r.startswith(tag+' ')]
              for tag in ('PRE', 'MID', 'START')}
    # This single-leaf 32-triangle mesh visits triangle 1 in both opening frames.
    # Separate kernel invocations are ordered on each stream, not across them.
    pre, mid, pairs = (events[tag][1] for tag in ('PRE', 'MID', 'START'))
    record = dict(pre=pre, mid=mid, mid_minus_pre_ns=int(mid[0])-int(pre[0]), candidates=int(pairs[1]),
                  comparisons={k: compare(actual, v) for k, v in refs.items()})
    print(folder.name, shape, index, record, flush=True)
    return record


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'base', 'references', 'output'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--arch', type=int)
    cli.add_argument('--delay-us', type=int, default=200)
    cli.add_argument('--tail-us', type=int, default=250)
    cli.add_argument('--repeat', type=int, default=1)
    args = cli.parse_args()
    if not (0 <= args.delay_us <= 1000 and 0 <= args.tail_us <= 1000 and args.repeat > 0):
        cli.error('choose delays of 0..1000 microseconds and a positive repeat count')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    prepare(args.build.resolve(strict=True), args.base.resolve(strict=True), out, args)
    report = dict(delay_us=args.delay_us, tail_us=args.tail_us, results={})
    for shape in ('net', 'boxnet'):
        refs = {name: load(args.references / f'surface-{shape}{suffix}-v1.ref', True)
                for name, suffix in [('first', ''), ('second', '-repeat')]}
        for variant in ['delayed', 'fenced']:
            report['results'][shape+'-'+variant] = [
                capture(out / variant, shape, i, refs) for i in range(args.repeat)]
    (out/'measurements.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
