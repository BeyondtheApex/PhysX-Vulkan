# SPDX-License-Identifier: Apache-2.0
"""Isolate PGS cloth preintegration vs terrain midphase in separate CUDA builds.

Uses a rebuilt SurfacePinReference with single-mode selection. The two versions
reuse the same geometry controls, contact ordering and delay kernels. Only the
second version adds a stream event. These are diagnostic trajectories only.
"""
import argparse
from array import array
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

from SurfaceNetTiming import TIMER, add_event, once
from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes
from SurfaceTerrainDiagnostic import prepare

# Case, single PGS mode and zero-based first differing frame.
CASES = {'tilesnet': (33, 98, 4), 'heightnet': (35, 86, 3)}
WORDS = 16 * 308


def order_contacts(text):
    # One warp visits contacts by element, weights, unsigned magnitudes
    # of normal and separation bits, then slot. Keep each contact's own
    # lane and the original solve body. This is intentionally slow.
    begin = text.index('const PxU32 nbBlocksRequired', text.index('static __device__ void solveRigidClothContact('))
    end = text.index('PxgFemOtherContactInfo& contactInfo = contactInfos[workIndex];', begin)
    return text[:begin] + r"""
if(blockIdx.x || threadIdx.x>=32) return;
const PxU32 threadIndexInWarp=threadIdx.x & 31;
PxgVelocityReader velocityReader(prePrepDesc,solverCoreDesc,artiCoreDesc,sharedDesc,numSolverBodies);
PxU32 prev[9]={};
for(PxU32 sorted=0;sorted<tNumContacts;++sorted)
{
    __syncwarp();
    PxU32 best[9]={};
    PxU32 workIndex=0xffffffffu;
    for(PxU32 c=0;c<tNumContacts;++c)
    {
        const float4 w=constraints[c/32].barycentric[c&31];
        const float4 n=constraints[c/32].normal_errorW[c&31];
        const PxU32 element=PxGetClothElementIndex(contactInfos[c].pairInd1);
        PxU32 key[9]={element|(w.w==0.f?0x80000000u:0u),w.w==0.f?__float_as_uint(w.x):0u,w.w==0.f?__float_as_uint(w.y):0u,w.w==0.f?__float_as_uint(w.z):0u,
                     __float_as_uint(n.x)&0x7fffffffu,__float_as_uint(n.y)&0x7fffffffu,__float_as_uint(n.z)&0x7fffffffu,__float_as_uint(n.w)&0x7fffffffu,c};
        bool after=false,earlier=false;
        for(int t=8;t>=0;--t)
        {
            if(key[t]!=prev[t])after=key[t]>prev[t];
            if(key[t]!=best[t])earlier=key[t]<best[t];
        }
        if((sorted==0 || after) && (workIndex==0xffffffffu || earlier))
        {
            for(PxU32 t=0;t<9;++t)best[t]=key[t];
            workIndex=c;
        }
    }
    if(workIndex==0xffffffffu) return;
    for(PxU32 t=0;t<9;++t) prev[t]=best[t];
    if(threadIndexInWarp!=(workIndex&31)) continue;
""" + text[end:]


def preintegrate(text, frame, delay):
    name = 'extern "C" __global__ __launch_bounds__(PxgFEMClothKernelBlockDim::CLOTH_PREINTEGRATION, 1)'
    text = once(text, name, TIMER + '\n__device__ unsigned diagnosticIndex=0;\n' + name)
    start = text.index(name)
    end = text.index('extern "C" __global__', start + len(name))
    part = text[start:end]
    # The entire 25-vertex fixture fits in block zero.
    key = 'if(globalThreadIndex < nbVerts)'
    pause = r"""
    __shared__ unsigned probeFrame;
    if(!blockIdx.x)
    {
        if(!globalThreadIndex) probeFrame=diagnosticIndex++;
        __syncthreads();
        if(probeFrame==TARGET) diagnosticWait(DELAY);
    }
    """
    part = once(part, key, pause.replace('TARGET', f'{frame}u').replace('DELAY', f'{delay}u') + key)
    key = 'positions[globalThreadIndex] = make_float4(pos.x, pos.y, pos.z, tPos.w);'
    part = once(part, key, key + r"""
            if(globalThreadIndex==14)
                printf("PRE %llu %u %.9f %.9f\n",diagnosticTime(),probeFrame,tPos.z,pos.z);
""")
    return text[:start] + part + text[end:]


def midphase(text, height, tail):
    # Read the vertices already loaded by the kernel. Delay return on a
    # single thread so narrow phase can still see the updated positions.
    if height:
        start = text.index('struct clothHeightfieldScratch')
        end = text.index('extern "C" __global__ void cloth_midphaseVertexHeightfieldLaunch', start)
        part = text[start:end]
        key = 'triangleBound = triBoundingBox(worldV0, worldV1, worldV2);'
        part = once(part, key, key + r"""
                printf("MID %llu %u %u %.8f %u %.8f %u %.8f\n",diagnosticTime(),triangleIdx,
                       vertIdx.x,worldV0.z,vertIdx.y,worldV1.z,vertIdx.z,worldV2.z);
""")
        key = 'samples, localBound.minimum.y, localBound.maximum.y, cmIdx, triangleIdx, startIndex + pairOffset, stackSize, tStackPtr);'
        part = once(part, key, key + r"""
            for(PxU32 j=0;j<nbPairs && startIndex+pairOffset+j<stackSize;++j)
                printf("KEY %llu %u %u\n",diagnosticTime(),triangleIdx,tStackPtr[startIndex+pairOffset+j].z);
""")
    else:
        core = text.index('__device__ static inline void femClothTriMeshMidphaseCore')
        start = text.rindex('template', 0, core)
        end = text.index('__device__ static inline void femClothClothMidphaseCore', start)
        part = text[start:end]
        key = 'const PxVec3 worldV2 = PxLoad3(triangleVerts[vertInds.z]);'
        part = once(part, key, key + r"""
            if(!threadIdx.x)
                printf("MID %llu %u %u %.8f %u %.8f %u %.8f\n",diagnosticTime(),triangleIdx,
                       vertInds.x,worldV0.z,vertInds.y,worldV1.z,vertInds.z,worldV2.z);
""")
        key = 'tStackPtr[index + i] = make_uint4(cmIdx, triangleIdx, op.mPrimIndex, 0);'
        part = once(part, key, key + r"""
                            printf("KEY %llu %u %u\n",diagnosticTime(),triangleIdx,op.mPrimIndex);
""")
    pos = part.rindex('}')
    wait = f'    if(!threadIdx.x && !threadIdx.y && !blockIdx.x) diagnosticWait({tail}u);\n'
    return text[:start] + TIMER + part[:pos] + wait + part[pos:] + text[end:]


def build_pair(build, exe, out, frame, args):
    base = out / 'geometry'
    base.mkdir()
    options = SimpleNamespace(vertex=True, height=True, filter=True, reflection=True, arch=args.arch)
    prepare(build, base, options)
    objects = {p.name: p for p in base.glob('*.obj')}
    entries = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))

    def unit(name):
        value, = (u for u in entries if Path(u['file']).name == name)
        return value

    height = args.case == 'heightnet'
    kernel = 'femClothHFMidPhase.cu' if height else 'femClothClothMidPhase.cu'
    for variant in ('delayed', 'fenced'):
        folder = out / variant
        folder.mkdir()
        if variant == 'delayed':
            if height:
                shutil.copy2(base / 'heightfieldUtil.cuh', folder)
            for name in ('FEMClothExternalSolve.cu', 'FEMCloth.cu', kernel):
                entry = unit(name)
                text = Path(entry['file']).read_text(encoding='utf8')
                if name == 'FEMClothExternalSolve.cu':
                    text = order_contacts(text)
                elif name == 'FEMCloth.cu':
                    text = preintegrate(text, frame, args.delay_us * 1000)
                else:
                    text = midphase(text, height, args.tail_us * 1000)
                obj = folder / (name + '.obj')
                compile_gpu_probe(folder, entry, text, args.arch, obj)
                objects[obj.name] = obj
        else:
            event = add_event(folder, unit('PxgSimulationController.cpp'))
            objects[event.name] = event
        link_gpu_probes(build, folder, objects)
        for name in (exe.name, 'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
            shutil.copy2(exe.parent / name, folder)


def metrics(path, frame):
    lines = [line.split() for line in path.read_text(encoding='utf8', errors='replace').splitlines()]
    pre = {int(r[2]): r for r in lines if r and r[0] == 'PRE'}
    if set(pre) != set(range(16)):
        raise ValueError(f'Incomplete preintegration timestamps in {path}')
    # Calls on one stream are ordered. Each active terrain step here reads
    # all 32 triangles. Both target steps precede any obstacle removal.
    mid = sorted((r for r in lines if r and r[0] == 'MID'), key=lambda r: int(r[1]))
    current = mid[32*frame:32*(frame+1)]
    if len(current) != 32 or {int(r[2]) for r in current} != set(range(32)):
        raise ValueError(f'Incomplete midphase reads in {path}')
    lo, hi = int(current[0][1]), int(mid[32*(frame+1)][1])
    pairs = Counter((int(r[2]), int(r[3])) for r in lines if r and r[0] == 'KEY' and lo <= int(r[1]) < hi)
    if not pairs:
        raise ValueError(f'No terrain candidates in {path}')
    dt = [int(r[1]) - int(pre[frame][1]) for r in current]
    z = sorted({float(r[i+1]) for r in current for i in (3, 5, 7) if int(r[i]) == 14})
    return dict(mid_minus_pre_ns=[min(dt), max(dt)], before_z=float(pre[frame][3]), after_z=float(pre[frame][4]),
                mid_z=z, candidates=sum(pairs.values())), pairs


def trace(path, mode):
    values = array('f', path.read_bytes())
    if len(values) == 128 * WORDS and mode is not None:
        values = values[WORDS*mode:WORDS*(mode+1)]
    if len(values) != WORDS or not all(map(math.isfinite, values)):
        raise ValueError(f'Invalid trajectory {path}')
    return values


def compare(a, b):
    delta = [abs(x-y) for x, y in zip(a, b)]
    return dict(bitwise=a.tobytes() == b.tobytes(), peak=max(delta), over=sum(x > 1.e-5 for x in delta),
                first_over=next((divmod(i, 308) for i, x in enumerate(delta) if x > 1.e-5), None))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('build', type=Path)
    cli.add_argument('reference', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('case', choices=CASES)
    cli.add_argument('--arch', type=int)
    cli.add_argument('--delay-us', type=int, default=1500)
    cli.add_argument('--tail-us', type=int, default=1800)
    cli.add_argument('--repeats', type=int, default=1)
    cli.add_argument('--compare', type=Path, nargs='+', default=[], help='Optional single-mode or full-grid captures')
    args = cli.parse_args()
    if not (0 <= args.delay_us < args.tail_us <= 5000 and 1 <= args.repeats <= 8):
        cli.error('Expected 0 <= delay < tail <= 5000 us and 1..8 repeats')
    kind, mode, frame = CASES[args.case]
    exe = args.reference.resolve(strict=True)
    out = args.output.resolve()
    refs = {str(path): trace(path, mode) for path in args.compare}
    out.mkdir(parents=True, exist_ok=False)
    build_pair(args.build.resolve(strict=True), exe, out, frame, args)
    manifest = dict(case=args.case, mode=mode, frame=frame, delay_us=args.delay_us, tail_us=args.tail_us, runs=[])
    for i in range(args.repeats):
        run = {}
        data, keys = {}, {}
        for variant in ('delayed', 'fenced'):
            folder = out / variant
            output = folder / f'{args.case}-{i}.bin'
            log = output.with_suffix('.log')
            with log.open('xb') as stream:
                subprocess.run([folder / exe.name, output, str(kind), str(mode)], cwd=folder, check=True,
                               stdout=stream, stderr=subprocess.STDOUT)
            sample = data[variant] = trace(output, None)
            records, keys[variant] = metrics(log, frame)
            records['sha256'] = hashlib.sha256(sample.tobytes()).hexdigest()
            records['comparisons'] = {k: compare(sample, v) for k, v in refs.items()}
            run[variant] = records
        run['delayed_vs_fenced'] = compare(data['delayed'], data['fenced'])
        run['extra_candidates'] = sum((keys['delayed'] - keys['fenced']).values())
        run['absent_candidates'] = sum((keys['fenced'] - keys['delayed']).values())
        manifest['runs'].append(run)
        print(json.dumps(run), flush=True)
        (out / 'measurements.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
