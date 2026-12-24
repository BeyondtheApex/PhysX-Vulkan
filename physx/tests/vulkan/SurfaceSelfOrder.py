# SPDX-License-Identifier: Apache-2.0
"""Independent CUDA reduction-order control for SurfaceSelfReference layers.

Run from an MSVC developer shell. Never writes to the stock CUDA build.
Each generated GPU DLL is specific to one 128-vertex layers actor. The
CPU controls builds and captures only. All constraint math stays on GPU.
"""
import argparse
from array import array
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import compile_gpu_probe, link_gpu_probes
from SurfaceNetTiming import once

WORDS = 1544 * 16
ORDER = r"""
// Dedicated to the one-body, 128-vertex public layers scene.
struct LayerContribution {
    PxU32 key, next;
    float4 value;
    float4* deltas;
};
static __device__ LayerContribution layerNodes[65536*4];
static __device__ PxU32 layerHeads[128];

PX_FORCE_INLINE __device__ void layerAdd(PxU32 workIndex,PxU32 corner,const PxVec4T<PxU32>& ids,
                                         PxgFEMCloth* cloth,float4 value,bool edge)
{
    if(ids[corner]>=128 || cloth->mNbVerts!=128)
    {
        printf("INVALID LAYER VERTEX\n");
        return;
    }
    PxU32 id=workIndex*4+corner;
    LayerContribution& node=layerNodes[id];
    const bool reverse=REVERSE;
    node.key=(corner<<28) | ((ids[0]^((!edge && reverse)?127u:0u))<<21) | (ids[1]<<14) | (ids[2]<<7) | ids[3];
    node.deltas=cloth->mDeltaPos;
    node.value=value;
    node.next=atomicExch(layerHeads+ids[corner],id+1);
}
PX_FORCE_INLINE __device__ void layerFinish()
{
    __syncthreads();
    const PxU32 v=threadIdx.x;
    if(v>=128) return;
    PxU32 cursor=layerHeads[v];
    if(!cursor) return;
    float4* deltas=layerNodes[cursor-1].deltas;
    // A private insertion sort in each vertex list. Each contribution
    // occurs exactly once. Identical keys have identical contributions.
    PxU32 root=0;
    while(cursor)
    {
        LayerContribution& node=layerNodes[cursor-1];
        PxU32 next=node.next;
        PxU32 prior=0,p=root;
        while(p && layerNodes[p-1].key<node.key)
        {
            prior=p;
            p=layerNodes[p-1].next;
        }
        if(prior) layerNodes[prior-1].next=cursor;
        else root=cursor;
        node.next=p;
        cursor=next;
    }
    float4 total=deltas[v];
    while(root)
    {
        const LayerContribution& node=layerNodes[root-1];
        total.x=__fadd_rn(total.x,node.value.x);
        total.y=__fadd_rn(total.y,node.value.y);
        total.z=__fadd_rn(total.z,node.value.z);
        total.w=__fadd_rn(total.w,node.value.w);
        root=node.next;
    }
    deltas[v]=total;
}
"""


def order(text, args):
    # The packed key compares the corner and four seven-bit vertex IDs.
    # Only the first ID of vertex-triangle contacts can be descending.
    reverse = 'true' if args.order == 'descending' else 'false'
    if args.flip_vertex is not None:
        reverse += f' != (ids[corner]=={args.flip_vertex}u)'
    header = ORDER.replace('REVERSE', reverse)
    if args.trace:
        key = 'root=node.next;'
        header = once(header, key, r"""
        if(v==104 || v==97 || v==105)
            printf("A %u %08x %.9g %.9g %.9g %.9g\n",v,node.key,node.value.z,node.value.w,total.z,total.w);
        """ + key)
    start = text.index('PX_FORCE_INLINE __device__ void applyContactDelta(')
    text = text[:start] + header + text[start:]
    for name, solve in [('applyContactDelta', True), ('countContact', False)]:
        signature = 'void ' + name + '('
        text = once(text, signature, signature + 'PxU32 workIndex,bool edge,')
        for k, cloth in enumerate(['cloth0', 'cloth0or1', 'cloth1', 'cloth1']):
            # Keep the original activation guards and unrounded formulas.
            # Store contributions in a separate pass before ordered addition.
            if solve:
                src = '\n\t\t'.join(f'atomicAdd(&{cloth}->mDeltaPos[vertIndices[{k}]].{c}, dx{k}.{c});'
                                     for c in 'xyz')
                value = f'make_float4(dx{k}.x,dx{k}.y,dx{k}.z,0.f)'
            else:
                src = f'atomicAdd(&{cloth}->mDeltaPos[vertIndices[{k}]].w, coeff{k});'
                value = f'make_float4(0.f,0.f,0.f,coeff{k})'
            text = once(text, src, f'layerAdd(workIndex,{k},vertIndices,{cloth},{value},edge);')
        for contact in ('VT', 'EE'):
            kernel = 'cloth_' + ('solveClothClothDelta' + contact if solve else
                                  'queryClothClothContact' + contact + 'Count') + 'Launch('
            i = text.index('const PxU32 nbBlocksRequired', text.index('void ' + kernel))
            j = text.index('PxgFemFemContactInfo& contactInfo = contactInfos[workIndex];', i)
            end = text.index('\n}', j)
            edge = 'true' if contact == 'EE' else 'false'
            body = once(text[j:end], name + '(', name + '(workIndex,' + edge + ',')
            # A single block can synchronize the two stages without adding
            # launches to the upstream graph. All of its lanes reach finish.
            text = text[:i] + r"""
    if(blockIdx.x) return;
    if(tNumContacts>65536 || blockDim.x<128)
    {
        if(!threadIdx.x) printf("INVALID LAYER CONTACTS %u %u\n",tNumContacts,blockDim.x);
        return;
    }
    if(threadIdx.x<128) layerHeads[threadIdx.x]=0;
    __syncthreads();
    for(PxU32 workIndex=threadIdx.x;workIndex<tNumContacts;workIndex+=blockDim.x)
    {
        """ + body + '\n    layerFinish();' + text[end:]
    return text


def trace_constraints(text):
    # Print values already computed by the original kernels. No fitted
    # coordinates, forces, offsets or reference-file samples enter them.
    key = 'positions[groupThreadIdx] = pos;'
    text = once(text, key, r"""
                if(groupThreadIdx==105 || groupThreadIdx==104 || groupThreadIdx==97)
                    printf("S %u %u %.9g %.9g %.9g %.9g %.9g\n",groupThreadIdx,(unsigned)isSharedPartition,
                           pos_invMass.y,pos.y,pos.z,delta.y,vel.y);
                """ + key)
    key = 'if (isShared)\n\t{\n\t\tclothSharedEnergySolvePerTrianglePair'
    text = once(text, key, 'float4 p0=x0,p1=x1,p2=x2,p3=x3;\n    ' + key)
    key = 'PxU32 writeIndex0 = writeIndices[workIndex];'
    return once(text, key, r"""
    if(vertexIndex.x==105 || vertexIndex.y==105 || vertexIndex.z==105 || vertexIndex.w==105)
        printf("P %u %u %u %u %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
               workIndex,(unsigned)isShared,vertexIndex.x,vertexIndex.y,vertexIndex.z,vertexIndex.w,
               p0.y,p1.y,p2.y,p3.y,x0.y,x1.y,x2.y,x3.y,p0.z,p1.z,p2.z,p3.z);
    """ + key)


def prepare(build, folder, args):
    commands = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    objects = {}
    sources = ['FEMClothExternalSolve.cu']
    if args.trace:
        sources.append('FEMCloth.cu')
    for name in sources:
        unit, = (u for u in commands if Path(u['file']).name == name)
        text = Path(unit['file']).read_text(encoding='utf8')
        patched = trace_constraints(text) if name == 'FEMCloth.cu' else order(text, args)
        obj = folder / (name + '.obj')
        compile_gpu_probe(folder, unit, patched, args.arch, obj)
        objects[obj.name] = obj
    link_gpu_probes(build, folder, objects)


def read(path, mode, external=False):
    values = array('f', path.read_bytes())
    if external and mode is not None and len(values) == 64 * WORDS:
        values = values[mode*WORDS:(mode+1)*WORDS]
    if len(values) != (64 if mode is None else 1) * WORDS or not all(map(math.isfinite, values)):
        raise ValueError(f'Incomplete or invalid layers trace {path}')
    return values


def compare(a, b, mode):
    count = 0
    peak = 0.
    first = None
    for i, (x, y) in enumerate(zip(a, b)):
        error = abs(x-y)
        peak = max(peak, error)
        if error > 1.e-5:
            count += 1
            if first is None:
                first = [i // WORDS if mode is None else mode, (i % WORDS) // 1544, i % 1544]
    return dict(bitwise=a.tobytes() == b.tobytes(), over=count, peak=peak, first_over=first)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('build', type=Path)
    cli.add_argument('reference', type=Path)
    cli.add_argument('output', type=Path)
    cli.add_argument('--arch', type=int)
    cli.add_argument('--mode', type=int)
    cli.add_argument('--order', choices=['descending', 'ascending'], default='descending',
                     help='Query-point order within a VT corner. Default matches SurfaceContact.slang.')
    cli.add_argument('--trace', action='store_true', help='Trace contacts and shared constraints for a single mode.')
    cli.add_argument('--flip-vertex', type=int, help='Reverse one vertex list for a causal perturbation.')
    cli.add_argument('--compare', type=Path, nargs='+', default=[], help='Single-mode or full captures for comparison.')
    args = cli.parse_args()
    if args.mode is not None and not 0 <= args.mode < 64:
        cli.error('expected mode 0..63')
    if args.flip_vertex is not None and not 0 <= args.flip_vertex < 128:
        cli.error('expected vertex 0..127')
    if args.mode is None and (args.trace or args.flip_vertex is not None):
        cli.error('select a single mode for tracing or a local perturbation')
    exe = args.reference.resolve(strict=True)
    folder = args.output.resolve()
    refs = {str(p): read(p, args.mode, True) for p in args.compare}
    folder.mkdir(parents=True, exist_ok=False)
    prepare(args.build.resolve(strict=True), folder, args)
    for name in (exe.name, 'PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(exe.parent / name, folder)
    path = folder / 'layers.bin'
    cmd = [folder / exe.name, path, 'layers']
    if args.mode is not None:
        cmd.append(str(args.mode))
    log = folder / 'layers.log'
    with log.open('xb') as stream:
        subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if b'INVALID LAYER' in log.read_bytes():
        raise RuntimeError(f'Fixture limits exceeded, see {log}')
    samples = read(path, args.mode)
    report = dict(order=args.order, mode=args.mode, flip_vertex=args.flip_vertex, trace=args.trace, values=len(samples),
                  sha256=hashlib.sha256(samples.tobytes()).hexdigest(),
                  comparisons={k: compare(samples, ref, args.mode) for k, ref in refs.items()})
    (folder / 'measurements.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
