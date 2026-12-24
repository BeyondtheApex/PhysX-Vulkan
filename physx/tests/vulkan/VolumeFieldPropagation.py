# SPDX-License-Identifier: Apache-2.0
"""Isolate the first TGS volume heightfield divergence without changing production traversal."""
import argparse
from array import array
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe
from VolumeTerrainOrder import HERE, build_vulkan, copy_runtime, cuda_control, digest, read, run, unit, vulkan_control


def replace(s, key, value):
    if s.count(key) != 1:
        raise ValueError(f'Unexpected source near {key}')
    return s.replace(key, value)


def cuda_trace(s):
    # Only print selected iterations. The ordering rule is independent
    # of iteration, contact values and the public CUDA trace.
    fn = s.index('static __device__ void solveRigidSoftBodyContact(')
    key = 'if(blockIdx.x!=0) return;'
    pos = s.index(key, fn)+len(key)
    key = 'femCollision.writeSoftBody(softbody, tetId, bc, deltaPos);'
    after = s.index(key, pos)+len(key)
    end = s.index('        }\n\t}', after)
    return '__device__ unsigned probeStep=0;\n'+s[:pos]+r'''
        __shared__ unsigned step;
        if(!idx){step=probeStep++; printf("C %u %u\n",step,tNumContacts);}
        __syncthreads();
'''+s[pos:after]+r'''
                if(step<2 || (step>=234 && step<252))
                    printf("I %u %u %.9g %.9g %.9g %.9g %.9g\n",step,rank,femCollision.deltaLambdaN,femCollision.deltaLambdaT,femCollision.tangent.x,femCollision.tangent.y,femCollision.tangent.z);
                if(step<2 || (step>=234 && step<252))
                {
                    const float4 n=constraint.normal_errorW[threadIndexInWarp];
                    printf("R %u %u %u %u %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",step,pass,rank,workIndex,
                     __float_as_uint(bc.x),__float_as_uint(bc.y),__float_as_uint(bc.z),__float_as_uint(bc.w),
                     __float_as_uint(n.x),__float_as_uint(n.y),__float_as_uint(n.z),__float_as_uint(n.w),
                     __float_as_uint(deltaPos.x),__float_as_uint(deltaPos.y),__float_as_uint(deltaPos.z),
                     __float_as_uint(appliedForces[workIndex]));
                }
'''+s[after:end]+r'''
        }
        __syncthreads();
        if(idx<4 && (step<2 || (step>=234 && step<252)))
        {
            const float4 a=softbodies[0].mSimDelta[idx], x=softbodies[0].mSimPosition_InvMass[idx];
            printf("V %u %u %08x %08x %08x %08x %08x %08x %08x %08x\n",step,idx,__float_as_uint(a.x),
                   __float_as_uint(a.y),__float_as_uint(a.z),__float_as_uint(a.w),__float_as_uint(x.x),
                   __float_as_uint(x.y),__float_as_uint(x.z),__float_as_uint(x.w));
'''+s[end:]


def build_cuda(build, folder, arch, swap):
    u = unit(build, 'softBody.cu')
    path = Path(u['file'])
    sdk = next(p for p in path.parents if (p / 'include/PxPhysicsAPI.h').is_file())
    source = cuda_control(path.read_text(encoding='utf8'))
    if swap:
        source = replace(source, 'rank!=pass', 'rank!=((pass^1u)<tNumContacts?(pass^1u):pass)')
    header = path.parent / 'deformableUtils.cuh'
    key = 'const bool isActive = wasActive || CN < 0.0f;'
    h = replace(header.read_text(encoding='utf8'), key, key+r'''
        if(checkOnlyActivity && probeStep>=243 && probeStep<=251)
            printf("Q %u %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                   probeStep,threadIdx.x,unsigned(isActive),CN,bc.x,bc.y,bc.z,initPen,normal.x,normal.y,normal.z);
''')
    (folder / header.name).write_text(h, encoding='utf8')
    build_gpu_probe(build, folder, u, cuda_trace(source), arch)
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent, folder)
    shutil.copy2(binary, folder)
    client = (HERE / 'VolumePairReference.cpp').read_text(encoding='utf8')
    client = replace(client, 'i=0;ok && i<volumeCases[index].modes;++i', 'i=39;ok && i<40;++i')
    (folder / 'client.cpp').write_text(client, encoding='utf8')
    subprocess.run(['cl', '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/DNDEBUG',
                    '/I'+str(HERE), '/I'+str(sdk / 'include'), 'client.cpp', '/link',
                    '/LIBPATH:'+str(binary.parent), 'PhysX_64.lib', 'PhysXCommon_64.lib',
                    'PhysXCooking_64.lib', 'PhysXFoundation_64.lib', 'PhysXExtensions_static_64.lib'],
                   cwd=folder, check=True)


def field_only(s):
    # The original reference is checked in full before this single-mode
    # client seeks to the start of the requested 32-frame record.
    s = replace(s, 'for(PxU32 trial=0;trial<test.modes;++trial)',
                'trace.seekg(39*32*72*4);\n    for(PxU32 trial=39;trial<40;++trial)')
    s = replace(s, 'bytes=test.modes*frames', 'bytes=40*frames')
    s = replace(s, ' || trace.peek()!=std::char_traits<char>::eof()', '')
    s = replace(s, '110592u', '2304u')
    return replace(s, 'sparse: 512 CUDA frames, 36864 components passed', 'probe: 32 frames captured')


def trace(log):
    counts, rows, sums, inactive = {}, {}, {}, {}
    for line in log.read_text(encoding='utf8', errors='replace').splitlines():
        f = line.split()
        if not f or f[0] not in ('C','R','V','Q'):
            continue
        step = int(f[1])
        if f[0]=='C':
            counts[step] = int(f[2])
        elif f[0]=='R':
            rows.setdefault(step, {})[int(f[3])] = f[5:]
        elif f[0]=='V':
            sums.setdefault(step, {})[int(f[2])] = f[3:]
        else:
            inactive.setdefault(step, []).append(f[2:])
    if sorted(counts)!=list(range(288)) or len(rows[0])!=counts[0] or len(sums[0])!=4:
        raise ValueError(f'Incomplete probe {log}')
    return counts, rows, sums, inactive


def trajectory(x,y):
    if len(x)!=2304 or len(y)!=2304 or not all(map(math.isfinite,x+y)):
        raise ValueError('Invalid trajectory')
    e = [abs(i-j) for i,j in zip(x,y)]
    def where(i):
        return [i//72, i%72, x[i], y[i]]
    return dict(peak=max(e), location=where(e.index(max(e))),
                first=next((where(i) for i,v in enumerate(e) if v), None),
                over=sum(v>1e-5 for v in e), bitwise=x.tobytes()==y.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('cuda','vulkan','refs','output'):
        p.add_argument(key, type=Path)
    p.add_argument('--arch', type=int)
    p.add_argument('--device', type=int)
    args = p.parse_args()
    refs = args.refs.resolve()
    raw = read(refs / 'volume-field-v1.ref')[39*2304:40*2304]
    dest = args.output.resolve()
    dest.mkdir(parents=True)
    os.environ['VK_LAYER_VALIDATE_SYNC'] = '1'
    results, captures, diagnostics = {}, [], []
    for swap in (False,True):
        name = 'adjacent' if swap else 'ascending'
        cu, vk = dest / (name+'-cuda'), dest / (name+'-vulkan')
        cu.mkdir()
        vk.mkdir()

        def transform(shader):
            s = vulkan_control(shader)
            return replace(s, 'sorted[rank]=i', 'sorted[(rank^1u)<count?(rank^1u):rank]=i') if swap else s

        build_cuda(args.cuda.resolve(), cu, args.arch, swap)
        build_vulkan(args.vulkan.resolve(), vk, transform, ('Field',), field_only)
        if run(cu, 'probe', [cu / 'client.exe', 'field.bin', '--field']):
            raise RuntimeError('CUDA capture failed')
        cmd = [vk / 'client.exe', refs / 'particles.ref']
        if args.device is not None:
            cmd.extend(['--device',str(args.device)])
        code = run(vk, 'probe', cmd)
        if code not in (0,7):
            raise RuntimeError('Vulkan capture failed')
        x,y = [array('f', (d / 'field.bin').read_bytes()) for d in (cu,vk)]
        curves = trajectory(x,y)
        results[name] = dict(controls=curves, raw=trajectory(raw,y), raw_exit=code,
                             hashes=[digest(d / 'field.bin') for d in (cu,vk)])
        captures.append(x)
        diagnostics.append(trace(cu / 'probe.log'))
    a,b = diagnostics
    results['between_orders'] = trajectory(*captures)
    results['equal_counts'] = a[0]==b[0]
    results['equal_first_terms'] = a[1][0]==b[1][0]
    results['first_sums'] = [m[2][0] for m in diagnostics]
    results['active'] = {step:[len(m[1].get(step, {})) for m in diagnostics] for step in range(243,252)}
    results['queries'] = [m[3].get(249, []) for m in diagnostics]
    (dest / 'summary.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf8')
    for key in ('ascending','adjacent','between_orders','active'):
        print(key,results[key])
    if not all(results[n]['controls']['bitwise'] for n in ('ascending','adjacent')):
        raise SystemExit('Same-order diagnostic differs')


if __name__ == '__main__':
    main()
