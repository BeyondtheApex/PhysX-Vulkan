# SPDX-License-Identifier: Apache-2.0
"""Reproduce the two tetrahedral contact reduction orders in isolated GPU builds."""
import argparse
from array import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

from SurfaceSdfDiagnostic import build_gpu_probe, split
from VolumeTerrainOrder import HERE, unit, copy_runtime

WORDS = 32 * 2 * 72


def cuda_control(src, descending):
    start=src.index('extern "C" __global__ void sb_solveOutputSSDeltaVLaunchTGS(')
    i=src.index('const PxU32 nbBlocksRequired',start)
    j=src.index('PxgFemFemContactInfo& contactInfo = contactInfos[workIndex];',i)
    if j > src.index('\n}', i):
        raise ValueError('Unexpected CUDA solve loop')
    # In this scene a single simulation vertex identifies each query. Keep
    # the original workIndex for all constraints and force history accesses.
    s=src[:start]+'__device__ unsigned probeStep=0;\n'+src[start:i]+r"""
    if(blockIdx.x || threadIdx.x) return;
    unsigned step=probeStep++;
    printf("C %u %u\n",step,tNumContacts);
    if(tNumContacts>8) { printf("INVALID count\n"); return; }
    unsigned used=0;
    for(unsigned slot=0;slot<tNumContacts;slot++)
    {
        unsigned best=0xffffffffu,workIndex=0xffffffffu,query=0;
        for(unsigned k=0;k<tNumContacts;k++)
        {
            if(used&(1u<<k)) continue;
            const unsigned id=PxU32(contactInfos[k].pairInd0);
            const unsigned body=PxGetSoftBodyId(id);
            if(body>=2 || PxGetSoftBodyElementIndex(id)) { printf("INVALID tetrahedron\n"); return; }
            const uint4 ids=softbodies[body].mSimTetIndices[PxGetSoftBodyElementIndex(id)];
            const float4 w=constraints[0].barycentric0[k];
            if(fmaxf(fmaxf(w.x,w.y),fmaxf(w.z,w.w))<.999f)
            {
                printf("INVALID body %u bary %g %g %g %g\n",body,w.x,w.y,w.z,w.w);
                return;
            }
            unsigned v=w.x>.5f?ids.x:w.y>.5f?ids.y:w.z>.5f?ids.z:ids.w;
            const unsigned key=KEY;
            if(key<best){best=key;workIndex=k;query=4*body+v;}
        }
        if(workIndex==0xffffffffu) { printf("INVALID index\n"); return; }
        used|=1u<<workIndex;
        const unsigned threadIndexInWarp=workIndex&31;
        const float oldX=softbodies[0].mSimDelta[0].x;
        """.replace('KEY', 'body*4+(3-v)' if descending else 'body*4+v')+src[j:]
    key='appliedForces[workIndex] = appliedForce;'
    anchor=s.index(key,i)+len(key)
    s=s[:anchor]+r"""
        printf("T %u %u %u %u %.9g %.9g %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x %08x\n",
               step,slot,query,workIndex,oldX,softbodies[0].mSimDelta[0].x,
               __float_as_uint(deltaF),__float_as_uint(deltaFr),__float_as_uint(velMultiplier),
               __float_as_uint(normal_pen.x),__float_as_uint(normal_pen.y),__float_as_uint(normal_pen.z),__float_as_uint(normal_pen.w),
               __float_as_uint(barycentric0.x),__float_as_uint(barycentric0.y),__float_as_uint(barycentric0.z),__float_as_uint(barycentric0.w),
               __float_as_uint(barycentric1.x),__float_as_uint(barycentric1.y),__float_as_uint(barycentric1.z),__float_as_uint(barycentric1.w));
    }
    for(unsigned q=0;q<8;++q)
    {
        const float4 a=softbodies[q/4].mSimDelta[q%4];
        const float4 x=softbodies[q/4].mSimPosition_InvMass[q%4];
        const float4 v=softbodies[q/4].mSimVelocity_InvMass[q%4];
        const float4 d=softbodies[q/4].mSimDeltaPos[q%4];
        printf("P %u %u %08x %08x %08x %08x %08x %08x %08x %08x %08x\n", step,q,
               __float_as_uint(x.x),__float_as_uint(x.y),__float_as_uint(x.z),
               __float_as_uint(v.x),__float_as_uint(v.y),__float_as_uint(v.z),
               __float_as_uint(d.x),__float_as_uint(d.y),__float_as_uint(d.z));
        printf("D %u %u %08x %08x %08x %08x\n", step,q,
               __float_as_uint(a.x),__float_as_uint(a.y),__float_as_uint(a.z),__float_as_uint(a.w));
 """+s[anchor:]
    return s


def vulkan_control(text, descending):
    # The compact Vulkan contact carries this same global vertex index.
    at='    uint raw=1+3*v;'
    code="""
    if(p.stage==1 && p.slots!=0)
    {
        if(v!=0) return;
        uint count=contacts[0].y;
        if(contacts[0].x!=0 || p.n!=8 || p.m!=8 || count>8 || count>slots){fail(0x200000);return;}
        uint used=0;
        [loop] for(uint j=0;j<count;++j)
        {
            uint best=0xffffffffu,index=0xffffffffu;
            [loop] for(uint k=0;k<count;++k)
            {
                if((used&(1u<<k))!=0) continue;
                uint vertex=contacts[1+3*k].z;
                if(vertex>=8){fail(0x200000);return;}
                uint rank=KEY;
                if(rank<best){index=k;best=rank;}
            }
            if(index==0xffffffffu){fail(0x200000);return;}
            used|=1u<<index;
            solve(1+3*index,1+3*slots+4*index);
        }
        return;
    }
"""
    if text.count(at) != 1:
        raise ValueError('Unexpected Vulkan kernel')
    key = 'vertex^3u' if descending else 'vertex'
    return text.replace(at,code.replace('KEY',key)+at)


def build_vulkan(build, folder, descending):
    u = unit(build, 'VolumeResponse.cpp')
    source = Path(u['file']).parent
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    shader = 'VolumeResponse.slang'
    text = vulkan_control((source / shader).read_text(encoding='utf8'), descending)
    (folder / shader).write_text(text, encoding='utf8')
    def run(cmd):
        subprocess.run(cmd, cwd=folder, check=True)
    run(['slangc', shader, '-I', source, '-entry', 'main', '-stage', 'compute',
         '-target', 'spirv', '-profile', 'spirv_1_5', '-emit-spirv-via-glsl',
         '-capability', 'GLSL_400+GL_ARB_gpu_shader5', '-fp-mode', 'precise', '-o', 'VolumeResponse.spv'])
    run(['spirv-val', '--target-env', 'vulkan1.2', 'VolumeResponse.spv'])
    run(['cmake', '-DINPUT=VolumeResponse.spv', '-DOUTPUT=VolumeResponse.inl', '-P', source / 'Embed.cmake'])
    shutil.copy2(u['file'], folder)
    flags = split(u['command'])
    flags = flags[:next(i for i, x in enumerate(flags) if x.startswith('/Fo'))]
    run([flags[0], '/I'+str(folder), *flags[1:], '/c', '/I'+str(source), '/Foprobe.obj', 'VolumeResponse.cpp'])
    ninja = (build / 'build.ninja').read_text(encoding='utf8')
    link, = (b for b in ninja.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysX_release ' in b)
    objects = link.split(': CXX_SHARED_LIBRARY_LINKER__PhysX_release ')[1].splitlines()[0].split(' |')[0].split()
    old, = (p for p in objects if Path(p).name == 'VolumeResponse.cpp.obj')
    objects[objects.index(old)] = str(folder / 'probe.obj')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', link).group(1)
    rsp = folder / 'link.rsp'
    rsp.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/DLL', '/incremental:no', '/OPT:REF',
                    '/OUT:'+str(folder / binary.name), '/IMPLIB:'+str(folder / 'probe.lib'),
                    '@'+str(rsp)], cwd=build, check=True)

def build_variant(build, folder, cuda, descending, arch):
    folder.mkdir()
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent, folder)
    u = unit(build, 'softBody.cu' if cuda else 'VolumeResponse.cpp')
    source = Path(u['file'])
    sdk = next(p for p in source.parents if (p / 'include/PxPhysicsAPI.h').is_file())
    if cuda:
        text = cuda_control(source.read_text(encoding='utf8'), descending)
        build_gpu_probe(build, folder, u, text, arch)
        shutil.copy2(binary, folder)
        opts = ['/DTEST_CUDA']
    else:
        build_vulkan(build, folder, descending)
        vk = Path(os.environ['VULKAN_SDK'])
        opts = ['/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1', '/I'+str(vk / 'Include'),
                vk / 'Lib/vulkan-1.lib']
    client = Path(__file__).resolve().with_suffix('.cpp')
    subprocess.run(['cl', '/nologo', '/std:c++17', '/EHsc', '/MD', '/O2', '/W4', '/WX', '/wd4505',
                    '/DNDEBUG', '/I'+str(HERE), '/I'+str(sdk / 'include'), *opts, client, '/Feclient.exe',
                    '/link', '/LIBPATH:'+str(binary.parent), 'PhysX_64.lib', 'PhysXCommon_64.lib',
                    'PhysXCooking_64.lib', 'PhysXFoundation_64.lib', 'PhysXExtensions_static_64.lib'],
                   cwd=folder, check=True)


def run(folder, mode, device):
    cmd = [folder / 'client.exe', 'output.bin', str(mode)]
    if device is not None:
        cmd.extend(['--device', str(device)])
    log = folder / 'run.log'
    with log.open('xb') as f:
        subprocess.run(cmd, cwd=folder, env=dict(os.environ, VK_LAYER_VALIDATE_SYNC='1'),
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    text = log.read_text(encoding='utf8', errors='replace')
    if any(marker in text for marker in ('INVALID ', 'VUID-', 'Validation Error', 'SYNC-HAZARD')):
        raise ValueError(f'Check {log}')
    return load(folder / 'output.bin', 1)


def load(path, modes):
    a = array('f', path.read_bytes())
    if len(a) != WORDS*modes or not all(map(math.isfinite, a)):
        raise ValueError(path)
    return a


def diff(x, y):
    e = [abs(a-b) for a,b in zip(x,y)]

    def first(limit):
        i = next((i for i,v in enumerate(e) if v > limit), None)
        return [i//144, (i//72)%2, i%72, x[i], y[i]] if i is not None else None

    return dict(bitwise=x.tobytes() == y.tobytes(), unequal=sum(v != 0 for v in e),
                over=sum(v > 1e-5 for v in e), peak=max(e), first=first(0), first_over=first(1e-5))


def trace(folder):
    terms, deltas, counts, prior = {}, {}, {}, {}
    for line in (folder / 'run.log').read_text(encoding='utf8', errors='replace').splitlines():
        f = line.split()
        if not f or f[0] not in ('C', 'T', 'D', 'P'):
            continue
        step = int(f[1])
        if f[0] == 'C':
            counts[step] = int(f[2])
        elif f[0] == 'T':
            key = (step, int(f[3]))
            if len(f) != 22 or key in terms:
                raise ValueError(f'Invalid contact {line}')
            terms[key] = f[7:]
        elif f[0] == 'P':
            if len(f) != 12:
                raise ValueError(f'Invalid state {line}')
            prior[step, int(f[2])] = f[3:]
        else:
            if len(f) != 7:
                raise ValueError(f'Invalid delta {line}')
            deltas[step, int(f[2])] = f[3:]
    if sorted(counts) != list(range(384)) or len(terms) != sum(counts.values()) or len(deltas) != 384*8:
        raise ValueError(f'Incomplete capture in {folder}')
    if prior.keys() != deltas.keys():
        raise ValueError(f'Missing input states in {folder}')
    return terms, deltas, counts, prior


def compare_steps(a,b):
    def first(x,y):
        for k in sorted(x.keys() | y.keys()):
            if x.get(k) != y.get(k):
                return [*k, x.get(k), y.get(k)]
        return None

    return dict(first_term=first(a[0], b[0]), first_delta=first(a[1], b[1]),
                first_state=first(a[3], b[3]), counts_equal=a[2] == b[2], counts=[a[2][12*f] for f in range(32)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('cuda', 'vulkan', 'refs', 'output'):
        p.add_argument(name, type=Path)
    p.add_argument('--arch', type=int)
    p.add_argument('--mode', type=int, choices=(77,93), default=93)
    p.add_argument('--device', type=int)
    args = p.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    data = {}
    for label, suffix in [('tetpair',''), ('tetrepeat','-repeat')]:
        a = load(args.refs / f'volume-tet-pair{suffix}-v1.ref', 128)
        data[label] = a[args.mode*WORDS:(args.mode+1)*WORDS]
    results = dict(mode=args.mode, raw=diff(data['tetpair'], data['tetrepeat']))
    traces = []
    for order in ('ascending', 'descending'):
        for name, build in [('cuda', args.cuda), ('vulkan', args.vulkan)]:
            label = f'{order}-{name}'
            folder = dest / label
            build_variant(build.resolve(), folder, name=='cuda', order=='descending', args.arch)
            data[label] = run(folder, args.mode, args.device if name=='vulkan' else None)
            results[label] = {raw: diff(data[raw], data[label]) for raw in ('tetpair','tetrepeat')}
            if name == 'cuda':
                traces.append(trace(folder))
        results[order] = diff(data[order+'-cuda'], data[order+'-vulkan'])
    results['steps'] = compare_steps(*traces)
    results['sha256'] = {label: hashlib.sha256(x.tobytes()).hexdigest() for label,x in data.items()}
    text = json.dumps(results, indent=2)
    (dest / 'summary.json').write_text(text+'\n', encoding='utf8')
    print(text)
    if not all(results[o]['bitwise'] for o in ('ascending', 'descending')):
        raise SystemExit('Same-order CUDA and Vulkan controls differ')


if __name__ == '__main__':
    main()
