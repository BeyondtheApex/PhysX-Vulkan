# SPDX-License-Identifier: Apache-2.0
"""Compare independent geometry-ordered volume/terrain controls on Windows.

Both builds are private. The Vulkan client also reads the unchanged official
traces and reports their original threshold results. Never install these DLLs.
"""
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

HERE = Path(__file__).resolve().parent
CASES = ('mesh', 'field')
SIZE = 48 * 32 * 72 * 4


def cuda_control(s):
    # Keep the original constraint lane for all loads and stores. Serialize
    # active writers by rank only in these single-block static fixtures.
    a = s.index('static __device__ void solveRigidSoftBodyContact(')
    b = s.index('//solve collision between soft body and primitives based on the sorted contact',a)
    body = s[a:b]
    before = '''\t\tif(workIndex >= tNumContacts)
\t\t\treturn;'''
    if body.count(before) != 1:
        raise ValueError('Unexpected CUDA solve loop')
    body = body.replace(before,r'''
        if(tNumContacts>blockDim.x || tNumContacts>128) { if(!blockIdx.x && !idx) printf("out of diagnostic bounds\n"); return; }
        if(blockIdx.x!=0) return;
        unsigned rank=0;
        if(workIndex<tNumContacts)
        {
            const float4 a0=constraints[workIndex/32].barycentric[workIndex%32];
            const float4 a1=constraints[workIndex/32].normal_errorW[workIndex%32];
            for(unsigned j=0;j<tNumContacts;j++)
            {
                const float4 b0=constraints[j/32].barycentric[j%32];
                const float4 b1=constraints[j/32].normal_errorW[j%32];
                bool first=j<workIndex;
                for(int k=3;k>=0;k--)
                {
                    int x=__float_as_uint((&a1.x)[k])&0x7fffffff, y=__float_as_uint((&b1.x)[k])&0x7fffffff;
                    if(x!=y) first=y<x;
                }
                for(int k=3;k>=0;k--)
                {
                    unsigned x=__float_as_uint((&a0.x)[k]), y=__float_as_uint((&b0.x)[k]);
                    if(x!=y) first=y<x;
                }
                if(first) rank++;
            }
        }
        for(unsigned pass=0;pass<tNumContacts;++pass)
        {
            __syncthreads();
            if(workIndex>=tNumContacts || rank!=pass) continue;
''')
    i = body.rindex('\n\t}')
    body = body[:i]+'\n        }'+body[i:]
    return s[:a] + body + s[b:]


def vulkan_control(s):
    # Use the same keys. A vertex owner reads each contact's contribution
    # in rank order, independent of the device's subgroup width.
    s = s.replace('void solve(uint at)\n{','''groupshared uint sorted[128];
groupshared uint4 vertexIds[128];
groupshared float3 increments[512];
void solve(uint at,uint lane,bool gather)
{''').replace('    for(uint i=0;i<4;++i)\n    {\n        if(masses[i]<=0) continue;', '''#ifndef PX_VOLUME_DYNAMIC
    if(gather)
    {
        vertexIds[lane]=ids;
        for(uint k=0;k<4;++k)
            increments[4*lane+k]=masses[k]>0?shift*(masses[k]*w[k]):float3(0);
        return;
    }
#endif
    for(uint i=0;i<4;++i)
    {
        if(masses[i]<=0) continue;''')
    s = s.replace('    if(live) solve(1+4*i);','''    uint count=min(p.slots,contacts[0].x);
    if(count>128 || p.n>128) { fail(0x400000); return; }
    uint lane=i&127;
    bool gather=p.stage==2 && count<=128 && count>0 && p.n<=128 && i<128;
    if(gather)
    {
        vertexIds[lane]=uint4(0xffffffffu);
        if(live)
        {
            uint4 a0=contacts[2+4*i],a1=contacts[3+4*i]&0x7fffffffu;
            uint rank=0;
            for(uint j=0;j<count;++j)
            {
                uint4 b0=contacts[2+4*j],b1=contacts[3+4*j]&0x7fffffffu;
                bool first=j<i;
                [unroll] for(int k=3;k>=0;--k)
                    if(a1[k]!=b1[k]) first=b1[k]<a1[k];
                [unroll] for(int k=3;k>=0;--k)
                    if(a0[k]!=b0[k]) first=b0[k]<a0[k];
                if(first) ++rank;
            }
            sorted[rank]=i;
        }
    }
    if(live) solve(1+4*i,lane,gather);
    if(gather)
    {
        GroupMemoryBarrierWithGroupSync();
        if(lane<p.n)
        {
            uint dest=1+p.n+lane;
            precise float3 sum=asfloat(work[dest].xyz);
            for(uint s=0;s<count;++s)
            {
                uint j=sorted[s];
                for(uint k=0;k<4;++k)
                    if(vertexIds[j][k]==lane) sum+=increments[4*j+k];
            }
            if(!all(isfinite(sum))) fail(0x400000);
            else work[dest].xyz=asuint(sum);
        }
    }''')
    if s.count('sorted[rank]=i;') != 1 or s.count('increments[4*lane+k]') != 1:
        raise ValueError('Unexpected Vulkan solve loop')
    return s


def unit(build, name):
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    result, = (u for u in units if Path(u['file']).name == name)
    return result


def copy_runtime(binary, folder):
    for name in ('PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(binary / name, folder)


def build_cuda(build, folder, arch):
    u = unit(build, 'softBody.cu')
    text = cuda_control(Path(u['file']).read_text(encoding='utf8'))
    build_gpu_probe(build, folder, u, text, arch)
    binary, = build.glob('lib/bin/*/release/volumepair.exe')
    copy_runtime(binary.parent, folder)
    for src in (binary, binary.parent / 'PhysX_64.dll'):
        shutil.copy2(src, folder)


def build_vulkan(build, folder, transform=vulkan_control, partners=('Mesh', 'Field'), select=None):
    u = unit(build, 'VolumeRigid.cpp')
    source = Path(u['file']).parent
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    copy_runtime(binary.parent, folder)
    shader = 'VolumeSolve.slang'
    text = transform((source / shader).read_text(encoding='utf8'))
    (folder / shader).write_text(text, encoding='utf8')
    def run(cmd):
        subprocess.run(cmd, cwd=folder, check=True)
    run(['slangc', shader, '-I', source, '-entry', 'main', '-stage', 'compute',
         '-target', 'spirv', '-profile', 'spirv_1_5', '-emit-spirv-via-glsl',
         '-capability', 'GLSL_400+GL_ARB_gpu_shader5', '-fp-mode', 'precise', '-o', 'VolumeSolve.spv'])
    run(['spirv-val', '--target-env', 'vulkan1.2', 'VolumeSolve.spv'])
    run(['cmake', '-DINPUT=VolumeSolve.spv', '-DOUTPUT=VolumeSolve.inl', '-P', source / 'Embed.cmake'])
    shutil.copy2(u['file'], folder)
    flags = split(u['command'])
    flags = flags[:next(i for i, x in enumerate(flags) if x.startswith('/Fo'))]
    run([flags[0], '/I'+str(folder), *flags[1:], '/c', '/I'+str(source), '/Foprobe.obj', 'VolumeRigid.cpp'])
    ninja = (build / 'build.ninja').read_text(encoding='utf8')
    link, = (b for b in ninja.split('\n\n') if ': CXX_SHARED_LIBRARY_LINKER__PhysX_release ' in b)
    objects = link.split(': CXX_SHARED_LIBRARY_LINKER__PhysX_release ')[1].splitlines()[0].split(' |')[0].split()
    old, = (p for p in objects if Path(p).name == 'VolumeRigid.cpp.obj')
    objects[objects.index(old)] = str(folder / 'probe.obj')
    libs = re.search(r'(?m)^  LINK_LIBRARIES = (.+)', link).group(1)
    rsp = folder / 'link.rsp'
    rsp.write_text(''.join(f'"{p}"\n' for p in objects) + libs + '\n', encoding='mbcs')
    subprocess.run(['link', '/nologo', '/DLL', '/incremental:no', '/OPT:REF',
                    '/OUT:'+str(folder / binary.name), '/IMPLIB:'+str(folder / 'probe.lib'),
                    '@'+str(rsp)], cwd=build, check=True)

    build_client(build, folder, partners, select)


def build_client(build, folder, partners, select=None):
    binary, = build.glob('lib/bin/*/release/PhysX_64.dll')
    sdk = Path(unit(build, 'VolumeRigid.cpp')['file']).parents[2]

    def run(cmd):
        subprocess.run(cmd, cwd=folder, check=True)

    # Reuse the complete public trajectory checker, including the raw CUDA
    # comparison. Capture the Vulkan words before computing any errors.
    header = 'VolumePartnerRegression.h'
    s = (HERE / header).read_text(encoding='utf8')
    s = s.replace('const char* name=test.flag;', 'const char* name=test.flag;\n'
                  '    std::ofstream dump(std::string(name)+".bin",std::ios::binary);')
    marker = 'if(dynamic) dynamicState(*driver.body,data.data()+72);'
    if s.count(marker) != 1:
        raise ValueError('Unexpected volume capture site')
    s = s.replace(marker, marker+'\n                if((!twin || !i) && !dump.write(reinterpret_cast<const char*>(data.data()),words*4)) return false;')
    if select is not None:
        s = select(s)
    (folder / header).write_text(s, encoding='utf8')
    main = (HERE / 'ParticleRegression.cpp').read_text(encoding='utf8')
    start = main.index('#include "VolumePartnerRegression.h"')
    client = main[:start] + '#include "VolumePartnerRegression.h"\n}\n'
    client += main[main.index('int main('):main.index('    const bool ok=physics && surfaceSharedRigidCapacity')]
    client += "    auto& gpu=static_cast<vk::Context&>(*ctx);\n    const bool ok=physics"
    for partner in partners:
        client += f" &&\n        volumePartners(*physics,gpu,argv[1],VolumePartner::{partner},&trajectoryDifferences)"
    client += """;
    if(physics) physics->release();
    ctx->release();
    foundation->release();
    if(!ok || errors.failed) return 6;
    return trajectoryDifferences?7:0;
}
"""
    (folder / 'client.cpp').write_text(client, encoding='utf8')
    vk = Path(os.environ['VULKAN_SDK'])
    includes = [HERE, sdk / 'include', build / 'vulkan', vk / 'Include']
    includes.extend(sdk / 'source' / p for p in ('vulkan', 'lowlevelaabb/include', 'common/src',
        'geomutils/src', 'geomutils/include', 'geomutils/src/mesh', 'geomutils/src/common', 'common/include'))
    run(['cl', '/nologo', '/O2', '/MD', '/EHsc', '/std:c++17', '/W4', '/WX', '/wd4505',
         '/DNDEBUG', '/DDISABLE_CUDA_PHYSX', '/DPX_PHYSX_CORE_EXPORTS',
         *('/I'+str(d) for d in includes), 'client.cpp', '/link', '/OPT:REF',
         '/LIBPATH:'+str(binary.parent), 'PhysXCooking_64.lib', 'PhysXExtensions_static_64.lib',
         'PhysX_64.lib', 'PhysXCommon_64.lib', 'PhysXFoundation_64.lib', vk / 'Lib/vulkan-1.lib'])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f'Unexpected size of {path}')
    values = array('f', path.read_bytes())
    if not all(map(math.isfinite, values)):
        raise ValueError(f'Nonfinite values in {path}')
    return values


def run(folder, name, cmd):
    log = folder / (name + '.log')
    with log.open('xb') as stream:
        result = subprocess.run(cmd, cwd=folder, stdout=stream, stderr=subprocess.STDOUT)
    text = log.read_bytes()
    if any(marker in text for marker in (b'out of diagnostic bounds', b'VUID-', b'SYNC-HAZARD', b'Validation Error')):
        raise RuntimeError(f'Invalid diagnostic run, see {log}')
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cuda', 'vulkan', 'refs', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--arch', type=int)
    args = parser.parse_args()
    refs = args.refs.resolve(strict=True)
    raw = {n: refs / f'volume-{n}-v1.ref' for n in CASES}
    for f in raw.values():
        read(f)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cuda, vk = root / 'cuda', root / 'vulkan'
    cuda.mkdir()
    vk.mkdir()
    os.environ['VK_LAYER_VALIDATE_SYNC'] = '1'
    build_vulkan(args.vulkan.resolve(strict=True), vk)
    build_cuda(args.cuda.resolve(strict=True), cuda, args.arch)
    report = {'arch': args.arch, 'raw': {n: digest(p) for n,p in raw.items()}, 'trials': []}
    first = {}
    ok = True
    for trial in (1, 2):
        for n in CASES:
            if run(cuda, f'{trial}-{n}', [cuda / 'volumepair.exe', f'{trial}-{n}.bin', '--'+n]):
                raise RuntimeError(f'CUDA control failed for {n}')
        code = run(vk, str(trial), [vk / 'client.exe', refs / 'particles.ref'])
        if code not in (0, 7):
            raise RuntimeError(f'Vulkan capture failed, exit {code}')
        for n in CASES:
            c = cuda / f'{trial}-{n}.bin'
            v = vk / c.name
            (vk / f'{n}.bin').rename(v)
            a, b, baseline = read(c), read(v), read(raw[n])
            hashes = [digest(c), digest(v)]
            row = {'case': n, 'trial': trial, 'cuda': hashes[0], 'vulkan': hashes[1],
                   'ordered_equal': hashes[0] == hashes[1], 'stable': first.setdefault(n, hashes) == hashes,
                   'ordered_peak': max(abs(x-y) for x,y in zip(a,b)), 'raw_exit': code,
                   'raw_over': sum(abs(x-y)>1e-5 for x,y in zip(b,baseline))}
            report['trials'].append(row)
            print(row)
            ok &= row['ordered_equal'] and row['stable']
        (root / 'controls.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if not ok:
        raise SystemExit('Ordered controls differ')


if __name__ == '__main__':
    main()
