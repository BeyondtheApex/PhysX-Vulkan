# SPDX-License-Identifier: Apache-2.0
"""Build or compare diagnostic per-frame probes of mixed and dense FEM scenes.

Use fresh process directories. These probes read back state on every step and
must never supply timing data. The unmodified benchmarks remain authoritative.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

PERF = Path(__file__).resolve().parents[2] / 'physx/tests/vulkan/perf'
COMMON = r'''
#include <fstream>
namespace snapshots {
    static_assert(sizeof(float)==4, "Float width");
    static std::ofstream stream;
    template<class T> void xyz(const T& p)
    {
        const float t[]={p.x,p.y,p.z};
        stream.write(reinterpret_cast<const char*>(t),sizeof(t));
    }
    static void vectors(const physx::PxVec4* p, physx::PxU32 n)
    {
        for(physx::PxU32 i=0;i<n;++i) xyz(p[i]);
    }
}
'''
MIXED = r'''
        if(!w.transferFem(ctx,false) || !IO<size>::transfer(ctx,*w.buffer,data,false) ||
           w.buffer->getNbActiveParticles()!=size) return false;
        for(PxU32 j=0;j<size;++j) if(data.phase[j]!=phase || data.position[j].w!=1) return false;
        const auto ball=w.ball->getGlobalPose();
        if(!ball.isValid()) return false;
        snapshots::xyz(ball.p);
        snapshots::xyz(ball.q);
        snapshots::stream.write(reinterpret_cast<const char*>(&ball.q.w),sizeof(float));
        snapshots::xyz(w.ball->getLinearVelocity());
        snapshots::xyz(w.ball->getAngularVelocity());
        snapshots::vectors(w.tet,8);
        snapshots::vectors(w.sheet,2*w.n);
        snapshots::vectors(data.position,size);
        snapshots::vectors(data.velocity,size);
        if(!snapshots::stream.good()) return false;
'''
SOLID = r'''
        if(!solid) return false;
        for(auto& probe:actors)
        {
            if(!probe.read(729)) return false;
            snapshots::vectors(probe.p,729);
            snapshots::vectors(probe.v,729);
        }
        if(!snapshots::stream.good()) return false;
'''


def require(valid, message):
    if not valid:
        raise ValueError(message)


def replace(source, old, new):
    require(source.count(old) == 1, 'unexpected source at '+old)
    return source.replace(old, new)


def build(args):
    out = args.out.resolve()
    sdk = args.sdk.resolve() if args.sdk else PERF.parents[2]
    libdir = (args.build/'lib/bin/win.x86_64.vc143.md/release').resolve()
    require(not args.cuda or args.sdk, 'pass the original --sdk physx path for CUDA')
    out.mkdir(parents=True)
    flags = ['/DTEST_CUDA'] if args.cuda else [
        '/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1',
        '/I'+os.environ['VULKAN_SDK']+'/Include', os.environ['VULKAN_SDK']+'/Lib/vulkan-1.lib']
    for name, code in [('MixedBench', MIXED), ('FemBench', SOLID)]:
        s = (PERF/(name+'.cpp')).read_text('utf-8')
        s = replace(s, '#include "Bench.h"', '#include "Bench.h"\n'+COMMON)
        s = replace(s, '    bench::Timer timer(o);',
                    '    snapshots::stream.open("frame-trace.bin",std::ios::out|std::ios::binary);\n'
                    '    if(!snapshots::stream.good()) return false;\n    bench::Timer timer(o);')
        s = replace(s, '        timer.end();', '        timer.end();\n'+code)
        s = replace(s, '    PX_RELEASE(cpu);',
                    '    snapshots::stream.close();\n    ok=ok && snapshots::stream.good();\n    PX_RELEASE(cpu);')
        source = out/(name+'.cpp')
        source.write_bytes(s.encode('utf-8'))
        subprocess.run(['cl.exe', '/nologo', '/utf-8', '/EHsc', '/MD', '/O2', '/std:c++17',
                        '/W4', '/WX', '/DNDEBUG', '/I'+str(sdk/'include'), '/I'+str(PERF.parent),
                        '/I'+str(PERF), *flags, source.name, '/Fe'+name+'.exe', '/link',
                        '/LIBPATH:'+str(libdir), 'PhysX_64.lib', 'PhysXFoundation_64.lib',
                        'PhysXCommon_64.lib', 'PhysXCooking_64.lib', 'PhysXExtensions_static_64.lib'],
                       cwd=out, check=True)


def layout(scene, count):
    if scene == 'solid':
        return [(f'solid{i}.'+kind, 729*3) for i in range(count) for kind in ('p', 'v')]
    return [('ball.p', 3), ('ball.q', 4), ('ball.v', 3), ('ball.omega', 3),
            ('volume.p', 12), ('volume.v', 12), ('sheet.p', 81*3), ('sheet.v', 81*3),
            ('particles.p', count*3), ('particles.v', count*3)]


def compare(scene, count, frames, left, right):
    require(count > 0 and frames > 0, 'expected positive size')
    shape = layout(scene, count)
    row = struct.Struct('<%df' % sum(n for _, n in shape))
    a, b = left.read_bytes(), right.read_bytes()
    require(len(a) == len(b) == frames*row.size, 'unexpected length')
    report = dict(left=hashlib.sha256(a).hexdigest(), right=hashlib.sha256(b).hexdigest(),
                  frames=frames, scene=scene, count=count, values=len(a)//4,
                  first=None, peak=None, by_field={})
    for f in range(frames):
        l, r = row.unpack_from(a, f*row.size), row.unpack_from(b, f*row.size)
        require(all(map(math.isfinite, l)) and all(map(math.isfinite, r)), 'nonfinite')
        begin = 0
        for name, length in shape:
            end = begin+length
            x, y = l[begin:end], r[begin:end]
            begin = end
            if x == y:
                continue
            delta = [abs(u-v) for u, v in zip(x, y)]
            target = report['by_field'].setdefault(name, dict(first=None, peak=None))
            for key in ('first', 'peak'):
                if key == 'first' and target['first']:
                    continue
                i = next(j for j, d in enumerate(delta) if d) if key == 'first' else delta.index(max(delta))
                sample = dict(frame=f, field=name, index=i, left=x[i], right=y[i], abs=delta[i])
                for ref in (report, target):
                    if not ref[key] or (key == 'peak' and sample['abs'] > ref[key]['abs']):
                        ref[key] = sample
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    make = commands.add_parser('build')
    make.add_argument('--out', type=Path, required=True)
    make.add_argument('--build', type=Path, required=True)
    make.add_argument('--cuda', action='store_true')
    make.add_argument('--sdk', type=Path)
    diff = commands.add_parser('compare')
    diff.add_argument('scene', choices=('solid', 'mixed'))
    diff.add_argument('count', type=int)
    diff.add_argument('frames', type=int)
    diff.add_argument('left', type=Path)
    diff.add_argument('right', type=Path)
    args = parser.parse_args()
    if args.command == 'build':
        build(args)
        return 0
    results = compare(args.scene, args.count, args.frames, args.left, args.right)
    print(json.dumps(results, indent=2, allow_nan=False))
    return 2 if results['left'] != results['right'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
