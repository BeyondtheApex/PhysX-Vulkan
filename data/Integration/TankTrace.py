# SPDX-License-Identifier: Apache-2.0
"""Build an observation-only dam-break client. No timing taken from this executable."""
import argparse
from pathlib import Path
import os
import subprocess

PERF = Path(__file__).resolve().parents[2]/'physx/tests/vulkan/perf'

INTRO = r'''
        if(!o.diag && !o.check) return false;
        const char* mode=std::getenv("TANK_TRACE_MODE");
        if(!mode || (std::strcmp(mode,"capture") && std::strcmp(mode,"compare"))) return false;
        const bool compare=std::strcmp(mode,"compare")==0;
        std::unique_ptr<Particles> prior(new(std::nothrow) Particles);
        static_assert(sizeof(Particles)==36ull*count,"Unexpected particle host layout");
        FILE* fp=nullptr;
        if(!prior || fopen_s(&fp,"tank.bin",compare?"rb":"wbx"))return false;
        std::unique_ptr<FILE,decltype(&std::fclose)> file(fp,&std::fclose);
        bool reported=false;
        unsigned everOutside=0;
        constexpr unsigned missing=0xffffffffu;
        unsigned monitored=missing;
'''
BODY = r'''
            if(!IO<count>::transfer(context,*user,*data,false) || user->getNbActiveParticles()!=count) return false;
            bool same=true;
            if(compare)
            {
                if(std::fread(prior.get(),sizeof(Particles),1,fp)!=1)return false;
                same=std::memcmp(data.get(),prior.get(),sizeof(Particles))==0;
                if(!same && !reported)
                {
                    reported=true;
                    auto* a=reinterpret_cast<const unsigned char*>(prior.get());
                    auto* b=reinterpret_cast<const unsigned char*>(data.get());
                    size_t word=0;
                    while(word<sizeof(Particles)/4 && !std::memcmp(a+word*4,b+word*4,4))++word;
                    unsigned original=0,actual=0;
                    std::memcpy(&original,a+word*4,4);
                    std::memcpy(&actual,b+word*4,4);
                    std::printf("FIRST frame=%u word=%llu control=%08x actual=%08x\n",
                        frame,static_cast<unsigned long long>(word),original,actual);
                }
            }
            else if(std::fwrite(data.get(),sizeof(Particles),1,fp)!=1)return false;
            float low=PX_MAX_F32,fast=0.f;
            unsigned bad=0,lowId=0;
            for(PxU32 j=0;j<count;++j)
            {
                const auto p=data->position[j],v=data->velocity[j];
                if(!p.isFinite() || !v.isFinite() || p.w!=1 || data->phase[j]!=phase) return false;
                if(p.y<low){low=p.y;lowId=j;}
                fast=PxMax(fast,v.getXYZ().magnitudeSquared());
                if(p.y<0 || PxAbs(p.x)>x || PxAbs(p.z)>z)
                {
                    ++bad;
                    if(monitored==missing) monitored=j;
                }
            }
            if(bad)++everOutside;
            if(!PxIsFinite(fast))return false;
            const unsigned id=monitored==missing?lowId:monitored;
            const auto sample=data->position[id],vel=data->velocity[id];
            std::printf("TANK frame=%u same=%u outside=%u minY=%.9g maxSpeed=%.9g id=%u "
                        "x=%.9g y=%.9g z=%.9g vy=%.9g\n",
                        frame,unsigned(same),bad,low,PxSqrt(fast),id,sample.x,sample.y,sample.z,vel.y);
'''
END = r'''
        if(compare && (std::fgetc(fp)!=EOF || std::ferror(fp)))return false;
        if(std::fclose(file.release())!=0)return false;
        std::printf("TANK_END frames_with_outside=%u changed=%u\n",everOutside,unsigned(reported));
'''


def build():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build', type=Path, required=True, help='Vulkan or stock build with lib/bin')
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--sdk', type=Path, help='stock physx/ for a CUDA build')
    p.add_argument('--boundary', action='store_true', help='also include the dedicated particle capacity cases')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.cuda and not args.sdk:
        p.error('a stock build needs matching --sdk headers')
    out = args.out.resolve()
    out.mkdir(parents=True)
    src = PERF/'FluidBench.cpp'
    if args.boundary:
        src = out/'FluidBench.cpp'
        src.write_bytes((PERF/'FluidBench.cpp').read_bytes())
        subprocess.run(['git', 'apply', '--no-index', '-p5', PERF/'boundary/FluidBoundary.patch'],
                       cwd=out, check=True)
    s = src.read_text('utf-8')
    if args.boundary:
        # Exercise a full, single-particle allocation as well as short
        # non-multiple-of-four live ranges with one spare particle.
        anchor = '    case 30: trial=run<30>; break;'
        if s.count(anchor) != 1 or s.count('count+1,') != 2:
            raise ValueError('changed particle allocation or trial list')
        extra = ''.join(f'    case {n}: trial=run<{n}>; break;\n' for n in [1, 2, 3, 32])
        # Keep the client's view-size check equal to the *allocated*
        # count, including the no-spare case. No change to other inputs.
        slots = 'count+(count == 1 ? 0 : 1)'
        s = s.replace(anchor, extra+anchor).replace('count+1,', slots+',')
        io = (PERF.parent/'InstalledClient/ParticleIO.h').read_text('utf-8')
        if io.count('count+1') != 1 or s.count('#include "InstalledClient/ParticleIO.h"') != 1:
            raise ValueError('changed client buffer requirements')
        (out/'TankIO.h').write_bytes(io.replace('count+1', slots).encode('utf-8'))
        s = s.replace('#include "InstalledClient/ParticleIO.h"', '#include "TankIO.h"')
    for old, new in [
        ('#include <atomic>', '#include <atomic>\n#include <cstdlib>'),
        ('        bench::Timer timer(o);', INTRO+'\n        bench::Timer timer(o);'),
        ('            timer.end();', '            timer.end();\n'+BODY),
        ('        timer.report(context,o);', END+'\n        timer.report(context,o);')]:
        if s.count(old) != 1:
            raise ValueError('changed client at '+old)
        s = s.replace(old, new)
    (out/'Tank.cpp').write_bytes(s.encode('utf8'))
    sdk = (args.sdk or PERF.parents[2]).resolve()
    binpath = (args.build/'lib/bin/win.x86_64.vc143.md/release').resolve()
    flags = ['/DTEST_CUDA'] if args.cuda else [
        '/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1',
        '/I'+os.environ['VULKAN_SDK']+'/Include', os.environ['VULKAN_SDK']+'/Lib/vulkan-1.lib']
    subprocess.run(['cl.exe', '/nologo', '/utf-8', '/EHsc', '/MD', '/O2', '/std:c++17', '/W4', '/WX',
                    '/DNDEBUG', '/D_CRT_SECURE_NO_WARNINGS', '/I'+str(sdk/'include'), '/I'+str(PERF.parent),
                    '/I'+str(PERF), *flags, 'Tank.cpp', '/FeTank.exe', '/link', '/LIBPATH:'+str(binpath),
                    'PhysX_64.lib', 'PhysXFoundation_64.lib', 'PhysXCommon_64.lib', 'PhysXCooking_64.lib',
                    'PhysXExtensions_static_64.lib'], cwd=out, check=True)


if __name__ == '__main__':
    build()
