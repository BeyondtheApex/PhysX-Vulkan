# SPDX-License-Identifier: Apache-2.0
"""Create local copies in an empty build folder. Never touch PhysX inputs."""
from pathlib import Path
import sys,hashlib,json
out=Path(sys.argv[1]).resolve()
src=Path(sys.argv[2]).resolve()
digests={}
def read(name):
    p=src/name
    digests[name]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p.read_text(encoding='utf-8-sig')
def emit(file,s): (out/file).write_text(s,encoding='utf-8')
def one(s,old,new):
    if s.count(old)!=1: raise RuntimeError(old)
    return s.replace(old,new)
hdr=read("SceneTrace.h")
hdr=one(hdr,"struct Trace\n",'''static bool zeroCurl=false;
float curl(float strength){return zeroCurl?0.f:strength;}
struct Trace
''')
hdr=one(hdr,'samples+=4*n;\n#ifdef TEST_CUDA','samples+=4*n;\n#if 1 // Capture Vulkan observations without consuming a reference')
hdr=one(hdr,'const char* openMode="rb";','const char* openMode="wbx";')
hdr=one(hdr,'for(PxU32 mode:modes)','for(PxU32 off=0;off<2;++off) for(PxU32 mode:modes)')
hdr=one(hdr,'Trace trace{total.file};','''zeroCurl=off!=0;
        Trace trace{total.file};
        long start=std::ftell(total.file);''')
hdr=one(hdr,'std::printf("Mode %u','''long stop=std::ftell(total.file);
        if(start<0 || stop<=start || start%4 || stop%4)ok=false;
        else if(!trace.samples)trace.samples=PxU32((stop-start)/4);
        std::printf("RECORD mode=%u zero=%u begin=%ld end=%ld ok=%u\\n",mode,off,start,stop,unsigned(ok));
        std::printf("Mode %u''')
hdr=one(hdr,'if(ok && (std::fgetc(total.file)!=EOF || std::ferror(total.file))) ok=false;','if(ok && std::ferror(total.file)) ok=false;')
hdr=hdr.replace('%u components, %u outliers, peak %.9g, %u bit differences','%u recorded words, %u capture errors, %.9g reserved, %u reserved')
emit("SceneTrace.h",hdr)
def modes(s,values):
    start=s.index('const PxU32 modes[]=')
    end=s.index('return sceneTraceMain',start)
    return s[:start]+'const PxU32 modes[]={\n        '+',\n        '.join(a+extra for a in values for extra in ('','|Temporal'))+'\n    };\n    '+s[end:]
cb=read("ParticleCallbackClient.cpp")
cb=one(cb,'.2f,.125f,0,.25f,0,.125f','.2f,.125f,0,.25f,curl(2.f),.125f')
cb=one(cb,'.25f,.25f,0,.125f,0,0,.125f','.25f,.25f,0,.125f,curl(1.f),0,.125f')
emit('Callback.cpp',modes(cb,['Write','Write|Phase|Reorder','Write|Toggle','Migrate|Write|Phase']))
ph=read("ParticlePhaseClient.cpp")
ph=one(ph,'phase[(i+f/2)%3]','phase[f==4 ? 0 : (i+f/2)%3]')
ph=one(ph,'.25f,.125f,0,.25f,.125f,.25f','.25f,.125f,0,.25f,curl(2.f),.25f')
ph=one(ph,'.375f,.25f,0,.5f,0,0','.375f,.25f,0,.5f,curl(1.f),0')
ph=one(ph,'.125f,0,0,.125f,.25f,.125f','.125f,0,0,.125f,curl(3.f),.125f')
ph=one(ph,'NoCurl=2097152','NoCurl=2097152,FlagsOnly=4194304')
ph=one(ph,'b.data.phase[i]=phase[f==4 ? 0 : (i+f/2)%3];','''b.data.phase[i]=
                (mode&FlagsOnly)? (phase[0]^((f!=4 && (i%2))?PxU32(PxParticlePhaseFlag::eParticlePhaseSelfCollide):0u))
                                : phase[f==4 ? 0 : (i+f/2)%3];''')
ph=modes(ph,['SharedPhase|Fluid|ChangePhase|FlagsOnly','SharedPhase|Fluid|ChangePhase','SharedPhase|Fluid|ChangePhase|Resize|Toggle','SharedPhase|Mix|ChangePhase','Interleave|Mix|Toggle','TwoSystems|Fluid|Interleave|EditMaterial', 'SharedPhase|Fluid|Rebind|Resize'])
emit("Phase.cpp",ph)
emit("PhaseLocal.cpp",one(ph,"constexpr PxU32 count=4;","constexpr PxU32 count=10;"))
df=read('InstalledClient/ParticleDiffuse.h')
df=one(df,'.2f,0,0,.1f,0,0,0,0,0','.2f,0,0,.1f,curl(2.f),0,0,0,0')
df=one(df,'if(!dense) flags|=', 'flags|=')
a=df.index('            // Two groups')
b=df.index('            data.phase[i]',a)
df=df[:a]+'''            // Neighbouring self-colliding particles, nonuniform velocity.
            data.position[i]=PxVec4(.09375f*(i%4),.09375f*((i/4)%4),.09375f*(i/16),1.f);
            data.velocity[i]=PxVec4(2.f+.04f*(i%4),.0625f*(i%3),.03125f*(i%5),0.f);
'''+df[b:]
df=one(df,'params.threshold=.001f;', 'params.threshold=1.e-8f;')
df=one(df,'params.pressureWeight=dense?1.f:0.f;', 'params.pressureWeight=0.f;')
df=one(df,'params.kineticEnergyWeight=dense?0.f:.01f;', 'params.kineticEnergyWeight=.01f;')
df=one(df,'for(PxU32 i=0;i<live;++i) if(!pos', '''for(PxU32 i=0;i<32;++i) if(!data.position[i].isFinite() || !data.velocity[i].isFinite()) return false;
            for(PxU32 i=0;i<live;++i) if(!pos''')
emit('Emitting.h',df)
emit('Diffuse.cpp','''// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#include <PxVulkanParticleBuffer.h>
#include <algorithm>
namespace {
constexpr PxU32 count=32;
#include "InstalledClient/ParticleIO.h"
#include "Emitting.h"
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace){
   return runDiffuse(sdk,ctx,cpu,(mode&1)!=0,trace.file,1+int(mode>>1));
}
}
int main(int argc,char** argv){
  const PxU32 modes[]={0u,1u,2u,3u};
  return sceneTraceMain(argc,argv,"Diffuse",modes,run);
}
''')
emit('inputs.json',json.dumps(digests,indent=2))
