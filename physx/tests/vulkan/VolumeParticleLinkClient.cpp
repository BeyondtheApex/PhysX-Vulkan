// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkContactShared.h"
#include "FemParticleLinkShared.h"

namespace {
// Mode bits 1, 2, 4 and 8 select TGS, particle collisions, child contact
// and a prismatic joint. Bit 16 adds a dynamic rigid, 64 a second system
// and 128 moves the dynamic rigid next to the child.
bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    const PxVec3 center((mode&4)?-.75f:.25f,-.1171875f,.25f);
    const PxVec3 location=(mode&128)?PxVec3(.25f,-.1171875f,.0078125f):PxVec3(.625f,-.1171875f,.125f);
    // Only particles are filtered in the two controls.
    return makeVolume(sdk,w,s,0.f) && makeContactTree(sdk,w,mode|2,center,1.f,location);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=contactFilter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.volume || !setup(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    Cloud particles[2];
    const PxU32 systems=(mode&64)?2:1;
    for(PxU32 i=0;i<systems;++i) if(!particles[i].init(sdk,*w.scene,ctx,mode,i)) return false;
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(!simulate(w,ctx,s,trace,frame,mode)) return false;
        w.scene->fetchResultsParticleSystem();
        for(PxU32 i=0;i<systems;++i)
        {
            auto& cloud=particles[i];
            auto& data=cloud.data;
            if(!transfer(ctx,*cloud.buffer,data,false) ||
               !trace.compare(data.position,count,frame,"position") ||
               !trace.compare(data.velocity,count,frame,"velocity")) return false;
            if(!frame)
                std::printf("System %u particle vy %.9g vz %.9g\n",i,data.velocity[0].y,data.velocity[1].z);
        }
    }
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,22,23,70,71,86,87,150,151};
    return sceneTraceMain(argc,argv,"VolumeParticleLink",modes,run);
}
