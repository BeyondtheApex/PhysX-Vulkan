// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkContactShared.h"

namespace {
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=contactFilter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    if(mode&1024) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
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
    if(!w.scene || !w.volume || !setupContacts(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(!simulate(w,ctx,s,trace,frame,mode)) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,22,23,30,31,38,39,46,47,86,87,134,135,142,143,278,279,518,519,1031,1167};
    return sceneTraceMain(argc,argv,"VolumeLinkContact",modes,run);
}
