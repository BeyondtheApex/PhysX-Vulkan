// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkShared.h"

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eSUPPRESS;
}

bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    if(!makeVolume(sdk,w,s,0.f)) return false;
    return makeAttachmentTree(sdk,w,mode);
}

PxDeformableAttachment* attach(PxPhysics& sdk,World& w,PxRigidActor* actor,bool tetra,bool reverse,PxU32 vertex)
{
    const PxU32 a=reverse?1u:0u,b=1-a;
    const PxVec4 weights(.25f,.25f,.25f,.25f);
    const PxVec3 point=tetra?weights.getXYZ():vertex?PxVec3(1,0,0):PxVec3(PxZero);
    const PxVec4 local(actor->getGlobalPose().transformInv(point),0);
    PxDeformableAttachmentData d;
    d.actor[a]=w.volume;
    d.actor[b]=actor;
    d.type[a]=tetra?PxDeformableAttachmentTargetType::eTETRAHEDRON:PxDeformableAttachmentTargetType::eVERTEX;
    d.type[b]=PxDeformableAttachmentTargetType::eRIGID;
    d.indices[a]={&vertex,4,1};
    if(tetra) d.coords[a]={&weights,16,1};
    d.coords[b]={&local,16,1};
    return sdk.createDeformableAttachment(d);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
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
    return exerciseAnchors(sdk,w,w.volume,mode,attach,[&](PxU32 frame){
        return simulate(w,ctx,s,trace,frame,mode);
    });
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,30,31,46,47};
    return sceneTraceMain(argc,argv,"VolumeLink",modes,run);
}
