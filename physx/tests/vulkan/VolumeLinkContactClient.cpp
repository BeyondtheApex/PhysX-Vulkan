// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkContactShared.h"

#ifdef TEST_SDK_BROAD_PHASE
#include "SdkBroadPhaseCases.h"
#endif

namespace {
#ifdef TEST_SDK_BROAD_PHASE
// Keep the raw trace unchanged. Check the downloaded collision vertices
// independently, since identical solver states can have different reports.
struct BoundsAudit
{
    PxU32 raw=0,inflated=0,expanded=0,both=0;
    float maxGap=0,offset=0;
    bool sample(const World& w,const Snapshot& s,PxU32 frame)
    {
        const auto b=w.volume->getWorldBounds(1.f);
        const auto d=w.volume->getWorldBounds();
        offset=w.shape->getContactOffset();
        if(!b.isValid() || !d.isValid() || !PxIsFinite(offset) || offset<0) return false;
        PxBounds3 actual=PxBounds3::empty();
        for(PxU32 i=0;i<4;++i) actual.include(s.volume[i+8].getXYZ());
        auto gap=[&](const PxBounds3& box) {
            float distance=-PX_MAX_F32;
            for(PxU32 k=0;k<3;++k)
                distance=PxMax(distance,PxMax(box.minimum[k]-actual.minimum[k],actual.maximum[k]-box.maximum[k]));
            return distance;
        };
        const float r=gap(b),f=gap(d);
        if(!frame || frame==15)
            std::printf("Frame %u collision ymax %.9g report %.9g default %.9g gaps %.9g %.9g\n",
                        frame,actual.maximum.y,b.maximum.y,d.maximum.y,r,f);
        raw+=r>0;
        inflated+=f>0;
        expanded+=r>offset;
        both+=f>offset;
        maxGap=PxMax(maxGap,r);
        return true;
    }
    void report() const
    {
        std::printf("Bounds outside frames raw %u default %u raw+offset %u default+offset %u max gap %.9g offset %.9g\n",
                    raw,inflated,expanded,both,maxGap,offset);
    }
};
#endif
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
#ifdef TEST_SDK_BROAD_PHASE
    const PxU32 scenario=mode;
    desc.broadPhaseType=sdkBroadPhase::type(scenario);
    mode=(scenario&1)|278; // Link and rigid contact with the deformable body.
#endif
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
#ifdef TEST_SDK_BROAD_PHASE
    if(!sdkBroadPhase::prepare(w.scene,scenario)) return false;
    BoundsAudit audit;
#endif
    Snapshot s;
    if(!w.scene || !w.volume || !setupContacts(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(!simulate(w,ctx,s,trace,frame,mode)) return false;
#ifdef TEST_SDK_BROAD_PHASE
        if(!audit.sample(w,s,frame)) return false;
#endif
    }
#ifdef TEST_SDK_BROAD_PHASE
    audit.report();
#endif
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_SDK_BROAD_PHASE
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9};
    return sceneTraceMain(argc,argv,"Volume SDK broad phase",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,6,7,14,15,22,23,30,31,38,39,46,47,86,87,134,135,142,143,278,279,518,519,1031,1167};
    return sceneTraceMain(argc,argv,"VolumeLinkContact",modes,run);
#endif
}
