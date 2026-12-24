// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeLinkShared.h"
#ifndef TEST_CUDA
#include "PxVulkanDeformableSurface.h"
#endif
#include <atomic>
#pragma warning(push)
#pragma warning(disable:4505)
#include "SurfacePinCases.h"
#pragma warning(pop)

namespace {
struct Events final : PxSimulationEventCallback, PxContactModifyCallback
{
    std::atomic<PxU32> reports{0},touches{0},points{0},changes{0};
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 count) override
    {
        reports+=count;
        for(PxU32 i=0;i<count;i++)
        {
            touches.fetch_or(PxU32(pairs[i].events));
            points+=pairs[i].contactCount;
        }
    }
    void onContactModify(PxContactModifyPair*,PxU32 count) override { changes+=count; }
};
PxFilterFlags shader(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void* input,PxU32 bytes)
{
    if(bytes!=sizeof(PxU32)) return PxFilterFlag::eKILL;
    using F=PxPairFlag;
    const PxPairFlags touch=F::eNOTIFY_TOUCH_FOUND|F::eNOTIFY_TOUCH_PERSISTS|F::eNOTIFY_TOUCH_LOST;
    flags=F::eCONTACT_DEFAULT;
    switch(*static_cast<const PxU32*>(input))
    {
        case 0: break;
        case 1: return PxFilterFlag::eSUPPRESS;
        case 2: return PxFilterFlag::eKILL;
        case 3: flags=F::eDETECT_DISCRETE_CONTACT; break;
        case 4: flags=F::eTRIGGER_DEFAULT; break;
        case 5: flags|=touch; break;
        case 6: flags|=touch|F::eNOTIFY_CONTACT_POINTS; break;
        case 7: flags|=touch|F::ePRE_SOLVER_VELOCITY|F::ePOST_SOLVER_VELOCITY|F::eCONTACT_EVENT_POSE; break;
        case 8: flags|=F::eMODIFY_CONTACTS; break;
        case 9: flags=F::eSOLVE_CONTACT; break;
        case 10: flags=F::eDETECT_CCD_CONTACT; break;
        case 11: flags=PxPairFlags(); break;
    }
    return PxFilterFlag::eDEFAULT;
}
bool transferFem(Context& gpu,World& w,PxDeformableSurface* cloth,Snapshot& s,bool upload)
{
    if(!cloth) return s.transfer(gpu,w,upload);
#ifdef TEST_CUDA
    PxScopedCudaLock lock(gpu);
    auto* ctx=gpu.getCudaContext();
    PxVec4* fields[]={cloth->getPositionInvMassBufferD(),cloth->getVelocityBufferD(),cloth->getRestPositionBufferD()};
    for(PxU32 i=0;i<3;++i)
    {
        const auto device=reinterpret_cast<CUdeviceptr>(fields[i]);
        PxVec4* host=s.volume+3*i;
        if(upload?ctx->memcpyHtoD(device,host,48):ctx->memcpyDtoH(host,device,48)) return false;
    }
    if(upload) cloth->markDirty(PxDeformableSurfaceDataFlag::eALL);
    return true;
#else
    PxVulkanSurfaceHostData data={s.volume,s.volume+3,s.volume+6,3};
    return upload?PxUploadVulkanSurfaceData(*cloth,data,PxDeformableSurfaceDataFlag::eALL):
                  PxDownloadVulkanSurfaceData(*cloth,data,PxDeformableSurfaceDataFlag::eALL);
#endif
}
}
