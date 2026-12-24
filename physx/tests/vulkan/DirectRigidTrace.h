// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationDirect.h"
#include <atomic>

namespace {
std::atomic<unsigned> visits;
PxFilterFlags observe(PxFilterObjectAttributes a,PxFilterData x,PxFilterObjectAttributes b,PxFilterData y,
                      PxPairFlags& flags,const void* data,PxU32 bytes)
{
    ++visits;
    return PxDefaultSimulationFilterShader(a,x,b,y,flags,data,bytes);
}

struct Actors
{
    PxMaterial* mat=nullptr;
    PxRigidStatic* obstacles[2]={};
    PxRigidDynamic* rigid=nullptr;
    ~Actors()
    {
        for(auto& p:obstacles) PX_RELEASE(p);
        PX_RELEASE(rigid);
        PX_RELEASE(mat);
    }
};

bool body(Direct& api,Payload& data,PxU32 field,bool write)
{
#ifdef TEST_CUDA
    auto& gpu=api.scene.getDirectGPUAPI();
    if(write)
    {
        Direct::C::copyHToD(api.ctx,api.buf,data.data,64);
        return api.sync() && gpu.setRigidDynamicData(api.buf,api.ids,PxRigidDynamicGPUAPIWriteType::Enum(field),1);
    }
    if(!gpu.getRigidDynamicData(api.buf,api.ids,PxRigidDynamicGPUAPIReadType::Enum(field),1)) return false;
    Direct::C::copyDToH(api.ctx,data.data,api.buf,64);
    return api.sync();
#else
    auto setup=[&](auto& r) {
        r.indices=api.ids.buffer;
        r.indexBytes=4;
        r.count=1;
        r.data=api.buf.buffer;
        r.dataBytes=sizeof(Payload);
        r.offsets[field]=0;
    };
    if(write)
    {
        std::memcpy(api.buf.mapped,&data,sizeof(data));
        PxVulkanRigidWrite r;
        setup(r);
#ifdef TEST_RIGID_SUBMIT_WRITE
        r.statusOffset=sizeof(Payload)-4;
        r.signal=api.signal;
        static_cast<PxU32*>(api.buf.mapped)[63]=PX_MAX_U32;
        Payload expected=data;
        expected.data[63]=0;
        return PxSubmitVulkanRigidDynamicWrite(api.scene,api.ctx,r) && api.consume(expected);
#else
        return PxSetVulkanRigidDynamicData(api.scene,api.ctx,r);
#endif
    }
    PxVulkanRigidRead r;
    setup(r);
    if(!PxGetVulkanRigidDynamicData(api.scene,api.ctx,r)) return false;
    std::memcpy(&data,api.buf.mapped,sizeof(data));
    return true;
#endif
}
}
