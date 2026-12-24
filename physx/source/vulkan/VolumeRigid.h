// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeResponse.h"
#include "foundation/PxVec4.h"
#include "foundation/PxArray.h"

namespace physx { namespace vk {
class VolumeRigid final : public ComputePass
{
public:
    struct Shape
    {
        PxVec4 originDistance,rotation;
        PxU32 body,mode;
        float friction,bias,rest,radius,halfHeight;
        PxU32 begin,count;
    };
    explicit VolumeRigid(Context& context):ComputePass(context),spheres(context),capsules(context) {}
    ~VolumeRigid() { contacts.destroy(device); }
    bool prepare(VkCommandBuffer,const Buffer&,const Buffer&,const Buffer&,const VolumeResponse::Push&,
                 const PxArray<Shape>&,PxU32 capacity);
    void solve(VkCommandBuffer);
private:
    struct Push
    {
        PxU32 n,tets,m,collisionTets,entries;
        PxU32 stage,row,slots;
        PxU32 begin,count,mode;
        float dt;
        PxVec4 originDistance,rotation;
        float friction,bias,rest,radius,halfHeight;
    } args={};
    ComputePass spheres,capsules;
    Buffer contacts;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count);
};
} }
