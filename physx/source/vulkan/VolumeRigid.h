// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeResponse.h"
#include "foundation/PxVec4.h"
#include "foundation/PxArray.h"

namespace physx { class PxConvexMesh; namespace vk {
class VolumeRigid final : public ComputePass
{
public:
    enum Kind : PxU32 { Plane,Sphere,Capsule,Box,Hull,Count };
    struct Shape
    {
        PxVec4 originDistance,rotation;
        PxU32 body,mode;
        Kind kind;
        float friction,bias,rest,radius;
        PxVec3 extents;
        PxVec4 scaleRotation;
        const PxConvexMesh* mesh;
        PxU32 begin,count;
    };
    explicit VolumeRigid(Context& context):ComputePass(context),spheres(context),capsules(context),boxes(context),hulls(context) {}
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
        float friction,bias,rest,radius;
        PxVec3 extents;
        PxU32 hull;
        PxVec4 scaleRotation;
    } args={};
    ComputePass spheres,capsules,boxes,hulls;
    Buffer contacts;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count,Kind kind=Plane);
};
} }
