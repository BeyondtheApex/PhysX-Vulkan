// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeResponse.h"
#include "SceneMeshes.h"
#include "foundation/PxVec4.h"
#include "foundation/PxArray.h"

namespace physx { namespace vk {
class SceneSDF;
class VolumeRigid final : public ComputePass
{
public:
    enum Kind : PxU32 { Plane,Sphere,Capsule,Box,Hull,Terrain,Sdf,Count };
    struct Motion
    {
        PxVec3 center;
        PxU32 locks;
        PxVec3 linear;
        PxU32 filterStart;
        PxVec3 angular;
        PxU32 filterCount;
        PxVec4 linearDelta,angularDelta;
    };
    struct Shape
    {
        PxVec4 originDistance,rotation;
        PxU32 body,mode;
        Kind kind;
        float friction,bias,rest,radius;
        PxVec3 extents;
        PxVec4 scaleRotation;
        PxRefCounted* mesh;
        SceneSDF* fields;
        PxU32 fieldIndex,begin,count;
        size_t driverKey;
        Motion motion;
    };
    explicit VolumeRigid(Context& context):ComputePass(context),solver(context),spheres(context),capsules(context),boxes(context),hulls(context),
        terrain(context),fieldsPass(context),cache(context) {}
    ~VolumeRigid() { contacts.destroy(device); }
    bool prepare(VkCommandBuffer,const Buffer&,const Buffer&,const Buffer&,const VolumeResponse::Push&,
                 const PxArray<Shape>&,PxU32 capacity);
    void solve(VkCommandBuffer,bool advance);
    bool complete(bool used);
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
    ComputePass solver,spheres,capsules,boxes,hulls,terrain,fieldsPass;
    SceneMeshes cache;
    SceneSDF* atlas=nullptr;
    bool indirect=false,terrainActive=false;
    Buffer contacts;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count,Kind kind=Plane);
};
} }
