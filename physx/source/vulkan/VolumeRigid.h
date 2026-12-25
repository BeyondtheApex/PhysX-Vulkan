// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeResponse.h"
#include "SceneMeshes.h"
#include "foundation/PxVec4.h"
#include "foundation/PxArray.h"

namespace physx { namespace vk {
class SceneSDF;
class VolumeIsland;
class VolumeRigid final : public ComputePass
{
public:
    enum Kind : PxU32 { Plane,Sphere,Capsule,Box,Hull,Terrain,Sdf,Core,Count };
    struct Motion
    {
        PxVec3 center;
        PxU32 locks; // bit 31 selects a dynamic solver node in the lower 31 bits
        PxVec3 linear;
        PxU32 filterStart;
        PxVec3 angular;
        PxU32 filterCount;
        PxVec3 linearDelta;
        PxU32 tag; // PxNodeIndex::linkData() for articulations, zero otherwise
        PxVec4 angularDelta;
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
        PxU32 geometryIndex,begin,count; // SDF slot or convex core type
        size_t driverKey;
        Motion motion;
    };
    explicit VolumeRigid(Context& context):ComputePass(context),solver(context),dynamicSolver(context),spheres(context),capsules(context),boxes(context),hulls(context),
        terrain(context),fieldsPass(context),cores(context),cache(context) {}
    ~VolumeRigid() { contacts.destroy(device); }
    bool prepare(VkCommandBuffer,const Buffer&,const Buffer&,const Buffer&,const VolumeResponse::Push&,
                 const PxArray<Shape>&,PxU32 capacity,VolumeIsland*);
    void countReferences(VkCommandBuffer,bool advance);
    void solve(VkCommandBuffer);
    bool complete(bool used);
    const Buffer& contactStream() const { return contacts; }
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
    bool coupled=false;
    ComputePass solver,dynamicSolver,spheres,capsules,boxes,hulls,terrain,fieldsPass,cores;
    SceneMeshes cache;
    SceneSDF* atlas=nullptr;
    bool indirect=false,terrainActive=false;
    Buffer contacts;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count,Kind kind=Plane);
};
} }
