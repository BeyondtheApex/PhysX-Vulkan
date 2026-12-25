// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeTree.h"
#include "VolumePlan.h"
#include "VolumeRigid.h"
#include "VolumeFilter.h"

namespace physx {
class NpDeformableVolume;
namespace vk {

class VolumePairs final : public ComputePass, public PxUserAllocated
{
public:
    struct Body
    {
        NpDeformableVolume* actor;
        const VolumeTree* tree;
        const Buffer *next,*work;
        const VolumePlan::Material* materials;
        PxU32 count;
        float distance;
        PxU32 vertices,tets,collision,faces,entries;
        PxU32 vertexBase,tetBase,collisionBase,faceBase;
        bool changed;
    };
    struct Edge { PxU32 a,b; };
    explicit VolumePairs(Context& context):ComputePass(context),response(context),rigid(context) {}
    ~VolumePairs();
    bool prepare(VkCommandBuffer,Body* bodies,PxU32 count,const PxArray<Edge>& edges,PxU32 capacity,const VolumeTime&,
                 PxArray<VolumeRigid::Shape>& shapes,PxU32 rigidCapacity,VolumeIsland* island=nullptr);
    void countRigid(VkCommandBuffer,Body*,PxU32,bool advance,bool anchors);
    void solveRigid(VkCommandBuffer,Body*,PxU32,bool anchors);
    bool solve(VkCommandBuffer,Body* bodies,PxU32 count,bool first);
    void report(VkCommandBuffer cmd,Buffer& dest,bool multi,bool cross,bool rigidUsed) const;
    bool completeRigid(bool used) { return rigid.complete(used); }
    void complete();
    void invalidate() { dirty=true; }
private:
    struct Push
    {
        PxU32 vertices,tets,nodes,edges;
        PxU32 row,capacity,src,count;
        PxU32 dst,first,m,c;
        float distance,rest;
        PxU32 pairs,target;
    };
    VolumeResponse response;
    VolumeRigid rigid;
    void distribute(VkCommandBuffer,Body*,PxU32);
    PxArray<VkDescriptorSet> sets;
    PxArray<VolumeFilterPair> filters;
    PxArray<RigidFilterPair> rigidFilters;
    Buffer model,data,state,work,contacts,upload;
    VolumeResponse::Push p={};
    bool dirty=true;
    bool stage(Body*,PxU32);
    void gather(VkCommandBuffer,Body*,PxU32,bool);
};
} }
