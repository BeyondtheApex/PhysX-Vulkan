// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePairs.h"
#include "SurfaceLinks.h"

namespace physx { namespace vk {

struct SurfaceVolumePair
{
    NpDeformableSurface* surface;
    NpDeformableVolume* volume;
};

class SurfaceVolumeContacts : public PxUserAllocated
{
    PX_NOCOPY(SurfaceVolumeContacts)
    struct Find
    {
        PxU32 n,m,tets,nodes,edges,first,count,row;
        PxU32 stage,header,capacity,contacts,positions,friction,masks;
        float distance,thickness;
        PxU32 masksBase,maskCount;
    };
    struct Solve
    {
        PxU32 n,tets,collisionTets,entries,slots,vertices,header,contacts,stage;
    };
    struct Batch
    {
        Buffer model;
        Solve params;
        bool active;
    };
    Context& ctx;
    ComputePass find,solve,apply;
    PxArray<Batch> batches;
    PxArray<VkDescriptorSet> queries,sets;
    Buffer rows,delta,metadata,report;
    PxU32 vertices=0;
    float dt=0;
    bool allocate(Buffer&,PxU64,bool host=false);
    bool pack(Batch&,const VolumePairs::Body&);
    void process(VkCommandBuffer,PxU32 i,PxU32 stage);
public:
    explicit SurfaceVolumeContacts(Context& c):ctx(c),find(c),solve(c),apply(c) {}
    ~SurfaceVolumeContacts();
    bool prepare(VkCommandBuffer,const SurfaceLinks::Body*,PxU32 count,PxU32 n,float step,Buffer&,Buffer&,
                 const VolumePairs::Body*,PxU32 volumes,const PxArray<SurfaceVolumePair>&,PxU32 capacity);
    void project(VkCommandBuffer);
    bool validate(PxU32&) const;
};
} }
