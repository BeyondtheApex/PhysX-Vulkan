// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceContact.h"
#include "SurfaceTopology.h"
namespace physx {
class NpDeformableSurface;
namespace vk {
class SurfaceSelf final : public ComputePass
{
public:
    struct Body { NpDeformableSurface* actor; PxU32 base,first; PxU64 revision; };
    struct Key { PxU32 source,target; };
private:
    PxArray<Key> keys;
    PxArray<PxU64> revisions;
    bool dirty=false;
    struct Push
    {
        PxU32 n,tris,capacity,leaves,stage,first,count,row;
        float distance,filterSq;
        PxU32 actors,tgs,filters;
    } p={};
    Buffer tree,upload,pairs,delta;
    SurfaceContact response;
    PxU32 scratchSlots=0;
    VkCommandBuffer target=VK_NULL_HANDLE;
    void dispatch(PxU32 stage,PxU32 count);
public:
    explicit SurfaceSelf(Context& c):ComputePass(c),response(c) {}
    ~SurfaceSelf();
    bool enabled() const { return p.capacity!=0; }
    bool build(VkCommandBuffer,PxU32 vertices,const SurfaceTopology&,PxU32 capacity,Buffer& status);
    void complete() { upload.destroy(device); }
    bool filters(const Body*,PxU32,bool& reset);
    void publish() { dirty=false; }
    bool prepare(VkCommandBuffer,Buffer& state,Buffer& status,float dt,float offset,float filter);
    void requests(PxU32 actors,bool tgs,bool countRigid)
    {
        p.actors=actors;
        p.tgs=PxU32(tgs);
        p.first=PxU32(countRigid);
        dispatch(3,actors);
        dispatch(4,1);
    }
    void copyPeak(VkCommandBuffer commands,VkBuffer report,VkDeviceSize offset) const
    {
        if(!enabled()) { vkCmdFillBuffer(commands,report,offset,4,0); return; }
        const VkBufferCopy region={SurfaceContact::scratch(p.n,scratchSlots),offset,4};
        vkCmdCopyBuffer(commands,delta.handle,report,1,&region);
    }
    void update(bool queryPairs=true);
    bool solve(PxU32 steps);
};
bool collectSurfacePairs(const SurfaceSelf::Body*,PxU32,PxArray<SurfaceSelf::Key>&);
} }
