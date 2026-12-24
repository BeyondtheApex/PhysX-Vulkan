// SPDX-License-Identifier: Apache-2.0
#include "VolumeStreams.h"

namespace physx { namespace vk {
namespace {
using Field=PxDeformableVolumeDataFlag;
void streamBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

VolumeStreams::~VolumeStreams()
{
    detachCollision();
    detachSimulation();
    ctx.release();
}

bool VolumeStreams::allocate(PxU32 count,Buffer& a,Buffer& b)
{
    const VkDeviceSize bytes=16ull*count;
    if(!count || bytes>ctx.properties.limits.maxStorageBufferRange || a.handle || b.handle) return false;
    if(a.create(ctx,bytes,false) && b.create(ctx,bytes,false)) return true;
    a.destroy(ctx.device);
    b.destroy(ctx.device);
    return false;
}

void VolumeStreams::detachCollision()
{
    collision.destroy(ctx.device);
    rest.destroy(ctx.device);
}

void VolumeStreams::detachSimulation()
{
    position.destroy(ctx.device);
    velocity.destroy(ctx.device);
}

const Buffer* VolumeStreams::get(Field::Enum which) const
{
    switch(which)
    {
        case Field::ePOSITION_INVMASS: return collision.handle?&collision:nullptr;
        case Field::eREST_POSITION_INVMASS: return rest.handle?&rest:nullptr;
        case Field::eSIM_POSITION_INVMASS: return position.handle?&position:nullptr;
        case Field::eSIM_VELOCITY: return velocity.handle?&velocity:nullptr;
        default: return nullptr;
    }
}

bool VolumeStreams::transfer(VkCommandBuffer cmd,const Buffer& packed,VolumeLayout l,
                             PxU32 mask,bool toPacked,bool includeRest) const
{
    if(!cmd || !packed.handle || (mask&~PxU32(Field::eALL))) return false;
    if(!includeRest && (l.bodies!=1 || !l.vertices || !l.collision || !l.tets ||
       position.size!=16ull*l.vertices || collision.size!=16ull*l.collision ||
       packed.size<l.stateBytes())) return false;
    const Field::Enum fields[]={Field::eSIM_POSITION_INVMASS,Field::eSIM_VELOCITY,
                                Field::ePOSITION_INVMASS,Field::eREST_POSITION_INVMASS};
    const Buffer* buffers[]={&position,&velocity,&collision,&rest};
    const PxU32 count=includeRest?4:3;
    VkDeviceSize end=0;
    for(PxU32 i=0;i<count;++i)
    {
        const Buffer& src=*buffers[i];
        end+=src.size;
        if(src.handle==packed.handle || (src.memory && src.memory==packed.memory)) return false;
        if((mask&fields[i]) && (!src.handle || !src.size || end>packed.size)) return false;
    }
    if(!mask) return true;
    streamBarrier(cmd);
    VkDeviceSize offset=0;
    for(PxU32 i=0;i<count;++i)
    {
        const Buffer& stream=*buffers[i];
        if(mask&fields[i])
        {
            const VkBufferCopy copy={toPacked?0:offset,toPacked?offset:0,stream.size};
            vkCmdCopyBuffer(cmd,toPacked?stream.handle:packed.handle,toPacked?packed.handle:stream.handle,1,&copy);
        }
        offset+=stream.size;
    }
    streamBarrier(cmd);
    return true;
}

bool VolumeStreams::upload(VkCommandBuffer cmd,const Buffer& staging,PxU32 mask) const
{
    return transfer(cmd,staging,{},mask,false,true);
}
bool VolumeStreams::download(VkCommandBuffer cmd,const Buffer& staging,PxU32 mask) const
{
    return transfer(cmd,staging,{},mask,true,true);
}
bool VolumeStreams::gather(VkCommandBuffer cmd,const Buffer& state,VolumeLayout l,PxU32 mask) const
{
    // The rest buffer belongs to collision detection, outside this solver.
    return transfer(cmd,state,l,mask&~PxU32(Field::eREST_POSITION_INVMASS),true,false);
}
bool VolumeStreams::publish(VkCommandBuffer cmd,const Buffer& state,VolumeLayout l) const
{
    return transfer(cmd,state,l,Field::eSIM_POSITION_INVMASS|Field::eSIM_VELOCITY|Field::ePOSITION_INVMASS,false,false);
}
} }
