// SPDX-License-Identifier: Apache-2.0
#include "ParticleTransfer.h"
#include "PxParticleSystemFlag.h"
#include "foundation/PxSort.h"

namespace physx { namespace vk {
namespace {
struct Push { PxU32 capacity,first,count,row; };

void barrier(VkCommandBuffer cmd,VkPipelineStageFlags stage,VkAccessFlags access)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=access;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,stage,0,1,&b,0,nullptr,0,nullptr);
}

template<class T>
bool unique(PxArray<T>& list,PxU32 n)
{
    PxSort(list.begin(),n);
    for(PxU32 i=1;i<n;++i) if(list[i-1]==list[i]) return false;
    return true;
}
}

bool ParticleTransfer::resume(VkCommandBuffer commands,const Buffer& status,const ParticleSlice* inputs,PxU32 num)
{
    if(!commands || commands!=target || num!=byId.size() || !status.handle || status.size<4) return false;
    for(PxU32 i=0;i<num;++i)
    {
        if(!inputs[i].count) continue;
        const Buffer* streams[]={&flat,&status,&inputs[i].positions,&inputs[i].velocities};
        updateBindings(streams,4,sets[i]);
    }
    return true;
}

const ParticleTransfer::Entry* ParticleTransfer::find(PxU32 id) const
{
    PxU32 lo=0,hi=byId.size();
    while(lo<hi)
    {
        const PxU32 mid=lo+(hi-lo)/2;
        if(byId[mid].id<id) lo=mid+1;
        else hi=mid;
    }
    return lo<byId.size() && byId[lo].id==id ? &byId[lo] : nullptr;
}

bool ParticleTransfer::gather(VkCommandBuffer commands,const ParticleGrid& g,const Buffer& state,
    const Buffer& metadata,const Buffer& status,const ParticleSlice* inputs,PxU32 num,
    const ParticleTransfer* previous,const Buffer* callbackMotion)
{
    using F=PxParticleBufferFlag;
    const PxU64 n=g.capacity,limit=ctx.properties.limits.maxStorageBufferRange;
    const PxU64 base=1+n+g.groups+PxU64(g.materials)*g.materialStride;
    if(!commands || !n || (g.flags&ParticleGrid::eDIFFUSE) || (num && !inputs) ||
       num>(PX_MAX_U32-5)/8 || previous==this || (previous && (&previous->ctx!=&ctx || !previous->stride)) ||
       base>limit/4 || state.size<32*n || metadata.size<4*base || status.size<4) return false;
    PxArray<VkBuffer> handles;
    PxArray<VkDeviceMemory> allocations;
    PxArray<Entry> entries;
    PxArray<PxU32> starts;
    if(!handles.resize(5+4*num) || !allocations.resize(5+4*num) ||
       !entries.resize(num) || !starts.resize(num+1)) return false;
    PxU32 h=0,a=0,live=0;
    auto add=[&](const Buffer& b,PxU64 bytes) {
        if(!b.handle || b.size<bytes || b.size>limit) return false;
        handles[h++]=b.handle;
        if(b.memory) allocations[a++]=b.memory;
        return true;
    };
    if(!add(state,32*n) || !add(metadata,4*base) || !add(status,4)) return false;
    if(callbackMotion && !previous) return false;
    const Buffer* motion=nullptr;
    PxU32 priorStride=0;
    if(previous)
    {
        motion=callbackMotion?callbackMotion:&previous->flat;
        priorStride=callbackMotion?previous->count():previous->stride;
        if(!add(*motion,32ull*priorStride) || !add(previous->meta,1)) return false;
    }
    for(PxU32 i=0;i<num;++i)
    {
        const ParticleSlice& s=inputs[i];
        const PxU64 m=s.capacity;
        if(!m || s.count>m || s.count>n-live || (s.flags&~PxU32(F::eALL)) ||
           !add(s.positions,16*m) || !add(s.velocities,16*m) || !add(s.phases,4*m) ||
           (s.rest.handle && (metadata.size<4*(base+4*n) || !add(s.rest,16*m)))) return false;
        starts[i]=live;
        entries[i]={s.id,live,s.count,s.rest.handle!=VK_NULL_HANDLE};
        live+=s.count;
    }
    starts[num]=live;
    if(!unique(handles,h) || !unique(allocations,a)) return false;
    PxSort(entries.begin(),num,[](const Entry& x,const Entry& y){ return x.id<y.id; });
    for(PxU32 i=1;i<num;++i) if(entries[i-1].id==entries[i].id) return false;

    if(num>sets.size())
    {
        static const PxU32 code[]={
#include "ParticleTransfer.inl"
        };
        PxArray<VkDescriptorSet> fresh;
        if(!fresh.resize(num) || !create(code,sizeof(code),sizeof(Push),4,fresh.begin(),num)) return false;
        sets.swap(fresh);
    }
    target=commands;
    byId.swap(entries);
    offsets.swap(starts);
    flat=state;
    meta=metadata;
    stride=g.capacity;
    restBase=PxU32(base);
    barrier(target,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdUpdateBuffer(target,meta.handle,0,sizeof(live),&live);
    for(PxU32 i=0;i<num;++i)
    {
        const ParticleSlice& s=inputs[i];
        if(!s.count) continue;
        const Buffer* streams[]={&flat,&status,&s.positions,&s.velocities};
        updateBindings(streams,4,sets[i]);
        const Entry* old=previous?previous->find(s.id):nullptr;
        // A change to an earlier count moves even unmodified slices. Read
        // clean fields from the last committed GPU slot, never from stale
        // user data. New particles always import every supplied attribute.
        auto copy=[&](PxU32 flag,const Buffer& src,const Buffer& dst,PxU64 bytes,PxU64 start,PxU64 prior) {
            const PxU32 reuse=old && !(s.flags&flag) && (flag!=F::eUPDATE_RESTPOSITION || old->rest)
                ? PxMin(old->count,s.count) : 0;
            const PxU64 out=start+bytes*offsets[i];
            if(reuse)
            {
                const VkBufferCopy region={prior+bytes*old->first,out,bytes*reuse};
                const Buffer& from=dst.handle==flat.handle?*motion:previous->meta;
                vkCmdCopyBuffer(target,from.handle,dst.handle,1,&region);
            }
            if(reuse<s.count)
            {
                const VkBufferCopy region={bytes*reuse,out+bytes*reuse,bytes*(s.count-reuse)};
                vkCmdCopyBuffer(target,src.handle,dst.handle,1,&region);
            }
        };
        copy(F::eUPDATE_POSITION,s.positions,flat,16,0,0);
        copy(F::eUPDATE_VELOCITY,s.velocities,flat,16,16*n,16ull*priorStride);
        copy(F::eUPDATE_PHASE,s.phases,meta,4,4,4);
        if(s.rest.handle)
            copy(F::eUPDATE_RESTPOSITION,s.rest,meta,16,4*base,previous?4ull*previous->restBase:0);
    }
    return true;
}

void ParticleTransfer::publish()
{
    PX_ASSERT(target);
    barrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
    for(PxU32 i=0;i<byId.size();++i)
    {
        const PxU32 size=offsets[i+1]-offsets[i];
        if(!size) continue;
        const PxU32 blocks=(size+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
        const Push params={stride,offsets[i],size,width*128};
        bind(target,sets[i]);
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
    }
    barrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT);
    target=VK_NULL_HANDLE;
}
} }
