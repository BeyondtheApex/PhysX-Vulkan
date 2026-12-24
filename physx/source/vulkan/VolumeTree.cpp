// SPDX-License-Identifier: Apache-2.0
#include "VolumeTree.h"
#include "GuBV32.h"
#include "foundation/PxMath.h"
#include <initializer_list>

namespace physx { namespace vk {
VolumeTree::~VolumeTree()
{
    for(auto* b:{&input,&upload,&bounds}) b->destroy(device);
}

bool VolumeTree::build(PxU32 vertices,PxU32 tets,const void* indices,bool narrow,PxU32 count,
                       const Gu::BV32DataPacked* nodes)
{
    static_assert(GU_BV4_CHILD_OFFSET_SHIFT_COUNT==11,"BV32 offset encoding");
    if(input.handle || vertices<4 || !tets || !indices || !count || !nodes) return false;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    if(16ull*tets+12ull*count>limit || 32ull*count>limit) return false;
    PxU64 edges=0;
    for(PxU32 i=0;i<count;++i)
    {
        if(!nodes[i].mNbNodes || nodes[i].mNbNodes>32) return false;
        edges+=nodes[i].mNbNodes;
    }
    const PxU64 bytes=16ull*tets+12ull*count+8*edges;
    if(bytes>limit || 32*(count+edges)>limit) return false;
    struct Pending
    {
        VkDevice device;
        Buffer source,data,result;
        ~Pending() { for(auto* b:{&source,&data,&result}) b->destroy(device); }
    } pending={device,{},{},{}};
    PxArray<PxU8> seen,covered;
    PxArray<PxU32> levels;
    if(!seen.resize(count,0) || !covered.resize(tets,0) || !pending.source.create(ctx,bytes,true)) return false;
    auto* words=static_cast<PxU32*>(pending.source.mapped);
    for(PxU32 i=0;i<4*tets;++i)
    {
        words[i]=narrow?static_cast<const PxU16*>(indices)[i]:static_cast<const PxU32*>(indices)[i];
        if(words[i]>=vertices) return false;
    }
    auto* remap=words+4*tets;
    auto* heads=remap+count;
    auto* slots=heads+2*count;
    PxU32 next=0,primitives=0;
    for(PxU32 i=0;i<count;++i)
    {
        heads[2*i]=next;
        heads[2*i+1]=nodes[i].mNbNodes;
        for(PxU32 j=0;j<nodes[i].mNbNodes;++j)
        {
            slots[next++]=nodes[i].mData[j];
            if(!nodes[i].isLeaf(j)) continue;
            const PxU32 first=nodes[i].getPrimitiveStartIndex(j),n=nodes[i].getNbReferencedPrimitives(j);
            if(!n || n>32 || first>=tets || n>tets-first) return false;
            for(PxU32 k=0;k<n;++k)
            {
                if(covered[first+k]) return false;
                covered[first+k]=1;
            }
            primitives+=n;
        }
    }
    if(primitives!=tets) return false;
    // Derive levels from links once. Check reachability and unique
    // ownership before scheduling any device writes or indirect reads.
    seen[0]=1;
    remap[0]=0;
    PxU32 first=0,total=1;
    while(first<total)
    {
        const PxU32 end=total;
        if(!levels.pushBack(end)) return false;
        for(PxU32 i=first;i<end;++i)
        {
            const auto& node=nodes[remap[i]];
            for(PxU32 j=0;j<node.mNbNodes;++j)
            {
                if(node.isLeaf(j)) continue;
                const PxU32 child=node.getChildOffset(j);
                if(child>=count || seen[child] || total>=count) return false;
                seen[child]=1;
                remap[total++]=child;
            }
        }
        first=end;
    }
    if(total!=count) return false;
    // Each slot also points to the next slot when its subtree can be
    // skipped. Parents appear before children in the depth remap.
    PxArray<PxU32> continuation;
    if(!continuation.resize(count,PX_MAX_U32)) return false;
    auto* skip=slots+edges;
    for(PxU32 k=0;k<count;++k)
    {
        const PxU32 i=remap[k];
        const auto& node=nodes[i];
        for(PxU32 j=0;j<node.mNbNodes;++j)
        {
            const PxU32 slot=heads[2*i]+j;
            skip[slot]=j+1<node.mNbNodes?slot+1:continuation[i];
            if(!node.isLeaf(j)) continuation[node.getChildOffset(j)]=skip[slot];
        }
    }
    static const PxU32 code[]={
#include "VolumeTree.inl"
    };
    if(!create(code,sizeof(code),sizeof(p),4) || !pending.data.create(ctx,bytes,false) ||
       !pending.result.create(ctx,32*(count+edges),false)) return false;
    PxSwap(input,pending.data);
    PxSwap(upload,pending.source);
    PxSwap(bounds,pending.result);
    p={vertices,tets,count,PxU32(edges),0,0,0,0,0,0};
    ends.swap(levels);
    return true;
}

bool VolumeTree::refit(VkCommandBuffer command,const Buffer& state,PxU32 offset,const Buffer& work,
                       bool speculative,float margin)
{
    if(!command || ends.empty() || 16*(PxU64(offset)+p.vertices+1)>state.size ||
       work.size<48 || work.size%16 || !PxIsFinite(margin) || margin<0) return false;
    const Buffer* buffers[]={&input,&state,&bounds,&work};
    for(PxU32 i=0;i<4;++i)
    {
        const auto& a=*buffers[i];
        if(!a.handle || a.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j)
            if(a.handle==buffers[j]->handle || (a.memory && a.memory==buffers[j]->memory)) return false;
    }
    if(upload.handle)
    {
        const VkBufferCopy copy={0,0,input.size};
        vkCmdCopyBuffer(command,upload.handle,input.handle,1,&copy);
    }
    updateBindings(buffers,4);
    bind(command);
    const auto sync=[&]()
    {
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    };
    p.offset=offset;
    p.speculative=speculative?1u:0u;
    p.contact=margin;
    for(PxU32 i=ends.size();i>0;--i)
    {
        sync();
        p.first=i>1?ends[i-2]:0;
        p.count=ends[i-1]-p.first;
        const PxU32 rows=(p.count+65534)/65535;
        p.row=(p.count+rows-1)/rows;
        vkCmdPushConstants(command,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(command,p.row,rows,1);
    }
    sync();
    return true;
}

void VolumeTree::complete()
{
    if(upload.handle) upload.destroy(device);
}
} }
