// SPDX-License-Identifier: Apache-2.0
#include "VolumeSelf.h"
#include "foundation/PxMath.h"

namespace physx { namespace vk {
bool VolumeSelf::detect(VkCommandBuffer command,const VolumeTree& tree,const Buffer& data,const Buffer& output,Push p)
{
    if(!command || !p.vertices || !p.tets || !p.nodes || !p.edges || p.flags>1 ||
       tree.vertexCount()!=p.vertices || tree.tetCount()!=p.tets ||
       tree.nodeCount()!=p.nodes || tree.slotCount()!=p.edges ||
       !PxIsFinite(p.distance) || p.distance<0 || !PxIsFinite(p.filterSq) || p.filterSq<0 ||
       !PxIsFinite(p.tolerance) || p.tolerance<0 || data.size<inputBytes(p) || output.size<outputBytes(p) ||
       tree.topology().size!=16ull*p.tets+12ull*p.nodes+8ull*p.edges ||
       tree.boxes().size!=32ull*(p.nodes+PxU64(p.edges))) return false;
    const Buffer* buffers[]={&tree.topology(),&tree.boxes(),&data,&output};
    for(PxU32 i=0;i<4;++i)
    {
        const auto& a=*buffers[i];
        if(!a.handle || a.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j)
            if(a.handle==buffers[j]->handle || (a.memory && a.memory==buffers[j]->memory)) return false;
    }
    static const PxU32 code[]={
#include "VolumeSelf.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(p),4)) return false;
    updateBindings(buffers,4);
    const PxU32 groups=(p.vertices+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.row=width*128;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    const auto sync=[&](){
        vkCmdPipelineBarrier(command,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
    };
    sync();
    vkCmdFillBuffer(command,output.handle,0,16,0);
    sync();
    bind(command);
    vkCmdPushConstants(command,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(command,width,rows,1);
    sync();
    return true;
}
} }
