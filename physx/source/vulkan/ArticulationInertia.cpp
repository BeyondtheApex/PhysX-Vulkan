// SPDX-License-Identifier: Apache-2.0
#include "ArticulationInertia.h"

namespace physx { namespace vk {
bool ArticulationInertia::init()
{
    static_assert(sizeof(Params)==64,"Inertia constants");
    static const PxU32 code[]={
#include "ArticulationInertia.inl"
    };
    static const PxU32 reverse[]={
#include "ArticulationPropagation.inl"
    };
    static const PxU32 responseCode[]={
#include "ArticulationResponse.inl"
    };
    static const PxU32 selfCode[]={
#include "ArticulationSelfResponse.inl"
    };
    static const PxU32 jointCode[]={
#include "ArticulationJoints.inl"
    };
    static const PxU32 forward[]={
#include "ArticulationAcceleration.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) &&
           propagation.create(reverse,sizeof(reverse),sizeof(Params),4) &&
           response.create(responseCode,sizeof(responseCode),sizeof(Params),4) &&
           selfResponse.create(selfCode,sizeof(selfCode),sizeof(Params),4) &&
           joints.create(jointCode,sizeof(jointCode),sizeof(Params),4) &&
           acceleration.create(forward,sizeof(forward),sizeof(Params),4);
}

bool ArticulationInertia::prepare(PxU32 trees,PxU32 links,PxU32 dofs,articulation::Vec g,bool substeps,bool local,
                                  const Buffer& ranges,const Buffer& input,const Buffer& motion,const Buffer& scratch,
                                  const Buffer* requests,PxU32 pairs,PxU32 pathCapacity,const JointSetup* setup)
{
    output=VK_NULL_HANDLE;
    if(!trees || links<trees || !(g.w>0) || !PxIsFinite(g.w) || !PxIsFinite(1.f/g.w) ||
       !PxIsFinite(g.x) || !PxIsFinite(g.y) || !PxIsFinite(g.z)) return false;
    if((requests!=NULL)!=(pairs!=0) || (!pairs && pathCapacity)) return false;
    if(setup && (!PxIsFinite(setup->stepDt) || !(setup->stepDt>0) || setup->stepDt>g.w ||
                 (!setup->tgs && setup->stepDt!=g.w))) return false;
    const Buffer* buffers[]={&ranges,&input,&motion,&scratch,requests,setup?&setup->input:NULL};
    const PxU64 sizes[]={PxU64(trees)*sizeof(articulation::Tree),PxU64(links)*sizeof(articulation::Link),
        PxU64(PxMax(1u,dofs))*sizeof(articulation::Dof),bytes(trees,links,dofs,local,pairs,pathCapacity,setup!=NULL),
        PxU64(pairs)*sizeof(articulation::SelfImpulse),
        PxU64(links)*sizeof(articulation::Frame)+PxU64(dofs)*sizeof(articulation::Control)};
    for(PxU32 i=0;i<6;++i)
    {
        if(!buffers[i]) continue;
        if(!buffers[i]->handle || buffers[i]->size<sizes[i] ||
           buffers[i]->size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(buffers[j] && buffers[j]->handle==buffers[i]->handle) return false;
    }
    updateBindings(buffers,4);
    propagation.updateBindings(buffers,4);
    response.updateBindings(buffers,4);
    acceleration.updateBindings(buffers,4);
    if(pairs)
    {
        buffers[0]=requests;
        selfResponse.updateBindings(buffers,4);
    }
    if(setup)
    {
        buffers[0]=&setup->input;
        joints.updateBindings(buffers,4);
    }
    p={g,trees,links,dofs,substeps?1u:0u,0,0,local?1u:0u,pairs,pathCapacity,
       setup?setup->stepDt:0.f,setup && setup->tgs?1u:0u,setup?1u:0u};
    output=scratch.handle;
    return true;
}

void ArticulationInertia::record(VkCommandBuffer target)
{
    PX_ASSERT(output);
    // A previous recording may still be checking the status or exporting
    // results. Order the transfer before it resets the same status words.
    VkBufferMemoryBarrier reset={};
    reset.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    reset.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    reset.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    reset.srcQueueFamilyIndex=reset.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    reset.buffer=output;
    reset.size=16;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,1,&reset,0,NULL);
    vkCmdFillBuffer(target,output,0,16,0);
    // Configuration, motion, isolated inertia, COM, reverse propagation,
    // basis responses, acceleration, then optional pair validation, pair solve and joint setup.
    ComputePass* const stages[]={this,this,this,this,&propagation,&response,&acceleration,&selfResponse,&selfResponse,&joints};
    ComputePass* current=NULL;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    for(p.phase=p.local?0u:2u;p.phase<10;++p.phase)
    {
        const bool pair=p.phase==7 || p.phase==8;
        if((pair && !p.pairs) || (p.phase==9 && (!p.setup || !p.dofs))) continue;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,NULL,0,NULL);
        // Response uses a whole group per tree, one invocation per spatial axis.
        const bool columns=p.phase==5;
        const PxU32 items=pair?p.pairs:(p.phase==2 || p.phase==9)?p.links:p.trees;
        const PxU32 groups=columns?items:(items+127)/128;
        const PxU32 rows=(groups+65534)/65535;
        const PxU32 width=(groups+rows-1)/rows;
        p.rowSize=columns?width:width*128;
        ComputePass& stage=*stages[p.phase];
        if(current!=&stage)
        {
            stage.bind(target);
            current=&stage;
        }
        vkCmdPushConstants(target,stage.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
}
} }
