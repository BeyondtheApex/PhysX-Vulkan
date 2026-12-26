// SPDX-License-Identifier: Apache-2.0
#include "ParticleConstraints.h"
#include "ParticleSimulation.h"
#include <cmath>

namespace physx { namespace vk {
void ParticleConstraints::dispatch(VkCommandBuffer target,VkDescriptorSet selected,PxU32 stage,PxU32 count)
{
    if(!count) return;
    const PxU32 groups=(count+127)/128,height=(groups+65534)/65535;
    p.width=(groups+height-1)/height;
    p.stage=stage;
    particleEventBarrier(target);
    bind(target,selected);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,p.width,height,1);
}

bool ParticleConstraints::prepare(VkCommandBuffer target,const ParticlePrimitiveBatch& pairs,
    const ParticleConstraintBatch& batch,const ParticleGrid& g,PxU32 live,const ParticleIteration& it,
    float rest,const Buffer& ordered,const Buffer& metadata,const Buffer& state,const Buffer& work,const Buffer& fluid,
    const ParticleBodyIteration* shared,const Buffer* status,bool last)
{
    const PxU64 n=g.capacity;
    if(!target || !n || live>n || !batch.slots || !g.groups || !g.materials || g.materialStride<5 ||
       !std::isfinite(rest) || !std::isfinite(it.dt) || it.dt<=0 || !std::isfinite(1.f/it.dt) ||
       !std::isfinite(it.coefficient/it.dt) ||
       ordered.size<68*n || state.size<64*n || work.size<4 || fluid.size<12 ||
       pairs.contacts.size<4*ParticlePrimitives::words(live,pairs.limit) ||
       batch.bodies.size<4*batch.bodyWords(batch.nodes,batch.slots,batch.links) ||
       batch.rows.size<4*batch.words(pairs.limit,batch.slots) ||
       PxU64(g.materials)*g.materialStride+1+n+g.groups>metadata.size/4) return false;
    const bool scratch=shared && !shared->staged.handle;
    if(scratch && last) return false;
    if(shared && (!status || status->size<4 || (batch.links && !scratch) ||
       (!scratch && shared->staged.size<4*batch.bodyWords(batch.nodes,batch.slots,0)) ||
       shared->sums.size<4*shared->sumWords(batch.slots))) return false;
    const auto& bodies=shared && !scratch?shared->staged:batch.bodies;
    const Buffer* all[]={&ordered,&pairs.contacts,&bodies,&batch.rows,&metadata,&state,&work,&fluid,
                         nullptr,nullptr,nullptr};
    unsigned streams=8;
    if(shared)
    {
        if(!scratch) all[streams++]=&batch.bodies;
        all[streams++]=&shared->sums;
        // For a single system the fluid status is also the commit flag.
        if(status!=&fluid) all[streams++]=status;
    }
    for(unsigned i=0;i<streams;++i)
    {
        const auto& a=*all[i];
        if(!a.handle || a.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(unsigned j=0;j<i;++j)
            if(a.handle==all[j]->handle || (a.memory && a.memory==all[j]->memory)) return false;
    }
    const bool tgs=(g.flags&ParticleGrid::eTGS)!=0;
    p={0,0,g.capacity,live,pairs.limit,PxU32(ParticlePrimitives::first(live)),batch.nodes,batch.slots,
       batch.links,g.groups,g.materials,g.materialStride,PxU32(tgs),0,it.dt,
       tgs?PxMin(.7f,it.coefficient):it.coefficient,rest,(pairs.limit+127)/128,0,0,0,it.coefficient,PxU32(pairs.meshCount || pairs.fieldCount)};
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "ParticleConstraints.inl"
        };
        if(!create(code,sizeof(code),sizeof(Push),4,sets,5)) return false;
    }
    updateBindings(all,4);
    mode=shared?(last?finishShared:accumulateShared):exclusive;
    if(shared)
    {
        const Buffer* accumulation[]={&shared->sums,status,&bodies,&batch.rows};
        const Buffer* publish[]={&batch.bodies,status,&bodies,&batch.rows};
        updateBindings(accumulation,4,sets[3]);
        if(last) updateBindings(publish,4,sets[4]);
    }
    const Buffer* solve[]={&ordered,&metadata,&bodies,&batch.rows};
    const Buffer* start[]={&state,&pairs.contacts,&work,&batch.rows};
    const Buffer* reduce[]={&state,&pairs.contacts,&fluid,&batch.rows};
    updateBindings(solve,4,sets[0]);
    updateBindings(start,4,sets[1]);
    updateBindings(reduce,4,sets[2]);
    dispatch(target,sets[1],0,1);
    dispatch(target,set,1,p.limit);
    dispatch(target,sets[1],2,1);
    for(PxU32 key=p.slots-1;key;key>>=4,++p.pass)
    {
        dispatch(target,set,6,p.limit);
        dispatch(target,set,7,1);
        dispatch(target,set,8,p.limit);
    }
    dispatch(target,set,9,p.slots);
    particleEventBarrier(target);
    return true;
}

void ParticleConstraints::iterate(VkCommandBuffer target,bool velocityIteration,bool applyVelocity,bool lastPosition)
{
    iterateBank(target,velocityIteration,applyVelocity,lastPosition,false);
}

void ParticleConstraints::iterateBank(VkCommandBuffer target,bool velocityIteration,bool applyVelocity,bool lastPosition,
                                      bool direct)
{
    p.applyVelocity=applyVelocity?mode:PxU32(outputOnly);
    p.velocity=PxU32(velocityIteration);
    p.capturePGS=PxU32(!p.tgs && lastPosition);
    dispatch(target,sets[2],3,1);
    dispatch(target,sets[0],4,p.limit);
    dispatch(target,sets[2],2,1);
    // sets[2] already binds the fluid bank for status. ParticleDensity
    // validated its size for the same pass before requesting stage 13.
    dispatch(target,sets[2],direct?13u:5u,p.live);
    if(p.limit>=128 && p.slots>1) dispatch(target,sets[0],12,p.limit);
    dispatch(target,sets[p.applyVelocity>=accumulateShared?3:0],10,p.slots);
    dispatch(target,sets[2],2,1);
    particleEventBarrier(target);
}

void ParticleConstraints::publishBodies(VkCommandBuffer target)
{
    PX_ASSERT(mode==finishShared);
    dispatch(target,sets[4],11,p.slots);
    particleEventBarrier(target);
}
} }
