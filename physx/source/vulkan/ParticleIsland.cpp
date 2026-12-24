// SPDX-License-Identifier: Apache-2.0
#include "ParticleIsland.h"

namespace physx { namespace vk {
void ParticleIsland::dispatch(PxU32 stage)
{
    const PxU32 groups=(p.total+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.width=128*width;
    p.stage=stage;
    particleEventBarrier(batch.target);
    pass.bind(batch.target,stage?sets[stage-1]:pass.set);
    vkCmdPushConstants(batch.target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(batch.target,width,rows,1);
    particleEventBarrier(batch.target);
}

bool ParticleIsland::record(TgsBodies& solver,const Buffer& leaves,const ParticleBatch::Entry* entries,
    PxU32 count,PxU32 positions,PxU32 velocities,bool substeps,const ArticulationIterations* trees)
{
    if(!solver.hasFrame || &pass.ctx!=&solver.ctx || batch.target || !entries || !count ||
       !positions || positions>255 || velocities>255) return false;
    const auto& input=solver.island;
    const auto& info=solver.params;
    const bool tgs=info.pgs==0;
    const auto cmd=solver.cmd;
    const ParticleConstraintBatch* table=nullptr;
    for(PxU32 i=0;i<count;++i)
    {
        const auto& step=entries[i].step;
        if(step.grid.dt!=input.dt || step.iterations.dt!=info.gravityDt.w ||
           ((step.grid.flags&ParticleGrid::eTGS)!=0)!=tgs ||
           ((step.grid.flags&ParticleGrid::eFORCES_EACH_ITERATION)!=0)!=substeps ||
           step.iterations.positions!=positions || step.iterations.updates!=positions+velocities ||
           step.motion.positionIterations!=(tgs?positions:0)) return false;
        const auto* c=step.constraints;
        if(!c) continue;
        if(c->links || c->nodes!=input.capacity || c->slots!=info.total ||
           (table && c->bodies.handle!=table->bodies.handle)) return false;
        table=c;
    }
    if(!table || !table->bodies.handle || table->bodies.size<4*table->bodyWords(input.capacity,info.total,0)) return false;
    const Buffer* rigid[]={&input.scene,&input.frames,&input.bodies,&input.velocities,&input.status};
    for(const auto* b:rigid)
    {
        auto aliases=[&](const Buffer& v) { return b->handle==v.handle || (v.memory && b->memory==v.memory); };
        if(aliases(leaves) || aliases(table->bodies)) return false;
        for(PxU32 i=0;i<count;++i)
        {
            const auto& step=entries[i].step;
            if(step.constraints && aliases(step.constraints->rows)) return false;
            const ParticlePrimitiveBatch* lists[]={step.primitives,step.diffusePrimitives};
            for(auto* list:lists)
                if(list && (aliases(list->shapes) || aliases(list->contacts) ||
                   (list->surfaces && aliases(*list->surfaces)) || (list->atlas && aliases(*list->atlas)))) return false;
        }
    }
    if(!pass.pipeline)
    {
        static const PxU32 code[]={
#include "ParticleIsland.inl"
        };
        if(!pass.create(code,sizeof(code),sizeof(Push),4,sets,2)) return false;
    }
    PxArray<PxU32> coupled;
    particleEventBarrier(cmd);
    if(!batch.prepareEntries(cmd,pass.ctx,leaves,count,input.status,entries,count,coupled)) return false;
    auto abort=[&]() {
        PxU32 ignored;
        batch.complete(false,ignored);
        return false;
    };
    p={info.total,info.start,input.capacity,info.outputBase,info.pgs,0,0};
    leader=&batch.systems[coupled[0]]->simulation;
    particleEventBarrier(cmd);
    vkCmdFillBuffer(cmd,table->bodies.handle,0,4*table->bodyWords(input.capacity,info.total,0),0);
    const Buffer* setup[]={&table->bodies,&input.scene,&input.frames,&input.status};
    pass.updateBindings(setup,4);
    dispatch(0);
    auto& sums=leader->rigid.sums;
    if(!leader->ensure(sums,ParticleBodyIteration::sumWords(info.total))) return abort();
    const ParticleBodyIteration scratch={Buffer(),sums};
    const Buffer* read[]={&table->bodies,&input.bodies,&input.velocities,&input.status};
    const Buffer* apply[]={&table->bodies,&leader->rigid.sums,&input.velocities,&input.status};
    pass.updateBindings(read,4,sets[0]);
    pass.updateBindings(apply,4,sets[1]);
    // All systems read one snapshot. None owns the final rigid velocity.
    for(auto* b:batch.systems)
    {
        auto& sim=b->simulation;
        if(!sim.beginConstraints(cmd,sim.prepared.constraints?&scratch:nullptr,false)) return abort();
    }
    if(!solver.solveContactIsland(positions,velocities,substeps,trees,this)) return abort();
    return true;
}

bool ParticleIsland::iterate(PxU32 index)
{
    dispatch(1);
    leader->resetBodySums(batch.target);
    for(auto* b:batch.systems)
        if(!b->simulation.iterateConstraints(batch.target,index)) return false;
    dispatch(2);
    return true;
}

bool ParticleIsland::finishIterations()
{
    for(auto* b:batch.systems) if(!b->simulation.endConstraints(batch.target)) return false;
    for(auto* b:batch.systems) if(!b->simulation.advance(batch.target)) return false;
    for(auto* b:batch.systems) if(!b->simulation.integrate(batch.target)) return false;
    for(auto* b:batch.systems) if(!b->publish(batch.target)) return false;
    particleEventBarrier(batch.target);
    return true;
}
} }
