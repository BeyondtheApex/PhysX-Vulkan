// SPDX-License-Identifier: Apache-2.0
#include "ParticleIsland.h"
#include "SceneArticulations.h"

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

void ParticleIsland::linkDispatch(PxU32 stage)
{
    auto params=links->pass.p;
    params.phase=stage;
    // These two fields are private to this dispatch. No rigid partitions
    // or contact patch indices are changed by particle coupling.
    params.firstPatch=p.capacity;
    params.patchCount=p.total;
    const PxU32 groups=stage==3?1:(((stage==2 || stage==5)?params.trees:params.links)+63)/64;
    const PxU32 rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    params.rowSize=width*64;
    particleEventBarrier(batch.target);
    linkPass.bind(batch.target,stage==3?mergeSet:linkPass.set);
    vkCmdPushConstants(batch.target,linkPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(batch.target,width,rows,1);
    particleEventBarrier(batch.target);
}

bool ParticleIsland::record(TgsBodies& solver,const Buffer& leaves,const ParticleBatch::Entry* entries,
    PxU32 count,PxU32 positions,PxU32 velocities,bool substeps,const ArticulationIterations* trees,
    SceneArticulations* scene,const Buffer* prescribedStatus,bool defer)
{
    deferred=defer;
    pendingLinks=false;
    positionEnd=positions;
    velocityEnd=positions+velocities;
    standalone=prescribedStatus!=nullptr;
    links=scene;
    if((standalone && !links) || (links && (!trees || trees!=scene->iterations() ||
       !scene->linkCount() || !scene->pass.p.local || scene->pass.p.setup!=3))) return false;
    if((!standalone && !solver.hasFrame) || &pass.ctx!=&solver.ctx || batch.target || !entries || !count ||
       !positions || positions>255 || velocities>255) return false;
    const auto& input=solver.island;
    const auto& info=solver.params;
    const bool tgs=standalone?trees->tgs:info.pgs==0;
    const PxU32 nl=links?links->linkCount():0;
    const Buffer& status=standalone?*prescribedStatus:input.status;
    const auto cmd=solver.cmd;
    const ParticleConstraintBatch* table=nullptr;
    for(PxU32 i=0;i<count;++i)
    {
        const auto& step=entries[i].step;
        if((!standalone && (step.grid.dt!=input.dt || step.iterations.dt!=info.gravityDt.w)) ||
           ((step.grid.flags&ParticleGrid::eTGS)!=0)!=tgs ||
           ((step.grid.flags&ParticleGrid::eFORCES_EACH_ITERATION)!=0)!=substeps ||
           step.iterations.positions!=positions || step.iterations.updates!=positions+velocities ||
           step.motion.positionIterations!=(tgs?positions:0)) return false;
        const auto* c=step.constraints;
        if(!c) continue;
        if(c->links!=nl || c->slots<=nl ||
           (!standalone && (c->nodes!=input.capacity || c->slots-nl!=info.total)) ||
           (table && (c->bodies.handle!=table->bodies.handle || c->nodes!=table->nodes || c->slots!=table->slots))) return false;
        table=c;
    }
    if(!table || !table->bodies.handle || table->bodies.size<4*table->bodyWords(table->nodes,table->slots,nl)) return false;
    const Buffer* rigid[]={&status,standalone?nullptr:&input.scene,standalone?nullptr:&input.frames,
                           standalone?nullptr:&input.bodies,standalone?nullptr:&input.velocities,
                           scene?&scene->buffers[SceneArticulations::Links]:nullptr,
                           scene?&scene->buffers[SceneArticulations::Scratch]:nullptr};
    for(const auto* b:rigid)
    {
        if(!b) continue;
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
    if(!standalone && !pass.pipeline)
    {
        static const PxU32 code[]={
#include "ParticleIsland.inl"
        };
        if(!pass.create(code,sizeof(code),sizeof(Push),4,sets,2)) return false;
    }
    if(links && !linkPass.pipeline)
    {
        static const PxU32 code[]={
#include "ParticleLinks.inl"
        };
        if(!linkPass.create(code,sizeof(code),sizeof(ArticulationInertia::Params),4,&mergeSet)) return false;
    }
    PxArray<PxU32> coupled;
    particleEventBarrier(cmd);
    if(!batch.prepareEntries(cmd,pass.ctx,leaves,count,status,entries,count,coupled)) return false;
    auto abort=[&]() {
        PxU32 ignored;
        batch.complete(false,ignored);
        return false;
    };
    if(standalone) p={table->slots-nl,table->slots-nl,table->nodes,0,PxU32(!tgs),0,0};
    else p={info.total,info.start,input.capacity,info.outputBase,info.pgs,0,0};
    leader=&batch.systems[coupled[0]]->simulation;
    auto& sums=leader->rigid.sums;
    if(!leader->ensure(sums,ParticleBodyIteration::sumWords(table->slots))) return abort();
    const ParticleBodyIteration scratch={Buffer(),sums};
    if(!standalone)
    {
        particleEventBarrier(cmd);
        vkCmdFillBuffer(cmd,table->bodies.handle,0,4*table->bodyWords(table->nodes,table->slots,nl),0);
        const Buffer* setup[]={&table->bodies,&input.scene,&input.frames,&status};
        pass.updateBindings(setup,4);
        dispatch(0);
        const Buffer* read[]={&table->bodies,&input.bodies,&input.velocities,&status};
        const Buffer* apply[]={&table->bodies,&sums,&input.velocities,&status};
        pass.updateBindings(read,4,sets[0]);
        pass.updateBindings(apply,4,sets[1]);
    }
    if(links)
    {
        const Buffer* buffers[]={&table->bodies,&scene->buffers[SceneArticulations::Links],&sums,
                                 &scene->buffers[SceneArticulations::Scratch]};
        linkPass.updateBindings(buffers,4);
        buffers[2]=&status;
        linkPass.updateBindings(buffers,4,mergeSet);
        linkDispatch(0);
    }
    // All systems read one snapshot. None owns the final rigid velocity.
    for(auto* b:batch.systems)
    {
        auto& sim=b->simulation;
        if(!sim.beginConstraints(cmd,sim.prepared.constraints?&scratch:nullptr,false)) return abort();
    }
    if(standalone || deferred) return true; // SceneParticles drives the tree-only schedule.
    if(!solver.solveContactIsland(positions,velocities,substeps,trees,this)) return abort();
    return true;
}

void ParticleIsland::beforeInternal()
{
    if(!pendingLinks) return;
    linkDispatch(2);
    pendingLinks=false;
}

bool ParticleIsland::iterate(PxU32 index,bool stageLinks)
{
    if(!standalone) dispatch(1);
    if(links)
    {
        // Include both the final mixed partition and internal constraints.
        if(!links->pass.recordOutputVelocity(batch.target)) return false;
        linkDispatch(1);
    }
    leader->resetBodySums(batch.target);
    for(auto* b:batch.systems)
        if(!b->simulation.iterateConstraints(batch.target,index,deferred)) return false;
    if(!standalone) dispatch(2);
    if(links)
    {
        // The first PGS partition reads the prior solver velocity. Raw
        // particle impulses join the rigid impulses after that partition.
        // The final position/velocity pass and TGS flush before advancing.
        // FEM performs its first pushImpulse in this iteration. Stage
        // particle impulses when the FEM bridge owns that propagation.
        pendingLinks=!deferred && p.pgs && links->pass.dynamicCount && !links->schedule.split &&
                     index+1!=positionEnd && index+1!=velocityEnd;
        if(!pendingLinks) linkDispatch(stageLinks?5:2);
    }
    return true;
}

bool ParticleIsland::finishIterations()
{
    if(pendingLinks) return false;
    for(auto* b:batch.systems) if(!b->simulation.endConstraints(batch.target)) return false;
    for(auto* b:batch.systems) if(!b->simulation.advance(batch.target)) return false;
    for(auto* b:batch.systems) if(!b->simulation.integrate(batch.target)) return false;
    return deferred || links || publish();
}

bool ParticleIsland::publish()
{
    if(links) linkDispatch(3);
    for(auto* b:batch.systems) if(!b->publish(batch.target)) return false;
    particleEventBarrier(batch.target);
    return true;
}
} }
