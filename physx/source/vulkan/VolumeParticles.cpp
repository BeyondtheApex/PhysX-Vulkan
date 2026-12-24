// SPDX-License-Identifier: Apache-2.0
#include "VolumeParticles.h"
#include "NpDeformableVolume.h"
#include "NpPBDParticleSystem.h"
#include "NpScene.h"

namespace physx { namespace vk {
namespace {
bool valid(const ParticleFem& s)
{
    if(!s.step || !s.ordered || !s.state || !s.metadata) return false;
    const auto& g=s.step->grid;
    // The solver reads phases as uint4 from the sorted view, including
    // when capacity is not divisible by four. Metadata uses scalar words.
    const PxU64 sortedRows=4ull*g.capacity+(g.capacity+3ull)/4;
    const PxU64 metaWords=1ull+g.capacity+g.groups+PxU64(g.materials)*g.materialStride;
    return g.materialStride && g.materials && g.groups && s.active<=g.capacity &&
           s.ordered->size/16>=sortedRows && s.state->size>=64ull*g.capacity &&
           s.metadata->size/4>=metaWords;
}
}
VolumeParticles::~VolumeParticles()
{
    for(auto& m:models) m.destroy(ctx.device);
    rows.destroy(ctx.device);
}

bool VolumeParticles::prepare(VkCommandBuffer cmd,const VolumePairs::Body* bodies,PxU32 count,const VolumeTime& time,
                              const ParticleFem* systems,PxU32 num)
{
    batches.clear();
    if(!count || !num) return true;
    if(!bodies || !systems || !systems[0].actor) return false;
    auto* scene=systems[0].actor->getNpScene();
    if(!scene || !scene->getFilterShader()) return false;
    const auto shader=scene->getFilterShader();
    const PxU32 limit=scene->getGpuDynamicsConfig().maxDeformableVolumeContacts;
    PxU64 possible=0;
    PxU32 maxFaces=0,maxActive=0;
    PxArray<PxU8> packed;
    if(!packed.resize(count,0) || (models.size()<count && !models.resize(count,Buffer{}))) return false;
    for(PxU32 j=0;j<num;++j)
    {
        const auto& s=systems[j];
        if(!s.active) continue;
        if(!s.actor || s.actor->getNpScene()!=scene || !valid(s)) return false;
        for(PxU32 i=0;i<count;++i)
        {
            const auto& b=bodies[i];
            if(!b.actor || b.actor->getNpScene()!=scene || !b.actor->getShape()) return false;
            PxPairFlags flags;
            const auto result=shader(PxFilterObjectType::ePARTICLESYSTEM,s.actor->getSimulationFilterData(),
                                     PxFilterObjectType::eDEFORMABLE_VOLUME,b.actor->getShape()->getSimulationFilterData(),
                                     flags,scene->getFilterShaderData(),scene->getFilterShaderDataSize());
            if(result&(PxFilterFlag::eCALLBACK|PxFilterFlag::eNOTIFY)) return false;
            if((result&(PxFilterFlag::eSUPPRESS|PxFilterFlag::eKILL)) || !flags) continue;
            if(flags!=PxPairFlag::eCONTACT_DEFAULT || !b.tree || !b.next || !b.work ||
               b.tree->tetCount()!=b.faces || b.tree->vertexCount()!=b.collision ||
               b.next->size<16*(2ull*b.vertices+b.collision) || b.work->size<16*(1+2ull*b.vertices))
                return false;
            if(!packed[i] && !packVolumePoint(ctx,models[i],b)) return false;
            packed[i]=1;
            maxActive=PxMax(maxActive,s.active);
            maxFaces=PxMax(maxFaces,b.faces);
            possible=PxMin<PxU64>(limit,possible+PxU64(b.faces)*s.active);
            if(!batches.pushBack(Batch{j,i,{}})) return false;
        }
    }
    const PxU32 size=batches.size();
    if(!size) return true;
    if(size>PX_MAX_U32/12) return false;
    // One device append stream. The staging positions are consumed only
    // during preparation, then reused for per-particle Jacobi reductions.
    const PxU64 contacts=1+2ull*size,scratch=contacts+5*possible,masks=scratch+maxActive;
    const PxU64 bytes=16*(masks+(maxFaces+3ull)/4);
    if(bytes>rows.size)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false,true)) return false;
        rows.destroy(ctx.device);
        rows=next;
    }
    static const PxU32 findCode[]={
#include "VolumeParticleFind.inl"
    };
    static const PxU32 solveCode[]={
#include "VolumeParticleSolve.inl"
    };
    if(queries.size()<size)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(size,VK_NULL_HANDLE) ||
           !find.create(findCode,sizeof(findCode),sizeof(VolumePointFind),4,next.begin(),size)) return false;
        queries.swap(next);
    }
    if(sets.size()<3*size)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(3*size,VK_NULL_HANDLE) ||
           !response.create(solveCode,sizeof(solveCode),sizeof(Solve),4,next.begin(),3*size)) return false;
        sets.swap(next);
    }
    particleEventBarrier(cmd);
    vkCmdFillBuffer(cmd,rows.handle,0,16,0);
    for(PxU32 i=0;i<size;++i)
    {
        auto& pair=batches[i];
        const auto& b=bodies[pair.volume];
        const auto& tree=*b.tree;
        const auto& model=models[pair.volume];
        const auto& s=systems[pair.system];
        const auto& step=*s.step;
        const auto& g=step.grid;
        const Buffer* search[]={&tree.topology(),&tree.boxes(),b.next,&rows};
        const Buffer* mapping[]={&model,b.next,b.work,&rows};
        const Buffer* solveInputs[]={s.metadata,s.ordered,b.work,&rows};
        const Buffer* reduction[]={s.metadata,s.ordered,s.state,&rows};
        find.updateBindings(search,4,queries[i]);
        response.updateBindings(mapping,4,sets[3*i]);
        response.updateBindings(solveInputs,4,sets[3*i+1]);
        response.updateBindings(reduction,4,sets[3*i+2]);
        if(!i || pair.system!=batches[i-1].system)
        {
            const VkBufferCopy pos={0,16*scratch,16ull*s.active};
            vkCmdCopyBuffer(cmd,s.ordered->handle,rows.handle,1,&pos);
        }
        const VkBufferCopy hints={4*(5ull*b.tets+b.faces+b.entries),16*masks,4ull*b.faces};
        vkCmdCopyBuffer(cmd,model.handle,rows.handle,1,&hints);
        particleEventBarrier(cmd);
        const float rest=b.actor->getShape()->getRestOffset();
        const float distance=b.distance+step.contactDistance,thickness=rest+step.shapeRestOffset;
        const float dt=step.iterations.dt,bias=step.iterations.coefficient;
        if(!PxIsFinite(distance) || distance<0.f || !PxIsFinite(thickness) || !(dt>0.f)) return false;
        const float scale=time.positionIterations?bias*(1.f/dt):bias/dt;
        if(!PxIsFinite(scale*dt)) return false;
        const PxU32 groups=(s.active+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
        VolumePointFind p={b.vertices,b.collision,b.faces,tree.nodeCount(),tree.slotCount(),0,s.active,width*128,
                           0,1+2*i,PxU32(possible),PxU32(contacts),PxU32(scratch),0,PxU32(masks),distance,thickness,0,0};
        find.bind(cmd,queries[i]);
        vkCmdPushConstants(cmd,find.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        particleEventBarrier(cmd);
        p.stage=1;
        vkCmdPushConstants(cmd,find.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,1,1,1);
        particleEventBarrier(cmd);
        pair.params={b.vertices,b.tets,b.faces,b.entries,0,p.header,p.contacts,0,
                     g.capacity,s.active,g.groups,g.materials,g.materialStride,p.positions,p.row,rest,scale*dt};
        process(cmd,i,0);
        process(cmd,i,1);
    }
    process(cmd,0,4);
    return true;
}

void VolumeParticles::process(VkCommandBuffer cmd,PxU32 i,PxU32 stage)
{
    Solve p=batches[i].params;
    p.stage=stage;
    response.bind(cmd,sets[3*i+(stage==0?0:stage==3?2:1)]);
    vkCmdPushConstants(cmd,response.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    if(stage==4) vkCmdDispatch(cmd,1,1,1);
    else if(stage==3) vkCmdDispatch(cmd,p.row/128,(p.active+p.row-1)/p.row,1);
    else vkCmdDispatchIndirect(cmd,rows.handle,16ull*(p.header+1));
    particleEventBarrier(cmd);
}

bool VolumeParticles::solve(VkCommandBuffer cmd,PxU32 iteration)
{
    PX_UNUSED(iteration);
    if(!active()) return true;
    particleEventBarrier(cmd);
    for(PxU32 i=0;i<batches.size();++i)
    {
        const auto& pair=batches[i];
        if(!i || pair.system!=batches[i-1].system)
        {
            vkCmdFillBuffer(cmd,rows.handle,16ull*pair.params.scratch,16ull*pair.params.active,0);
            particleEventBarrier(cmd);
        }
        process(cmd,i,2);
        if(i+1==batches.size() || pair.system!=batches[i+1].system) process(cmd,i,3);
    }
    process(cmd,0,4);
    return true;
}
} }
