// SPDX-License-Identifier: Apache-2.0
#include "SceneParticles.h"
#include "NpPBDParticleSystem.h"
#include "NpScene.h"

namespace physx { namespace vk {
namespace {
bool reject(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan particle simulation rejected: %s.",reason);
    return false;
}
}

bool SceneParticles::capture(NpScene& scene,PxPBDParticleSystem* const* list,PxU32 count,bool rigid)
{
    systems.clear();
    positions=velocities=0;
    if(!systems.reserve(count)) return reject("cannot allocate the system list");
    for(PxU32 i=0;i<count;++i)
    {
        auto& actor=*static_cast<NpPBDParticleSystem*>(list[i]);
        auto& state=actor.vulkan();
        const auto& core=actor.getCore();
        const auto& data=core.getShapeCore().getLLCore();
        if(data.mCallback) return reject("CUDA particle callbacks require Vulkan interop");
        if(rigid && !(data.mFlags&PxParticleFlag::eDISABLE_RIGID_COLLISION))
            return reject("particle-rigid contact response is not yet connected");
        positions=PxMax(positions,PxU32(data.solverIterationCounts)&255u);
        velocities=PxMax(velocities,PxU32(data.solverIterationCounts)>>8);
        if(!state.bindings.size() && !state.callback && !state.previous.hasState) continue;
        auto& view=state.current;
        view={};
        view.system=&actor;
        view.gpuIndex=state.gpuIndex;
        view.context=&state.bindings.context();
        view.nbParticleBuffers=state.bindings.size();
        auto& step=state.step;
        step={};
        if(!state.bindings.sceneCapacity(step.grid.capacity,&view.nbParticles,&view.maxDiffuseParticles))
            return reject("invalid total capacity");
        if(view.nbParticleBuffers && !state.materials.snapshot(scene,state.bindings.context(),step))
            return reject("missing particle material or phase");
        step.shapeRestOffset=core.getRestOffset();
        step.fullAdvection=data.mFlags&PxParticleFlag::eFULL_DIFFUSE_ADVECTION;
        auto& p=state.params;
        p.potentials=view.maxDiffuseParticles!=0;
        p.x=data.gridSizeX;
        p.y=data.gridSizeY;
        p.z=data.gridSizeZ;
        p.contact=data.particleContactOffset;
        p.shapeContactDistance=core.getContactOffset();
        p.solid=data.solidRestOffset;
        p.rest=data.fluidRestOffset;
        p.neighborhoodScale=data.mNeighborhoodScale;
        p.maxNeighbors=data.mMaxNeighborhood;
        p.maxVelocity=data.maxVelocity;
        p.boundaryScale=data.fluidBoundaryDensityScale;
        p.locks=PxU32(data.mLockFlags);
        p.disableSelfCollision=data.mFlags&PxParticleFlag::eDISABLE_SELF_COLLISION;
        p.speculative=data.mFlags&PxParticleFlag::eENABLE_SPECULATIVE_CCD;
        systems.pushBack(&state);
    }
    return true;
}

bool SceneParticles::run(ComputePass& owner,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
                         float dt,bool tgs,bool substeps,PxU32& error)
{
    PxArray<ParticleBatch::Entry> entries;
    if(!entries.reserve(systems.size())) return false;
    bool callbacks=false;
    for(auto* s:systems) if(s->callback) callbacks=true;
    for(auto* s:systems)
    {
        auto& step=s->step;
        step.grid.gx=gravity.x;
        step.grid.gy=gravity.y;
        step.grid.gz=gravity.z;
        if(!s->calibration.configure(step,s->params,dt,positions,velocities,tgs,substeps)) return false;
        auto& v=s->current;
        v.status=status.handle;
        v.neighborStride=v.nbParticles;
        v.maxParticles=step.grid.capacity;
        v.maxNeighborhood=step.maxNeighbors;
        v.gridSizeX=step.grid.x;
        v.gridSizeY=step.grid.y;
        v.gridSizeZ=step.grid.z;
        v.gridCellWidth=step.grid.cell;
        v.particleContactOffset=s->params.contact;
        v.particleContactDistance=step.fluid.radius;
        v.particleContactDistanceInv=1.f/step.fluid.radius;
        v.particleContactDistanceSq=step.fluid.radius*step.fluid.radius;
        v.solidRestOffset=s->params.solid;
        v.fluidRestOffset=s->params.rest;
        v.nbGroups=step.grid.groups;
        v.nbMaterials=step.grid.materials;
        v.materialStride=step.grid.materialStride;
        step.views=&v;
        step.callback=s->callback;
        step.reportConstraints=callbacks;
        if(!v.nbParticleBuffers) continue;
        entries.pushBack(ParticleBatch::Entry{s->bindings,step,entries.size()});
    }
    if(!owner.begin()) return false;
    vkCmdFillBuffer(owner.cmd,status.handle,0,4,0);
    for(auto* s:systems)
    {
        if(!s->callback) continue;
        auto before=s->previous.hasState?s->previous:s->current;
        before.status=status.handle;
        if(!recordParticleEvent(owner.cmd,*s->callback,&PxVulkanParticleSystemCallback::onBegin,before)) return false;
    }
    const bool populated=entries.size()!=0;
    if(populated && !batch.recordIndependent(owner.cmd,owner.ctx,leaves,status,entries.begin(),entries.size())) return false;
    for(auto* s:systems)
    {
        s->current.hasState=true;
        if(s->callback && !recordParticleEvent(owner.cmd,*s->callback,&PxVulkanParticleSystemCallback::onPostSolve,s->current))
        {
            if(populated) batch.complete(false,error);
            return false;
        }
    }
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(owner.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                         0,1,&barrier,0,nullptr,0,nullptr);
    const bool submitted=owner.finish();
    if(populated ? !batch.complete(submitted,error) : !submitted) return false;
    // Only the published shape bounds cross the host boundary for PxActor.
    const auto* words=static_cast<const PxU32*>(leaves.mapped);
    for(auto* s:systems)
    {
        s->previous=s->current;
        if(!s->callback && !s->current.nbParticleBuffers) s->previous={};
        if(!s->current.nbParticleBuffers)
        {
            s->bounds=PxBounds3::empty();
            continue;
        }
        if(words[15]) PxMemCopy(&s->bounds,words+8,sizeof(PxBounds3));
        else s->bounds=PxBounds3::empty();
        words+=16;
    }
    return true;
}
} }
