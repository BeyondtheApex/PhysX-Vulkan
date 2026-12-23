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
        if(!state.bindings.size()) continue;
        auto& step=state.step;
        step={};
        if(!state.bindings.sceneCapacity(step.grid.capacity))
            return reject("unsupported diffuse generation or invalid total capacity");
        if(!state.materials.snapshot(scene,state.bindings.context(),step))
            return reject("missing particle material or phase");
        auto& p=state.params;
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
    for(auto* s:systems)
    {
        auto& step=s->step;
        step.grid.gx=gravity.x;
        step.grid.gy=gravity.y;
        step.grid.gz=gravity.z;
        if(!s->calibration.configure(step,s->params,dt,positions,velocities,tgs,substeps)) return false;
        entries.pushBack(ParticleBatch::Entry{s->bindings,step,entries.size()});
    }
    if(!owner.begin()) return false;
    vkCmdFillBuffer(owner.cmd,status.handle,0,4,0);
    if(!batch.recordIndependent(owner.cmd,owner.ctx,leaves,status,entries.begin(),entries.size())) return false;
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(owner.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                         0,1,&barrier,0,nullptr,0,nullptr);
    if(!batch.complete(owner.finish(),error)) return false;
    // Only the published shape bounds cross the host boundary for PxActor.
    const auto* words=static_cast<const PxU32*>(leaves.mapped);
    for(auto* s:systems)
    {
        if(words[15]) PxMemCopy(&s->bounds,words+8,sizeof(PxBounds3));
        else s->bounds=PxBounds3::empty();
        words+=16;
    }
    return true;
}
} }
