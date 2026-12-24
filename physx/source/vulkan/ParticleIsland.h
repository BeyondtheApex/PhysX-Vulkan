// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodies.h"
#include "ParticleBindings.h"

namespace physx { namespace vk {
class SceneArticulations;
// Drive the same PGS/TGS frame as rigid contacts and joints. The caller
// owns the upload and fence, as for ParticleBatch. The table is scratch.
class ParticleIsland final : private IslandIterations
{
    friend struct SceneParticles;
    ComputePass pass;
    VkDescriptorSet sets[2]={};
    struct Push { PxU32 total,start,capacity,outputBase,pgs,width,stage; } p={};
    ParticleBatch batch;
    ParticleSimulation* leader=nullptr;
    ComputePass linkPass;
    VkDescriptorSet mergeSet=VK_NULL_HANDLE;
    bool publish();
    SceneArticulations* links=nullptr;
    bool standalone=false,pendingLinks=false,deferred=false;
    PxU32 positionEnd=0,velocityEnd=0;
    void beforeInternal() override;
    void linkDispatch(PxU32 stage);
    void dispatch(PxU32 stage);
    bool iterate(PxU32 index) override { return iterate(index,false); }
    bool iterate(PxU32 index,bool stageLinks);
    bool finishIterations() override;
public:
    explicit ParticleIsland(Context& ctx):pass(ctx),linkPass(ctx) {}
    // Call after TgsBodies::initialize with a FrameStream. On recording
    // failure discard cmd. Otherwise call complete exactly once.
    bool record(TgsBodies&,const Buffer& leaves,const ParticleBatch::Entry*,PxU32 count,
                PxU32 positions,PxU32 velocities,bool substeps,const ArticulationIterations* trees=nullptr,
                SceneArticulations* scene=nullptr,const Buffer* prescribedStatus=nullptr,bool defer=false);
    bool complete(bool submitted,PxU32& error) { return batch.complete(submitted,error); }
};
} }
