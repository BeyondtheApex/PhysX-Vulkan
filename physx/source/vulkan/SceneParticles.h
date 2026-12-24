// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleActor.h"
#include "ParticleIsland.h"

namespace physx {
namespace IG { class IslandSim; }
class NpScene;
class PxsContext;
class PxsContactManager;
class PxPBDParticleSystem;
namespace vk {
void detachVolume(PxPBDParticleSystem&);
class SceneMeshes;
class SceneSDF;
class SceneArticulations;
struct SceneParticles
{
    PxArray<ParticleActor*> systems;
    Context& ctx;
    SceneMeshes& cache;
    SceneSDF& sdf;
    bool needsAtlas=false,hasLinks=false;
    ParticleBatch batch;
    ParticleIsland island;
    Buffer table,prescribed;
    PxArray<ParticleBatch::Entry> entries;
    const PxU32 limit;
    bool contacts=false,needsPrediction=false,predicted=false,inFlight=false;
    SceneParticles(Context& device,SceneMeshes& meshes,SceneSDF& atlas,PxU32 maxContacts):ctx(device),cache(meshes),sdf(atlas),island(device),limit(maxContacts) {}
    ~SceneParticles() { cancel(); table.destroy(ctx.device); prescribed.destroy(ctx.device); }
    bool collect(const PxsContactManager&,PxsContext&);
    bool configure(const Buffer& status,const PxVec3&,float,bool,bool);
    bool begin(ComputePass&,const Buffer&);
    bool predict(ComputePass&,const Buffer&,const Buffer&,const PxVec3&,float,bool,bool);
    bool bind(PxU32 nodes,PxU32 slots,const IG::IslandSim* sim=nullptr,PxU32 links=0);
    bool couple(TgsBodies&,const Buffer&,const Buffer&,const PxVec3&,float,bool,bool,PxU32,PxU32,SceneArticulations&,const IG::IslandSim*,bool);
    bool publishLinks(VkCommandBuffer);
    bool post(VkCommandBuffer);
    bool complete(bool,const Buffer&,PxU32&);
    void cancel();
    PxU32 positions=0,velocities=0;
    // Snapshot after syncMaterialEvents, before starting any worker tasks.
    bool capture(NpScene&,PxPBDParticleSystem* const*,PxU32,bool rigid);
    bool run(ComputePass&,const IG::IslandSim&,const Buffer& leaves,const Buffer& status,const PxVec3& gravity,
             float dt,bool tgs,bool substeps,PxU32& error);
};
} }
