// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsBodies.h"
#include <vulkan/vulkan.h>

namespace physx {
class NpDeformableSurface;
class NpScene;
namespace vk {
class SceneArticulations;
class SceneSDF;
class SceneVolumes;
struct SceneParticles;
class VolumeIsland;
class SceneSurfaces final : public IslandIterations
{
    VolumeIsland* bridge=nullptr;
    VkCommandBuffer target=VK_NULL_HANDLE;
    bool dynamic=false;
    SceneVolumes* coupledVolumes=nullptr;
    SceneParticles* coupledParticles=nullptr;
    VolumeIsland* activeBridge=nullptr;
    void beforeInternal() override {}
    bool iterate(PxU32) override;
    bool finishIterations() override;
    struct Frame;
    struct Group;
    Frame* deferredSweep=nullptr;
    bool recorded=false;
    Group* group=nullptr;
    Frame* frame=nullptr;
public:
    PxU32 peakContacts=0;
    static constexpr PxU32 ContactOverflow=0x4000u; // SurfacePins.slang
    explicit SceneSurfaces(SceneSDF& fields):atlas(fields) {}
    SceneSDF& atlas;
    bool recordFields(VkCommandBuffer cmd);
    SceneSurfaces(const SceneSurfaces&)=delete;
    SceneSurfaces& operator=(const SceneSurfaces&)=delete;
    ~SceneSurfaces();
    void remove(NpDeformableSurface&);
    bool capture(NpScene&,NpDeformableSurface&,bool tgs,float dt,bool dynamicBodies);
    bool hasSweep() const { return deferredSweep!=nullptr; }
    bool recordSweep(VkCommandBuffer cmd);
    bool finishSweep();
    bool hasDynamics() const { return active() && dynamic; }
    bool pending() const { return target!=VK_NULL_HANDLE; }
    PxU32 positionIterations() const;
    bool couple(TgsBodies&,PxU32 positions,PxU32 velocities,bool forces,SceneVolumes* volumes,
                SceneParticles* particles=nullptr,bool standalone=false,SceneArticulations* links=nullptr,
                const Buffer* prescribedStatus=nullptr,PxU32 nodes=0,bool frictionEveryIteration=false);
    bool registered() const { return frame || group; }
    bool active() const;
    bool run(PxU32& error,SceneVolumes* volumes=nullptr);
};
} }
