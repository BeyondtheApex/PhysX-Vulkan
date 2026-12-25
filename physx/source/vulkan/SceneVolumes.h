// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePairs.h"
#include "VolumeIsland.h"
#include "SurfaceLinks.h"
#include "SurfaceVolumeContacts.h"

namespace physx {
class NpDeformableVolume;
class NpScene;
class PxsContext;
namespace IG { class SimpleIslandManager; }
class PxDeformableVolume;
namespace vk {

// A volume owns its public arrays. The scene owns the persistent rotations,
// deformation work space and submission resources while the body is active.
class VolumeTetPairs;
class SurfaceVolumeLinks;
struct SceneParticles;
class VolumeParticles;
class SceneVolumes : private IslandIterations
{
    struct Frame;
    // Ownership is independent of this step's dense list of active volumes.
    PxArray<Frame*> members,frames;
    PxArray<VolumePairs::Body> bodies;
    PxArray<VolumePairs::Edge> edges;
    PxArray<VolumeRigid::Shape> shapes;
    VolumeTetPairs* tetPairs=nullptr;
    SurfaceVolumeLinks* surfaceLinks=nullptr;
    SurfaceVolumeContacts* surfaceContacts=nullptr;
    PxArray<SurfaceVolumePair> surfacePairs;
    PxU32 mixedCapacity=0;
    bool hasTetPairs=false;
    VolumePairs* pairs=nullptr;
    PxU32 pos=0,vel=0,capacity=0;
    bool prepared=false,broad=false,dynamic=false,inFlight=false,exchange=false,anchored=false,anchorExchange=false;
    SceneParticles* systems=nullptr;
    VolumeParticles* particleContacts=nullptr;
    bool driveParticles=false;
    VolumeIsland* bridge=nullptr;
    VolumeIsland* activeBridge=nullptr; // Borrowed for the duration of beginIterations through finishIterations.
    VkCommandBuffer target=VK_NULL_HANDLE;
    bool beginIterations(VkCommandBuffer,VolumeIsland*);
    void beforeInternal() override {}
    bool iterate(PxU32) override;
    bool finishIterations() override;
    PxU32 rigidCapacity=0;
    bool attach(NpScene&,NpDeformableVolume&);
    bool overflow=false;
    PxU32 peakContacts=0;
public:
    SceneVolumes()=default;
    SceneVolumes(const SceneVolumes&)=delete;
    SceneVolumes& operator=(const SceneVolumes&)=delete;
    ~SceneVolumes();
    bool registered() const { return !members.empty(); }
    bool hasFrame() const { return !frames.empty(); }
    void remove(NpDeformableVolume& actor);
    bool collect(IG::SimpleIslandManager&,PxsContext&,SceneSDF&);
    bool capture(NpScene&,PxDeformableVolume* const*,PxU32,bool tgs,bool substeps,float dt);
    bool exchangesRigid() const { return exchange; }
    bool hasDynamics() const { return prepared && dynamic; }
    bool pending() const { return inFlight; }
    void iterations(PxU32& positions,PxU32& velocities) const
    {
        if(prepared) { positions=PxMax(positions,pos); velocities=PxMax(velocities,vel); }
    }
    bool couple(TgsBodies&,PxU32 positions,PxU32 velocities,bool forces,SceneParticles* particles=nullptr,bool standalone=false,
                SceneArticulations* links=nullptr,const Buffer* prescribedStatus=nullptr,PxU32 nodes=0,
                bool frictionEveryIteration=false);
    bool run(PxU32& error);
    PxU32 contactPeak() const { return peakContacts; }
    bool contactOverflow() const { return overflow; }
    // The surface pool owns the command stream in a mixed island.
    PxU32 positionIterations() const { return pos; }
    PxU32 totalIterations() const { return pos+vel; }
    bool configureRigidIterations(PxU32 positions,PxU32 velocities);
    bool beginSurface(VkCommandBuffer,VolumeIsland*,const SurfaceLinks::Body*,PxU32 count,PxU32 vertices,float dt,Buffer&,Buffer&,SceneParticles* particles);
    bool linked() const;
    PxU32 surfaceContactCount() const
    {
        return hasSurfaceContacts() && surfaceContacts ? surfaceContacts->contactCount() : 0;
    }
    bool hasSurfaceContacts() const { return !surfacePairs.empty(); }
    bool solveSurface(PxU32 i);
    bool finishSurface() { return finishIterations(); }
    bool validate(PxU32& error);
    bool publish(VkCommandBuffer cmd);
    void commit();
};
} }
