// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePairs.h"

namespace physx {
class NpDeformableVolume;
class NpScene;
namespace IG { class SimpleIslandManager; }
class PxDeformableVolume;
namespace vk {

// A volume owns its public arrays. The scene owns the persistent rotations,
// deformation work space and submission resources while the body is active.
class SceneVolumes
{
    struct Frame;
    PxArray<Frame*> frames;
    PxArray<VolumePairs::Body> bodies;
    PxArray<VolumePairs::Edge> edges;
    VolumePairs* pairs=nullptr;
    PxU32 pos=0,vel=0,capacity=0;
    bool prepared=false;
    bool attach(NpScene&,NpDeformableVolume&);
public:
    SceneVolumes()=default;
    SceneVolumes(const SceneVolumes&)=delete;
    SceneVolumes& operator=(const SceneVolumes&)=delete;
    ~SceneVolumes();
    bool hasFrame() const { return !frames.empty(); }
    void remove(NpDeformableVolume& actor);
    bool collect(IG::SimpleIslandManager&);
    bool capture(NpScene&,PxDeformableVolume* const*,PxU32,bool tgs,bool substeps,float dt);
    bool run(PxU32& error);
};
} }
