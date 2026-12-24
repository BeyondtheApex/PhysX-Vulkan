// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumePlan.h"

namespace physx {
class NpDeformableVolume;
class NpScene;
namespace vk {

// A volume owns its public arrays. The scene owns the persistent rotations,
// deformation work space and submission resources while the body is active.
class SceneVolumes
{
    struct Frame;
    Frame* frame=nullptr;
public:
    SceneVolumes()=default;
    SceneVolumes(const SceneVolumes&)=delete;
    SceneVolumes& operator=(const SceneVolumes&)=delete;
    ~SceneVolumes();
    bool hasFrame() const { return frame!=nullptr; }
    void remove(NpDeformableVolume& actor);
    bool capture(NpScene&,NpDeformableVolume&,bool tgs,bool substeps,float dt);
    bool run(PxU32& error);
};
} }
