// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeStreams.h"
#include "foundation/PxArray.h"
#include "PxNodeIndex.h"

namespace physx {
class NpDeformableVolume;
namespace Sc { class Scene; }
namespace vk {
class VolumeElement;
class VolumeFilter;
class VolumeAnchor;
class VolumeTetAttachment;
class SurfaceVolumeAttachment;
struct VolumeActor
{
    Context& ctx;
    VolumeStreams streams;
    PxU32 gpuIndex=0xffffffffu;
    float contactDistance=0;
    PxBounds3 bounds=PxBounds3::empty();
    VolumeElement* element=nullptr;
    PxArray<VolumeFilter*> filters;
    PxArray<VolumeAnchor*> anchors;
    PxArray<VolumeTetAttachment*> tetAttachments;
    PxArray<SurfaceVolumeAttachment*> surfaceLinks;
    PxU64 tetRevision=0;
    PxU32 batchIndex=PX_MAX_U32,collisionBase=0,faceBase=0;
    PxU64 filterRevision=0;
    VkDescriptorBufferInfo targets={},stress={};
    bool anchorsDirty=true,wakeDirty=true,singularStress=false;
    enum Transition { None, Wake, Sleep };
    Transition pending=None,completed=None;
    void endSimulation();
    bool join(Sc::Scene& scene,NpDeformableVolume& actor);
    void leave();
    PxNodeIndex node() const;
    PxU32 connect(PxNodeIndex node);
    void disconnect(PxU32 edge);
    void setWake(float counter);
    bool sleeping() const;
    explicit VolumeActor(Context& context):ctx(context),streams(context) {}
};
} }
