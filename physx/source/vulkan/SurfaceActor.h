// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "SurfaceTopology.h"
#include "foundation/PxArray.h"
#include "PxNodeIndex.h"
#include "foundation/PxBounds3.h"

namespace physx {
class NpDeformableSurface;
namespace Sc { class Scene; }
namespace vk {
class SurfaceElement;
class SurfaceAttachment;
class SurfaceVolumeAttachment;
class SurfacePin;
class VolumeFilter;
bool collectSurfaceFilters(NpDeformableSurface&,PxArray<PxU32>&,PxU64&);
void orphanSurfaceFilters(NpDeformableSurface&);
void bindSurfacePins(NpDeformableSurface&,bool joined);
void orphanSurfacePins(NpDeformableSurface&);
void bindSurfaceAttachments(NpDeformableSurface&,bool joined);
void orphanSurfaceAttachments(NpDeformableSurface&);
class SurfaceActor
{
    PX_NOCOPY(SurfaceActor)
public:
    Context& ctx;
    Buffer fields[3];
    PxBounds3 bounds=PxBounds3::empty();
    PxU32 vertices=0,initialized=0;
    SurfaceElement* element=nullptr;
    bool wakeDirty=true;
    enum Transition { None, Wake, Sleep };
    Transition pending=None,completed=None;
    bool join(Sc::Scene&,NpDeformableSurface&);
    void leave();
    void setWake(float counter);
    void endSimulation();
    bool sleeping() const;
    PxArray<SurfaceAttachment*> links;
    PxArray<SurfaceVolumeAttachment*> volumeLinks;
    PxU64 linkRevision=0;
    PxU32 linkIndex=0;
    PxArray<SurfacePin*> pins;
    // Rest angles, flexural compliance and vertex friction are cooked on
    // insertion. Keep them across single/group solver transitions.
    PxArray<SurfaceMaterial> restMaterials;
    bool flatten=false;
    PxArray<VolumeFilter*> filters;
    PxU64 filterRevision=0;
    PxNodeIndex node() const;
    PxU32 connect(PxNodeIndex);
    void disconnect(PxU32);
    explicit SurfaceActor(Context& context):ctx(context){ ctx.acquireReference(); }
    ~SurfaceActor(){ detach(); ctx.release(); }
    bool attach(PxU32 n);
    void detach();
    bool transfer(VkCommandBuffer,const Buffer& packed,PxU32 mask,bool gather) const;
};
} }
