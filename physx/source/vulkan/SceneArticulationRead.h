// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"
#include "DirectMass.h"
#include "foundation/PxTransform.h"

namespace physx {
struct PxsBodyCore;
namespace Dy { struct ArticulationJointCore; }
namespace Sc { class ArticulationSim; }
namespace vk {
class SceneArticulations;
class SceneArticulationReadSlot final : public SceneReadPass
{
    friend class SceneArticulationRead;
    struct Params
    {
        PxU32 type,capacity,stride,indices;
        PxU32 output,status,span,nested;
        PxU32 width,bank,items,stage;
        PxU32 attachments;
    };
    bool init();
    bool snapshot(const SceneArticulations&,Params&,const Buffer*&);
    bool record(const SceneArticulations&,const PxVulkanArticulationRead&,Params&);
public:
    explicit SceneArticulationReadSlot(Context& context) : SceneReadPass(context) {}
};

// The registry is shared, but each in-flight read captures its own table.
// A new frame drains the readers before reusing the resident solver banks.
class SceneArticulationRead final : public SceneReadQueue<SceneArticulationReadSlot>
{
    friend class SceneArticulationReadSlot;
    friend class SceneArticulations;
    friend class SceneArticulationWrite;
    friend class SceneArticulationUpdate;
    friend class SceneShapes;
    struct Entry
    {
        Sc::ArticulationSim* owner=nullptr;
        PxU32 slot=PX_MAX_U32;
        bool published=false;
        bool fixedBase=false;
        PxU32 kinematic=0;
        // Start of the committed tree in float4 rows. Valid only when
        // state is present and published is true. Independent of slot.
        PxU32 deviceBase=0;
        PxU32 deviceSpatial=0,deviceFixed=0;
        // Offsets into the last validated download. Only a sleeping
        // transition whose island stayed active can resume these values.
        PxU64 resumeLinks=0,resumeJoints=0;
        PxU64 inserted=0;
    };
    PxArray<Entry> objects;
    const Buffer* state=nullptr;
    DirectMass<const PxsBodyCore*> mass;
    struct Frame { PxTransform local,world; };
    struct Joint { PxTransform parent,child; PxReal maximum[3]; };
    DirectSnapshot<const PxsBodyCore*,Frame> frames;
    DirectSnapshot<const PxsBodyCore*,Joint> joints;
    PxTransform publishWorld(const PxsBodyCore&,const PxTransform&);
    PxVec3 uploadedGravity{PxZero};
    PxU64 generation=0;
    PxU32 pendingMotion=0;
    bool needsUpdate=false;
    PxU32 freeHead=PX_MAX_U32;
    PxArticulationGPUAPIMaxCounts limits;
public:
    explicit SceneArticulationRead(Context& context) : SceneReadQueue(context) {}
    bool hasPendingMotion() const { return pendingMotion!=0; }
    bool track(Sc::ArticulationSim&,bool added);
    void rememberMass(Sc::ArticulationSim&,const PxsBodyCore&);
    void rememberFrame(Sc::ArticulationSim&,const PxsBodyCore&);
    void rememberJoint(Sc::ArticulationSim&,const PxsBodyCore&,const Dy::ArticulationJointCore&);
    void publishProperties(const PxVec3& gravity)
    {
        mass.flush();
        frames.flush();
        joints.flush();
        uploadedGravity=gravity;
        ++generation;
    }
    void publish(Sc::ArticulationSim&,PxU32 slot);
    const PxArticulationGPUAPIMaxCounts& counts() const { return limits; }
    bool nextFrame();
    bool submit(const SceneArticulations&,const PxVulkanArticulationRead&);
};
} }
