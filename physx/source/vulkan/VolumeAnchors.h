// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeMotion.h"
#include "foundation/PxHashMap.h"
#include "PxDeformableAttachment.h"

namespace physx {
class NpDeformableVolume;
class PxRigidActor;
namespace vk {
template<class T>
bool validAttachmentSpan(const PxTypedBoundedData<T>& a,PxU32 count)
{
    const PxU32 stride=a.stride?a.stride:sizeof(T);
    return a.count==count && (!count || (a.data && stride>=sizeof(T) && stride%alignof(T)==0 &&
           reinterpret_cast<size_t>(a.data)%alignof(T)==0 && (count-1)<=PX_MAX_U32/stride));
}

// Rigid actors use a single attachment connector list for volumes and surfaces.
class RigidAnchor : public PxDeformableAttachment, public PxUserAllocated
{
public:
    PxRigidActor* rigid=nullptr;
    RigidAnchor():PxDeformableAttachment(PxConcreteType::eDEFORMABLE_ATTACHMENT,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE) {}
    virtual void refresh()=0;
    virtual void disconnect()=0;
};
class VolumeAnchor;
class VolumeIsland;
PxDeformableAttachment* createVolumeAnchor(const PxDeformableAttachmentData&);
void bindRigidAnchors(PxRigidActor&,bool joined);
void bindVolumeAnchors(NpDeformableVolume&,bool joined);
bool dynamicVolumeAnchors(NpDeformableVolume&);
void orphanVolumeAnchors(NpDeformableVolume&);
void orphanRigidAnchors(PxRigidActor&);

class VolumeAnchors final : public ComputePass
{
    struct Push
    {
        PxU32 n,count,row,stage,tgs,references;
        float dt,bias;
        PxU32 iteration,positions,drivers,nodes,slots;
    } p={};
    struct Driver
    {
        PxVec3 center;
        PxU32 locks;
        PxQuat rotation;
        PxVec3 linear;
        PxU32 references;
        PxVec3 angular;
        PxU32 tag;
        PxVec4 translation,angle;
    };
    PxArray<Driver> drivers;
    Buffer pins,upload;
    bool prescribed=false;
    bool stage(VkCommandBuffer,NpDeformableVolume&,PxU64 bytes);
public:
    using ComputePass::ComputePass;
    ~VolumeAnchors() { pins.destroy(device); upload.destroy(device); }
    void complete(NpDeformableVolume&);
    struct Counts
    {
        PxHashMap<PxRigidActor*,PxU32> moving{0};
        PxU32 fixed=0;
    };
    bool collect(NpDeformableVolume&,Counts&);
    bool hasPrescribedMotion() const { return prescribed; }
    bool prepare(VkCommandBuffer,NpDeformableVolume&,const Buffer& state,const Buffer& work,const VolumeTime&,const Counts&,VolumeIsland*);
    bool active() const { return p.count!=0; }
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 iteration=0);
};
} }
