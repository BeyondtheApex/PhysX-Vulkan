// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeMotion.h"
#include "PxDeformableAttachment.h"

namespace physx {
class NpDeformableVolume;
class PxRigidActor;
namespace vk {
class VolumeAnchor;
PxDeformableAttachment* createVolumeAnchor(const PxDeformableAttachmentData&);
void bindRigidAnchors(PxRigidActor&,bool joined);
void bindVolumeAnchors(NpDeformableVolume&);
void orphanVolumeAnchors(NpDeformableVolume&);
void orphanRigidAnchors(PxRigidActor&);

class VolumeAnchors final : public ComputePass
{
    struct Push
    {
        PxU32 n,count,row,stage,tgs,references;
        float dt,bias;
    } p={};
    Buffer pins,upload;
    bool stage(VkCommandBuffer,NpDeformableVolume&);
public:
    using ComputePass::ComputePass;
    ~VolumeAnchors() { pins.destroy(device); upload.destroy(device); }
    void complete(NpDeformableVolume&);
    PxU64 collect(NpDeformableVolume&);
    bool prepare(VkCommandBuffer,NpDeformableVolume&,const Buffer& state,const Buffer& work,const VolumeTime&,PxU32 refs);
    bool active() const { return p.count!=0; }
    void dispatch(VkCommandBuffer,PxU32 stage);
};
} }
