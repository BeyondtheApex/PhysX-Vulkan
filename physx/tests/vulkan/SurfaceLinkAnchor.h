// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "FemLinkShared.h"

namespace {
template<class World>
PxDeformableAttachment* attachSurfaceLink(PxPhysics& sdk,World& w,PxRigidActor* actor,bool triangle,bool reverse,PxU32 vertex)
{
    const PxU32 a=reverse?1u:0u,b=1-a;
    const PxVec4 weights(.5f,.25f,.25f,0);
    const PxVec3 point=triangle?PxVec3(.25f,.25f,0):vertex?PxVec3(1,0,0):PxVec3(PxZero);
    const PxVec4 local(actor->getGlobalPose().transformInv(point),0);
    PxDeformableAttachmentData d;
    d.actor[a]=w.surface;
    d.actor[b]=actor;
    d.type[a]=triangle?PxDeformableAttachmentTargetType::eTRIANGLE:PxDeformableAttachmentTargetType::eVERTEX;
    d.type[b]=PxDeformableAttachmentTargetType::eRIGID;
    d.indices[a]={&vertex,4,1};
    if(triangle) d.coords[a]={&weights,16,1};
    d.coords[b]={&local,16,1};
    return sdk.createDeformableAttachment(d);
}
}
