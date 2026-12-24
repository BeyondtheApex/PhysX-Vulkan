// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeLinkShared.h"

namespace {
// Mode bits select TGS, enabled contacts, a hit on the child,
// prismatic motion, a separate dynamic, fixed base, a rigid impact,
// two link hits, a rigid hit on the volume, eccentric friction and
// per-iteration external forces. Modes 0 and 1 suppress contacts.
inline PxFilterFlags contactFilter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                                  PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return a.word0||b.word0?PxFilterFlag::eSUPPRESS:PxFilterFlag::eDEFAULT;
}

bool makeContactTree(PxPhysics& sdk,World& w,PxU32 mode,const PxVec3& center,float distance,const PxVec3& location)
{
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.tree) return false;
    w.tree->setSolverIterationCounts(4,1);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,(mode&32)!=0);
    w.contact=sdk.createMaterial(.25f,.25f,0);
    if(!w.contact) return false;
    w.root=w.tree->createLink(nullptr,PxTransform(center));
    w.child=w.root?w.tree->createLink(w.root,PxTransform(center+PxVec3(distance,0,0))):nullptr;
    if(!w.child) return false;
    w.root->setMass(2.f);
    w.root->setMassSpaceInertiaTensor(PxVec3(.5f,.75f,1.f));
    w.child->setMass(1.f);
    w.child->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
    for(auto* link:{w.root,w.child})
    {
        link->setLinearDamping(0);
        link->setAngularDamping(0);
        auto* sphere=sdk.createShape(PxSphereGeometry(.125f),*w.contact,true);
        if(!sphere) return false;
        if(!(mode&2)) sphere->setSimulationFilterData(PxFilterData(1,0,0,0));
        if(mode&512) sphere->setLocalPose(PxTransform(PxVec3(.03125f,0,-.0625f)));
        bool attached=link->attachShape(*sphere);
        sphere->release();
        if(!attached) return false;
    }
    auto* joint=w.child->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.5f*distance,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.5f*distance,0,0)));
    const bool prismatic=(mode&8)!=0;
    joint->setJointType(prismatic?PxArticulationJointType::ePRISMATIC:PxArticulationJointType::eREVOLUTE);
    const auto axis=prismatic?PxArticulationAxis::eY:PxArticulationAxis::eSWING2;
    joint->setMotion(axis,PxArticulationMotion::eFREE);
    joint->setJointVelocity(axis,.125f);
    if(!w.scene->addArticulation(*w.tree)) return false;
    if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3((mode&512)?.125f:0,.25f,0));
    if(mode&16)
    {
        w.rigid=sdk.createRigidDynamic(PxTransform(location));
        if(!w.rigid) return false;
        auto* sphere=sdk.createShape(PxSphereGeometry(.125f),*w.contact,true);
        if(!sphere) return false;
        const bool attached=w.rigid->attachShape(*sphere);
        sphere->release();
        if(!attached) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        w.rigid->setLinearVelocity(PxVec3(0,0,.125f));
        if(!w.scene->addActor(*w.rigid)) return false;
    }
    return true;
}

inline bool setupContacts(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    const float distance=(mode&128)?.375f:1.f;
    const PxVec3 center((mode&128)?.125f:(mode&4)?-.75f:.25f,-.1171875f,.25f);
    const PxVec3 location=(mode&64)?PxVec3(.25f,-.359375f,.25f):
                          (mode&256)?PxVec3(.625f,-.1171875f,.125f):PxVec3(3,0,0);
    return makeVolume(sdk,w,s,(mode&512)?.25f:0.f) && makeContactTree(sdk,w,mode,center,distance,location);
}
}
