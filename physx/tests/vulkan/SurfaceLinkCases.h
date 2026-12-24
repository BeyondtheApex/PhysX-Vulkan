// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "FemLinkShared.h"
#ifndef TEST_CUDA
#include <PxVulkanDeformableSurface.h>
#endif

#pragma warning(push)
#pragma warning(disable:4505)
#include "SurfacePinCases.h"
#pragma warning(pop)

namespace {
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    PxArticulationLink *root=nullptr,*child=nullptr,*tip=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxDeformableElementFilter *mask=nullptr,*duplicate=nullptr;
    PxDeformableSurface *surface=nullptr,*other=nullptr;
    PxMaterial* contact=nullptr;
    ~World()
    {
        PX_RELEASE(duplicate);
        PX_RELEASE(mask);
        PX_RELEASE(rigid);
        PX_RELEASE(tree);
        PX_RELEASE(other);
        PX_RELEASE(surface);
        PX_RELEASE(contact);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableSurfaceDataFlag;
struct Snapshot
{
    PxVec4 surface[9],reports[2];
    bool transfer(Context& ctx,PxDeformableSurface& cloth,bool upload)
    {
#ifdef TEST_CUDA
        PxScopedCudaLock lock(ctx);
        auto copy=[&](PxVec4* device,PxVec4* host,PxU32 n)
        {
            const auto addr=reinterpret_cast<CUdeviceptr>(device);
            auto* driver=ctx.getCudaContext();
            return device && !(upload?driver->memcpyHtoD(addr,host,n*16):driver->memcpyDtoH(host,addr,n*16));
        };
        if(!copy(cloth.getPositionInvMassBufferD(),surface,3) ||
           !copy(cloth.getVelocityBufferD(),surface+3,3) ||
           !copy(cloth.getRestPositionBufferD(),surface+6,3)) return false;
        if(upload) cloth.markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanSurfaceHostData v={surface,surface+3,surface+6,3};
        if(upload) return PxUploadVulkanSurfaceData(cloth,v,V::eALL);
        return PxDownloadVulkanSurfaceData(cloth,v,V::eALL);
#endif
    }
    bool report(PxDeformableSurface& cloth)
    {
        const auto b=cloth.getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,cloth.getWakeCounter());
        reports[1]=PxVec4(b.maximum,cloth.isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==11*16,"Canonical body state");

// Mode bits select TGS, enabled contacts, a hit on the child,
// prismatic motion, a separate dynamic, fixed base, a rigid impact,
// two link hits, a rigid hit on the cloth, eccentric friction and
// per-iteration external forces. Bits 11 and 12 mask the chosen link
// and duplicate the filter. Modes 0 and 1 suppress contacts.
enum : PxU32
{
    SecondSurface=8192, Kinematic=16384, ThirdLink=32768,
    DisableSelf=65536, SharedVertex=131072
};
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return a.word0||b.word0?PxFilterFlag::eSUPPRESS:PxFilterFlag::eDEFAULT;
}

bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    if(!setupPinnedSurface(sdk,*w.surface,*w.scene,(mode&512)?4:0,s.surface,6)) return false;
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.tree) return false;
    w.tree->setSolverIterationCounts(4,1);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,(mode&32)!=0);
    w.tree->setArticulationFlag(PxArticulationFlag::eDISABLE_SELF_COLLISION,(mode&DisableSelf)!=0);
    const float distance=(mode&SecondSurface)?1.5f:(mode&128)?.375f:1.f;
    const PxVec3 center=(mode&SharedVertex)?PxVec3(-.0625f,0,-.13671875f):
                        PxVec3((mode&128)?.125f:(mode&4)?-.75f:.25f,.25f,-.15234375f);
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
        if(mode&512) sphere->setLocalPose(PxTransform(PxVec3(.03125f,-.0625f,0)));
        // Both closest points are the origin, with independent contact normals.
        if((mode&SharedVertex) && link==w.child)
            sphere->setLocalPose(PxTransform(PxVec3(.0625f-distance,-.0625f,0)));
        bool attached=link->attachShape(*sphere);
        sphere->release();
        if(!attached) return false;
    }
    auto* joint=w.child->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.5f*distance,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.5f*distance,0,0)));
    const bool prismatic=(mode&8)!=0;
    joint->setJointType(prismatic?PxArticulationJointType::ePRISMATIC:PxArticulationJointType::eREVOLUTE);
    const auto axis=prismatic?PxArticulationAxis::eZ:PxArticulationAxis::eSWING1;
    joint->setMotion(axis,PxArticulationMotion::eFREE);
    joint->setJointVelocity(axis,.125f);
    if(mode&ThirdLink)
    {
        // Place the grandchild under the root. The non-adjacent links
        // overlap by 1/128, independently of the cloth contact.
        const PxVec3 offset(0,0,-.2421875f);
        w.tip=w.tree->createLink(w.child,PxTransform(center+offset));
        if(!w.tip || !PxRigidActorExt::createExclusiveShape(*w.tip,PxSphereGeometry(.125f),*w.contact))
            return false;
        w.tip->setMass(1.f);
        w.tip->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        auto* slide=w.tip->getInboundJoint();
        slide->setParentPose(PxTransform(offset-PxVec3(distance,0,0)));
        slide->setChildPose(PxTransform(PxIdentity));
        slide->setJointType(PxArticulationJointType::ePRISMATIC);
        slide->setMotion(PxArticulationAxis::eZ,PxArticulationMotion::eFREE);
        slide->setJointVelocity(PxArticulationAxis::eZ,.25f);
    }
    if(!w.scene->addArticulation(*w.tree)) return false;
    if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3((mode&512)?.125f:0,0,.25f));
    if(mode&16)
    {
        const PxVec3 location=(mode&64)?PxVec3(.25f,.25f,-.39453125f):
                              (mode&256)?PxVec3(.625f,.125f,-.15234375f):PxVec3(3,0,0);
        w.rigid=sdk.createRigidDynamic(PxTransform(location));
        if(!w.rigid) return false;
        auto* sphere=sdk.createShape(PxSphereGeometry(.125f),*w.contact,true);
        if(!sphere) return false;
        const bool attached=w.rigid->attachShape(*sphere);
        sphere->release();
        if(!attached) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        if(mode&Kinematic) w.rigid->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        else w.rigid->setLinearVelocity(PxVec3(0,0,.125f));
        if(!w.scene->addActor(*w.rigid)) return false;
    }
    return true;
}
}
