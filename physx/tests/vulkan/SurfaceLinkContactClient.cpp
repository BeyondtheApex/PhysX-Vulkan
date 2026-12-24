// SPDX-License-Identifier: Apache-2.0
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
    PxArticulationLink *root=nullptr,*child=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxDeformableElementFilter *mask=nullptr,*duplicate=nullptr;
    PxDeformableSurface* surface=nullptr;
    PxMaterial* contact=nullptr;
    ~World()
    {
        PX_RELEASE(duplicate);
        PX_RELEASE(mask);
        PX_RELEASE(rigid);
        PX_RELEASE(tree);
        PX_RELEASE(surface);
        PX_RELEASE(contact);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableSurfaceDataFlag;
struct Snapshot
{
    PxVec4 surface[9],reports[2];
    bool transfer(Context& ctx,World& w,bool upload)
    {
#ifdef TEST_CUDA
        PxScopedCudaLock lock(ctx);
        auto copy=[&](PxVec4* device,PxVec4* host,PxU32 n)
        {
            const auto addr=reinterpret_cast<CUdeviceptr>(device);
            auto* driver=ctx.getCudaContext();
            return device && !(upload?driver->memcpyHtoD(addr,host,n*16):driver->memcpyDtoH(host,addr,n*16));
        };
        if(!copy(w.surface->getPositionInvMassBufferD(),surface,3) ||
           !copy(w.surface->getVelocityBufferD(),surface+3,3) ||
           !copy(w.surface->getRestPositionBufferD(),surface+6,3)) return false;
        if(upload) w.surface->markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanSurfaceHostData v={surface,surface+3,surface+6,3};
        if(upload) return PxUploadVulkanSurfaceData(*w.surface,v,V::eALL);
        return PxDownloadVulkanSurfaceData(*w.surface,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        const auto b=w.surface->getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,w.surface->getWakeCounter());
        reports[1]=PxVec4(b.maximum,w.surface->isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==11*16,"Canonical body state");

// Mode bits select TGS, enabled contacts, a hit on the child,
// prismatic motion, a separate dynamic, fixed base, a rigid impact,
// two link hits, a rigid hit on the volume, eccentric friction and
// per-iteration external forces. Bit 11 filters the targeted link element. Modes 0 and 1 suppress contacts.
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
    const float distance=(mode&128)?.375f:1.f;
    const PxVec3 center((mode&128)?.125f:(mode&4)?-.75f:.25f,.25f,-.15234375f);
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
        w.rigid->setLinearVelocity(PxVec3(0,0,.125f));
        if(!w.scene->addActor(*w.rigid)) return false;
    }
    return true;
}

static PxDeformableElementFilter* makeMask(PxPhysics& sdk,PxDeformableSurface& cloth,PxRigidActor& rigid,PxU32 side)
{
    PxDeformableElementFilterData d;
    d.actor[side]=&cloth;
    d.actor[1-side]=&rigid;
    const PxU32 index[]={0,0},size[]={1,0};
    d.groupElementCounts[side]={size,8,1};
    d.groupElementIndices[side]={index,8,1};
    return sdk.createDeformableElementFilter(d);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    setupPinnedSurfaceScene(desc,mode,6);
    if(mode&1024) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.surface=sdk.createDeformableSurface(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.surface=PxCreateVulkanDeformableSurface(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.surface || !setup(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    auto* target=(mode&4)?w.child:w.root;
    if(mode&2048)
    {
        w.mask=makeMask(sdk,*w.surface,*target,mode&1);
        if(!w.mask) return false;
        if(mode&4096)
        {
            w.duplicate=makeMask(sdk,*w.surface,*target,1-(mode&1));
            if(!w.duplicate) return false;
        }
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==1) PX_RELEASE(w.duplicate);
        if(frame==2) PX_RELEASE(w.mask);
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,w,false) || !s.report(w)) return false;
        if(!frame)
            std::printf("Mode %u first vz link %.9g surface %.9g\n",mode,target->getLinearVelocity().z,s.surface[3].z);
        if(!trace.compare(s.surface,9,frame,"surface") || !trace.compare(s.reports,2,frame,"reports") ||
           !compareLinkBodies(w,trace,frame)) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,38,39,46,47,18,19,82,83,130,131,274,275,518,519,642,643,
                         1031,1039,2050,2051,2054,2055,2178,2179,2182,2183,6150,6151};
    return linkMain(argc,argv,"SurfaceLinkContact",modes,run);
}
