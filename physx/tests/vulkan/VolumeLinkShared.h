// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "FemLinkShared.h"
#include <extensions/PxDeformableVolumeExt.h>
#ifndef TEST_CUDA
#include <PxVulkanDeformableVolume.h>
#endif

namespace {
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    PxArticulationLink *root=nullptr,*child=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxMaterial* contact=nullptr;
    PxDeformableAttachment *anchor=nullptr,*second=nullptr;
    PxDeformableVolume* volume=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxDeformableVolumeMaterial* material=nullptr;
    PxShape* shape=nullptr;
    ~World()
    {
        PX_RELEASE(second);
        PX_RELEASE(anchor);
        PX_RELEASE(rigid);
        PX_RELEASE(tree);
        PX_RELEASE(contact);
        PX_RELEASE(volume);
        PX_RELEASE(shape);
        PX_RELEASE(material);
        PX_RELEASE(asset);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableVolumeDataFlag;
struct Snapshot
{
    PxVec4 volume[16],reports[2];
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
        if(!copy(w.volume->getSimPositionInvMassBufferD(),volume,4) ||
           !copy(w.volume->getSimVelocityBufferD(),volume+4,4) ||
           !copy(w.volume->getPositionInvMassBufferD(),volume+8,4) ||
           !copy(w.volume->getRestPositionBufferD(),volume+12,4)) return false;
        if(upload) w.volume->markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanVolumeHostData v={volume,volume+4,volume+8,volume+12,4,4};
        if(upload) return PxUploadVulkanVolumeData(*w.volume,v,V::eALL);
        return PxDownloadVulkanVolumeData(*w.volume,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        const auto b=w.volume->getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,w.volume->getWakeCounter());
        reports[1]=PxVec4(b.maximum,w.volume->isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==18*16,"Canonical body state");

bool makeVolume(PxPhysics& sdk,World& w,Snapshot& s,float friction)
{
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    const PxVec3 p[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 ids[]={0,1,2,3};
    PxTetrahedronMeshDesc t;
    t.points.data=p; t.points.stride=sizeof(PxVec3); t.points.count=4;
    t.tetrahedrons.data=ids; t.tetrahedrons.stride=16; t.tetrahedrons.count=1;
    auto* asset=w.asset=PxCreateDeformableVolumeMesh(params,t,t,PxDeformableVolumeSimulationDataDesc(),insert);
    auto* vm=w.material=sdk.createDeformableVolumeMaterial(1024.f,.25f,friction);
    const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    auto* vs=w.shape=asset && vm?sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&vm,1,true,flags):nullptr;
    const bool volume=vs && w.volume->attachShape(*vs) &&
        w.volume->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
    if(!volume) return false;

    if(!w.scene->addActor(*w.volume)) return false;
    w.volume->setSolverIterationCounts(4,1);
    w.volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    for(PxU32 i=0;i<4;++i)
    {
        s.volume[i]=s.volume[i+8]=PxVec4(p[i],1);
        s.volume[i+4]=PxVec4(PxZero);
        s.volume[i+12]=PxVec4(p[i],0);
    }
    return true;
}

enum class ContactCheck { Rise, UniformFall, LocalImpact };
bool simulate(World& w,Context& ctx,Snapshot& s,Trace& trace,PxU32 frame,PxU32 mode,ContactCheck check=ContactCheck::Rise)
{
    PxU32 status=0;
    if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
       !s.transfer(ctx,w,false) || !s.report(w)) return false;
    if(!frame)
    {
        const float vy=s.volume[4].y;
        std::printf("Mode %u first vy link %.9g volume %.9g\n",mode,((mode&4)?w.child:w.root)->getLinearVelocity().y,vy);
        if((mode&2) && check==ContactCheck::Rise && !(vy>0.f)) return false;
        const bool uniform=vy==s.volume[5].y && vy==s.volume[6].y && vy==s.volume[7].y;
        if(check==ContactCheck::UniformFall && (!uniform || !(vy<0.f))) return false;
        if(check==ContactCheck::LocalImpact && uniform) return false;
    }
    if(!trace.compare(s.volume,16,frame,"volume") || !trace.compare(s.reports,2,frame,"reports")) return false;
    return compareLinkBodies(w,trace,frame);
}
}
