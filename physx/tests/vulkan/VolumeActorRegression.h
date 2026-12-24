// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool testVolumeActor(PxPhysics& physics,PxVulkanContext& context,const char** expected=nullptr)
{
    using F=PxDeformableVolumeDataFlag;
    const PxU32 shapes=physics.getNbShapes(),materials=physics.getNbDeformableVolumeMaterials();
    const PxVec3 vertices[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 faces[]={0,2,1,0,1,3,0,3,2,1,2,3};
    PxSimpleTriangleMesh surface;
    surface.points.count=4;
    surface.points.data=vertices;
    surface.points.stride=sizeof(PxVec3);
    surface.triangles.count=4;
    surface.triangles.data=faces;
    surface.triangles.stride=3*sizeof(PxU32);
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    auto* asset=PxDeformableVolumeExt::createDeformableVolumeMesh(params,surface,4,physics.getPhysicsInsertionCallback());
    auto* actor=PxCreateVulkanDeformableVolume(physics,context);
    auto* other=PxCreateVulkanDeformableVolume(physics,context);
    auto* mat=physics.createDeformableVolumeMaterial(900,.25f,.1f);
    auto* replacement=physics.createDeformableVolumeMaterial(800,.3f,.2f);
    PxShape* shape=nullptr;
    const auto run=[&](){
        if(!asset || !actor || !other || !mat || !replacement) return false;
        const auto& fixed=static_cast<const PxDeformableVolume&>(*actor);
        VkDescriptorBufferInfo range={};
        if(actor->getShape() || actor->getSimulationMesh() || fixed.getCollisionMesh() || actor->getScene() ||
           actor->getCudaContextManager() || actor->getType()!=PxActorType::eDEFORMABLE_VOLUME ||
           actor->is<PxDeformableVolume>()!=actor || !actor->isSleeping() ||
           PxGetVulkanVolumeContext(*actor)!=&context || PxGetVulkanVolumeBuffer(*actor,F::eSIM_VELOCITY,range))
            return false;
        PxU32 pos=0,vel=0;
        actor->getSolverIterationCounts(pos,vel);
        if(pos!=4 || vel!=1) return false;
        actor->setSolverIterationCounts(17,3);
        actor->setLinearDamping(.125f);
        actor->setWakeCounter(.25f);
        actor->setMaxDepenetrationVelocity(7.f);
        actor->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC,true);
        actor->getSolverIterationCounts(pos,vel);
        if(pos!=17 || vel!=3 || actor->getLinearDamping()!=.125f || actor->getWakeCounter()!=.25f ||
           actor->getMaxDepenetrationVelocity()!=7.f || !(actor->getActorFlags()&PxActorFlag::eDISABLE_GRAVITY) ||
           !(actor->getDeformableVolumeFlags()&PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC)) return false;
        auto* col=asset->getCollisionMesh();
        auto* sim=asset->getSimulationMesh();
        auto* aux=asset->getDeformableVolumeAuxData();
        const PxU32 n=sim->getNbVertices(),m=col->getNbVertices();
        if(!n || !m || n==m) return false;
        shape=physics.createShape(PxTetrahedronMeshGeometry(col),&mat,1,true,PxShapeFlag::eSIMULATION_SHAPE);
        if(!shape || !actor->attachShape(*shape) || shape->getReferenceCount()!=2 ||
           !actor->attachSimulationMesh(*sim,*aux) || actor->getShape()!=shape ||
           sim->getReferenceCount()!=2 || aux->getReferenceCount()!=2 || col->getReferenceCount()!=2) return false;
        if(expected)
        {
            *expected="unattached exclusive volume";
            if(other->attachShape(*shape) || *expected || other->getShape()) return false;
            *expected="no CUDA pointer";
            if(actor->getPositionInvMassBufferD() || *expected) return false;
        }
        const F::Enum fields[]={F::eSIM_POSITION_INVMASS,F::eSIM_VELOCITY,F::ePOSITION_INVMASS,F::eREST_POSITION_INVMASS};
        VkDescriptorBufferInfo initial[4]={};
        for(PxU32 i=0;i<4;++i)
        {
            if(!PxGetVulkanVolumeBuffer(*actor,fields[i],initial[i]) || !initial[i].buffer ||
               initial[i].offset || initial[i].range!=16ull*(i<2?n:m)) return false;
            for(PxU32 j=0;j<i;++j) if(initial[i].buffer==initial[j].buffer) return false;
        }
        actor->detachSimulationMesh();
        if(actor->getSimulationMesh() || actor->getDeformableVolumeAuxData() || sim->getReferenceCount()!=1 ||
           aux->getReferenceCount()!=1 || !PxGetVulkanVolumeBuffer(*actor,fields[2],range) ||
           range.buffer!=initial[2].buffer || PxGetVulkanVolumeBuffer(*actor,fields[0],range) ||
           range.buffer || range.range || !actor->attachSimulationMesh(*sim,*aux)) return false;
        if(!PxGetVulkanVolumeBuffer(*actor,fields[1],range)) return false;
        auto preserved=range.buffer;
        actor->detachShape();
        if(fixed.getCollisionMesh() || shape->getReferenceCount()!=1 ||
           !PxGetVulkanVolumeBuffer(*actor,fields[1],range) || range.buffer!=preserved ||
           !actor->attachShape(*shape)) return false;
        PX_RELEASE(asset);
        shape->setDeformableVolumeMaterials(&replacement,1);
        if(shape->getMaterialFromInternalFaceIndex(0)!=replacement || mat->getReferenceCount()!=1) return false;
        PX_RELEASE(shape);
        if(fixed.getCollisionMesh()!=col || fixed.getSimulationMesh()!=sim || fixed.getDeformableVolumeAuxData()!=aux ||
           col->getReferenceCount()!=1 || sim->getReferenceCount()!=1 || aux->getReferenceCount()!=1 ||
           !col->getVertices()[m-1].isFinite() || !sim->getVertices()[n-1].isFinite() ||
           !(aux->getGridModelInvMass()[n-1]>=0)) return false;
        const PxU32 count=2*(n+m);
        std::vector<PxVec4> src(count),dst(count),ref(count);
        const auto host=[&](PxVec4* p){return PxVulkanVolumeHostData{p,p+n,p+2*n,p+2*n+m,n,m};};
        auto in=host(src.data()),out=host(dst.data());
        for(PxI32 k=15;k>=0;--k)
        {
            const PxDeformableVolumeDataFlags mask(static_cast<PxU16>(k));
            for(PxU32 i=0;i<count;++i)
            {
                src[i]=PxVec4(float(i),float(k),float(k+i),float(k)*.25f);
                if(mask&fields[i<n?0:i<2*n?1:i<2*n+m?2:3]) ref[i]=src[i];
            }
            if(!PxUploadVulkanVolumeData(*actor,in,mask) || !PxDownloadVulkanVolumeData(*actor,out,F::eALL) ||
               std::memcmp(ref.data(),dst.data(),16ull*count)) return false;
        }
        in.collisionCount=m-1;
        if(PxUploadVulkanVolumeData(*actor,in,F::eALL)) return false;
        in.simVelocity=nullptr;
        if(PxUploadVulkanVolumeData(*actor,in,F::eSIM_VELOCITY) ||
           !PxDownloadVulkanVolumeData(*actor,out,F::eALL) || std::memcmp(ref.data(),dst.data(),16ull*count)) return false;
        return true;
    };
    const bool passed=run();
    if(expected) *expected=nullptr;
    PX_RELEASE(other);
    PX_RELEASE(actor);
    PX_RELEASE(shape);
    PX_RELEASE(asset);
    PX_RELEASE(mat);
    PX_RELEASE(replacement);
    if(!passed || physics.getNbShapes()!=shapes || physics.getNbDeformableVolumeMaterials()!=materials) return false;
    std::puts("Public Vulkan volume: 16 dirty masks, four device views, child mesh and shape lifetime passed");
    return true;
}
