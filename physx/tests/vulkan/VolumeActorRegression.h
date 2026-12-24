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
    PxDeformableElementFilter* retained=nullptr;
    PxDeformableElementFilter* temporary=nullptr;
    const auto run=[&](){
        if(!asset || !actor || !other || !mat || !replacement) return false;
        // Create before attaching a mesh, with non-contiguous caller data.
        // The SDK must retain the indices independently of these arrays.
        PxU32 groups[]={2,99,1,99},one[]={1,99,1,99},ids[]={0,99,1,99,2,99};
        PxDeformableElementFilterData descFilter;
        descFilter.actor[0]=descFilter.actor[1]=actor;
        descFilter.groupElementCounts[0]={groups,8,2};
        descFilter.groupElementCounts[1]={one,8,2};
        descFilter.groupElementIndices[0]={ids,8,3};
        descFilter.groupElementIndices[1]={ids+2,8,2};
        retained=physics.createDeformableElementFilter(descFilter);
        if(!retained || retained->getConcreteType()!=PxConcreteType::eDEFORMABLE_ELEMENT_FILTER) return false;
        ids[0]=PX_MAX_U32;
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
            *expected="mesh dimensions do not match";
            if(other->attachSimulationMesh(*col,*aux) || *expected || other->getSimulationMesh() ||
               other->getDeformableVolumeAuxData() || aux->getReferenceCount()!=2 || col->getReferenceCount()!=2 ||
               PxGetVulkanVolumeBuffer(*other,F::eSIM_POSITION_INVMASS,range)) return false;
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
        // Use only installed headers for a real application-style step.
        Dispatcher dispatcher;
        PxSceneDesc desc(physics.getTolerancesScale());
        desc.cpuDispatcher=&dispatcher;
        desc.filterShader=filter;
        desc.gravity=PxVec3(0,-9.8125f,0);
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=PxSolverType::eTGS;
        struct World
        {
            PxScene* scene;
            PxVec4 *p=nullptr,*v=nullptr,*x=nullptr,*r=nullptr;
            ~World()
            {
                PxFreeVulkanVolumeHostMirror(p,v,x,r);
                PX_RELEASE(scene);
            }
        } world{PxCreateVulkanScene(physics,desc,context)};
        if(!world.scene || !world.scene->addActor(*actor)) return false;
        using Ext=PxDeformableVolumeExt;
        Ext::allocateAndInitializeHostMirror(*actor,nullptr,world.p,world.v,world.x,world.r);
        if(!world.p || !world.v || !world.x || !world.r) return false;
        Ext::transform(*actor,PxTransform(PxVec3(0,2,0)),1.f,world.p,world.v,world.x,world.r);
        Ext::updateMass(*actor,100.f,50.f,world.p);
        Ext::copyToDevice(*actor,F::eALL,world.p,world.v,world.x,world.r);
        // Start with default self collision. Toggle it without rebuilding the actor.
        actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC,false);
        actor->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,false);
        actor->setSolverIterationCounts(8,1);
        actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR,true);
        VkDescriptorBufferInfo lastStress={};
        bool singular=false;
        if(PxGetVulkanVolumeStressBuffer(*actor,lastStress,singular)) return false;
        for(PxU32 step=0;step<8;++step)
        {
            if(step==4)
            {
                descFilter.groupElementCounts[0]={one,8,2};
                descFilter.groupElementCounts[1]={};
                descFilter.groupElementIndices[0]={ids+2,8,2};
                descFilter.groupElementIndices[1]={};
                temporary=physics.createDeformableElementFilter(descFilter);
                if(!temporary) return false;
            }
            if(step==6) PX_RELEASE(temporary);
            if(step==1 || step==4) actor->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,step==1);
            if(step==2) replacement->setPoissons(.5f);
            if(step==3) replacement->setPoissons(.3f);
            if(step==5 || step==6)
                actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR,step==6);
            if(step==4)
            {
                actor->getShape()->setDeformableVolumeMaterials(&mat,1);
                mat->setYoungsModulus(3000.f);
                for(PxU32 i=0;i<n;++i) world.v[i].x=.125f;
                Ext::copyToDevice(*actor,F::eSIM_VELOCITY,nullptr,world.v,nullptr,nullptr);
            }
            PxU32 status=0;
            if(!world.scene->simulate(1.f/128.f) || !world.scene->fetchResults(true,&status) || status ||
               !PxDownloadVulkanVolumeData(*actor,out,F::eALL) || !actor->getWorldBounds().isValid() ||
               !(out.simPositionInvMass[0].y<world.p[0].y) || !(out.simVelocity[0].y<0) ||
               (step>=4 && !(out.simVelocity[0].x>0)) || std::memcmp(out.restPosition,world.r,16ull*m)) return false;
            VkDescriptorBufferInfo current={};
            if(PxGetVulkanVolumeStressBuffer(*actor,current,singular)!=(step!=5) || singular!=(step==2)) return false;
            if(step==5)
            {
                if(current.buffer || current.range) return false;
            }
            else
            {
                if(!current.buffer || current.offset || current.range!=36ull*col->getNbTetrahedrons() ||
                   (lastStress.buffer && lastStress.buffer!=current.buffer)) return false;
                lastStress=current;
            }
        }
        std::puts("Public Vulkan volume scene: 8 TGS steps, material replacement and velocity upload passed");
        return true;
    };
    const bool passed=run();
    if(expected) *expected=nullptr;
    PX_RELEASE(temporary);
    PX_RELEASE(other);
    PxActor *first=actor,*second=actor;
    PX_RELEASE(actor);
    if(retained) retained->getActors(first,second);
    PX_RELEASE(retained);
    PX_RELEASE(shape);
    PX_RELEASE(asset);
    PX_RELEASE(mat);
    PX_RELEASE(replacement);
    if(!passed || first || second || physics.getNbShapes()!=shapes || physics.getNbDeformableVolumeMaterials()!=materials) return false;
    std::puts("Public volume filter lifetime: strided groups, wildcard, live edits and actor release passed");
    std::puts("Public Vulkan volume: 16 dirty masks, four device views, child mesh and shape lifetime passed");
    return true;
}
