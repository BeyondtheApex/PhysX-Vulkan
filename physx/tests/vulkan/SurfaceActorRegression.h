// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool testSurfaceActor(PxPhysics& physics,PxVulkanContext& context,const char** expected=nullptr)
{
    using F=PxDeformableSurfaceDataFlag;
    const PxU32 shapes=physics.getNbShapes(),materials=physics.getNbDeformableSurfaceMaterials();
    const PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{1,1,0}};
    const PxU32 triangles[]={0,1,2,2,1,3};
    PxTriangleMeshDesc desc;
    desc.points.data=points;
    desc.points.stride=sizeof(PxVec3);
    desc.points.count=4;
    desc.triangles.data=triangles;
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.count=2;
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,desc,physics.getPhysicsInsertionCallback());
    auto* actor=PxCreateVulkanDeformableSurface(physics,context);
    auto* other=PxCreateVulkanDeformableSurface(physics,context);
    auto* mat=physics.createDeformableSurfaceMaterial(900,.25f,.1f,.025f);
    auto* replacement=physics.createDeformableSurfaceMaterial(800,.3f,.2f,.05f);
    PxShape* shape=nullptr;
    auto run=[&](){
        if(!mesh || !actor || !other || !mat || !replacement) return false;
        VkDescriptorBufferInfo range={};
        if(actor->getShape() || actor->getScene() || actor->getCudaContextManager() || !actor->isSleeping() ||
           actor->getType()!=PxActorType::eDEFORMABLE_SURFACE || PxGetVulkanSurfaceContext(*actor)!=&context ||
           PxGetVulkanSurfaceBuffer(*actor,F::eVELOCITY,range) || range.buffer) return false;
        actor->setName("free surface");
        actor->setLinearDamping(.25f);
        actor->setMaxLinearVelocity(2.f);
        actor->setSolverIterationCounts(6,2);
        actor->setNbCollisionSubsteps(3);
        actor->setNbCollisionPairUpdatesPerTimestep(2);
        PxU32 pos=0,vel=0;
        actor->getSolverIterationCounts(pos,vel);
        if(std::strcmp(actor->getName(),"free surface") || actor->getLinearDamping()!=.25f ||
           actor->getMaxLinearVelocity()!=2.f || pos!=6 || vel!=2 ||
           actor->getNbCollisionSubsteps()!=3 || actor->getNbCollisionPairUpdatesPerTimestep()!=2) return false;
        shape=physics.createShape(PxTriangleMeshGeometry(mesh),&mat,1,true,
                                  PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE);
        PX_RELEASE(mesh);
        if(!shape || !actor->attachShape(*shape) || shape->getActor() || shape->getReferenceCount()!=2 || actor->getShape()!=shape) return false;
        if(expected)
        {
            *expected="Surface requires";
            if(other->attachShape(*shape) || *expected) return false;
            for(PxU32 i=0;i<3;++i)
            {
                *expected="Use PxGetVulkanSurfaceBuffer";
                if((i==0?actor->getPositionInvMassBufferD():i==1?actor->getVelocityBufferD():actor->getRestPositionBufferD())
                   || *expected) return false;
            }
        }
        shape->setDeformableSurfaceMaterials(&replacement,1);
        if(mat->getReferenceCount()!=1 || replacement->getReferenceCount()!=2) return false;
        VkBuffer handles[3]={};
        for(PxU32 i=0;i<3;++i)
        {
            if(!PxGetVulkanSurfaceBuffer(*actor,F::Enum(1u<<i),range) || !range.buffer ||
               range.offset || range.range!=64) return false;
            for(PxU32 j=0;j<i;++j) if(handles[j]==range.buffer) return false;
            handles[i]=range.buffer;
        }
        if(PxGetVulkanSurfaceBuffer(*actor,F::eALL,range) || range.buffer || range.range) return false;
        PxVec4 source[12],target[12],reference[12];
        PxVulkanSurfaceHostData from={source,source+4,source+8,4},to={target,target+4,target+8,4};
        if(PxDownloadVulkanSurfaceData(*actor,to,F::eALL)) return false;
        for(PxU32 i=0;i<12;++i) reference[i]=source[i]=PxVec4(float(i),0,0,1);
        if(!PxUploadVulkanSurfaceData(*actor,from,F::eALL)) return false;
        for(PxU32 mask=0;mask<8;++mask)
        {
            const PxDeformableSurfaceDataFlags selected(mask);
            for(PxU32 i=0;i<12;++i)
            {
                target[i]=PxVec4(-1);
                source[i]=PxVec4(float(i),float(mask),.125f,.5f);
                if(mask&(1u<<(i/4))) reference[i]=source[i];
            }
            if(!PxUploadVulkanSurfaceData(*actor,from,selected) ||
               !PxDownloadVulkanSurfaceData(*actor,to,selected)) return false;
            for(PxU32 i=0;i<12;++i)
                if(target[i]!=((mask&(1u<<(i/4)))?source[i]:PxVec4(-1))) return false;
            if(!PxDownloadVulkanSurfaceData(*actor,to,F::eALL) || std::memcmp(target,reference,sizeof(target))) return false;
        }
        from.count=3;
        to.velocity=nullptr;
        if(PxUploadVulkanSurfaceData(*actor,from,F::eVELOCITY) || PxDownloadVulkanSurfaceData(*actor,to,F::eALL) ||
           !PxDownloadVulkanSurfaceData(*actor,to,F::eREST_POSITION)) return false;
        actor->detachShape();
        if(shape->getReferenceCount()!=1 || actor->getShape() || PxGetVulkanSurfaceBuffer(*actor,F::eREST_POSITION,range) ||
           !other->attachShape(*shape) || PxDownloadVulkanSurfaceData(*other,to,F::ePOSITION_INVMASS)) return false;
        Dispatcher dispatcher;
        PxSceneDesc sceneDesc(physics.getTolerancesScale());
        sceneDesc.cpuDispatcher=&dispatcher;
        sceneDesc.filterShader=filter;
        sceneDesc.gravity=PxVec3(0,-9.8125f,0);
        sceneDesc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
        sceneDesc.broadPhaseType=PxBroadPhaseType::eGPU;
        sceneDesc.solverType=PxSolverType::eTGS;
        struct World
        {
            PxScene* scene;
            ~World() { PX_RELEASE(scene); }
        } world{PxCreateVulkanScene(physics,sceneDesc,context)};
        if(!world.scene || !world.scene->addActor(*other)) return false;
        other->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
        if(expected)
        {
            *expected="initialize and mark all three arrays";
            if(world.scene->simulate(1.f/64.f) || *expected) return false;
        }
        from.count=4;
        to.velocity=target+4;
        for(PxU32 i=0;i<4;++i)
        {
            source[i]=PxVec4(points[i],1);
            source[4+i]=PxVec4(0.f);
            source[8+i]=PxVec4(points[i],0);
        }
        if(!PxUploadVulkanSurfaceData(*other,from,F::eALL)) return false;
        for(PxU32 i=0;i<8;++i)
        {
            if(i==2) shape->setDeformableSurfaceMaterials(&mat,1);
            if(i==4)
            {
                for(PxU32 j=0;j<4;++j) source[4+j]=PxVec4(.5f,0,0,0);
                if(!PxUploadVulkanSurfaceData(*other,from,F::eVELOCITY)) return false;
            }
            PxU32 err=0;
            if(!world.scene->simulate(1.f/64.f) || !world.scene->fetchResults(true,&err) || err ||
               !PxDownloadVulkanSurfaceData(*other,to,F::eALL) || !other->getWorldBounds().isValid()) return false;
            for(PxU32 j=0;j<4;++j)
            {
                if(!target[j].isFinite() || !target[4+j].isFinite() || target[j].w!=1 ||
                   target[8+j]!=source[8+j] || !(target[j].y<source[j].y) ||
                   (i>=4 && !(target[j].x>source[j].x))) return false;
            }
        }
        PX_RELEASE(world.scene);
        if(other->getScene()) return false;
        std::puts("Public Vulkan surface scene: 8 TGS steps, material replacement and velocity upload passed");
        PX_RELEASE(shape);
        return other->getShape() && other->getShape()->getReferenceCount()==1 && !other->getShape()->getActor();
    };
    bool ok=run();
    PX_RELEASE(shape);
    PX_RELEASE(other);
    PX_RELEASE(actor);
    PX_RELEASE(mat);
    PX_RELEASE(replacement);
    PX_RELEASE(mesh);
    ok=ok && physics.getNbShapes()==shapes && physics.getNbDeformableSurfaceMaterials()==materials;
    if(ok) std::puts("Public Vulkan surface: 8 dirty masks, three device views, exclusive shape and material lifetime passed");
    return ok;
}
