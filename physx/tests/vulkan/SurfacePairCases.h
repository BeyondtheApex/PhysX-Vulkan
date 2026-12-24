// SPDX-License-Identifier: Apache-2.0
#pragma once
static const PxU32 duoModes=128,duoFrames=16;
static PxFilterFlags duoFilter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                               PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    if((a.word1|b.word1)&1u) return PxFilterFlag::eSUPPRESS;
    return PxFilterFlag::eDEFAULT;
}
static void setupDuoScene(PxSceneDesc& desc,PxU32 mode)
{
    desc.filterShader=duoFilter;
    desc.gravity=PxVec3(0,-1.f,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
}
static bool setupDuo(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state,PxU32 id,bool adjacent)
{
    const bool edges=(mode&2)!=0;
    PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{.25f,.25f,1},{1.5f,.375f,1},{.375f,1.5f,1}};
    if(edges)
    {
        points[3]=PxVec3(.5f,-.5f,1);
        points[4]=PxVec3(.5f,.875f,1);
        points[5]=PxVec3(1.5f,-.5f,1);
    }
    if(adjacent) for(PxU32 i=3;i<6;++i) points[i].z=.03125f;
    const PxU32 indices[]={0,1,2};
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points+3*id;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=3;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=1;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,meshDesc,sdk.getPhysicsInsertionCallback());
    auto* mat=sdk.createDeformableSurfaceMaterial(1024.f,.25f,(mode&4)?(id?.375f:.125f):0,.03125f);
    auto* shape=mesh && mat?sdk.createShape(PxTriangleMeshGeometry(mesh),&mat,1,true,
                         PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(mat);
    const bool attached=shape && actor.attachShape(*shape);
    PX_RELEASE(shape);
    if(!attached) return false;
    if(id && (mode&32)) actor.getShape()->setSimulationFilterData(PxFilterData(0,1,0,0));
    if(!scene.addActor(actor)) return false;
    actor.getShape()->setContactOffset(.0625f);
    actor.getShape()->setRestOffset(.03125f);
    actor.setLinearDamping(0);
    actor.setMaxLinearVelocity(100.f);
    actor.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    actor.setSelfCollisionFilterDistance(1.125f);
    actor.setSolverIterationCounts(4,1);
    actor.setNbCollisionPairUpdatesPerTimestep(mode&8?2:0);
    actor.setNbCollisionSubsteps(mode&16?3:1);
    for(PxU32 i=0;i<3;++i)
    {
        state[i]=PxVec4(points[i+3*id],id==0 && (mode&8)?0.f:1.f);
        if(id) state[i].z=.03125f;
        state[3+i]=PxVec4(id?.25f:0.f,0,id?-.125f:0.f,0);
        state[6+i]=PxVec4(points[i+3*id],0);
        if(id) state[6+i].z=1;
    }
    return true;
}
