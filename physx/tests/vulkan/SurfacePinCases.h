// SPDX-License-Identifier: Apache-2.0
#pragma once
static const PxU32 pinModes=128,pinFrames=16;
static void setupPinnedSurfaceScene(PxSceneDesc& desc,PxU32 mode)
{
    desc.gravity=PxVec3(0,-1.f,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
}
static bool setupPinnedSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state)
{
    PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0}};
    const PxU32 indices[]={0,1,2};
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=3;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=1;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,meshDesc,sdk.getPhysicsInsertionCallback());
    auto* mat=sdk.createDeformableSurfaceMaterial(1024.f,.25f,(mode&4)?.125f:0,.03125f);
    auto* shape=mesh && mat?sdk.createShape(PxTriangleMeshGeometry(mesh),&mat,1,true,
                         PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(mat);
    const bool attached=shape && actor.attachShape(*shape);
    PX_RELEASE(shape);
    if(!attached || !scene.addActor(actor)) return false;
    actor.getShape()->setContactOffset(.0625f);
    actor.getShape()->setRestOffset(.03125f);
    actor.setLinearDamping(0);
    actor.setMaxLinearVelocity(100.f);
    actor.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    actor.setSelfCollisionFilterDistance(1.125f);
    actor.setSolverIterationCounts(4,1);
    actor.setNbCollisionPairUpdatesPerTimestep(mode&16?2:0);
    actor.setNbCollisionSubsteps(1);
    for(PxU32 i=0;i<3;++i)
    {
        state[i]=PxVec4(points[i],i==2 && (mode&16)?0.f:1.f);
        state[3+i]=PxVec4(0.f);
        state[6+i]=PxVec4(points[i],0);
    }
    return true;
}

static PxDeformableAttachment* anchorSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxU32 mode,PxRigidStatic* rigid)
{
    using Type=PxDeformableAttachmentTargetType;
    PxDeformableAttachmentData d;
    const PxU32 a=(mode>>3)&1,b=1-a,count=(mode&4)?2:1;
    const bool tri=(mode&2)!=0;
    const PxU32 indices[]={0,tri?0u:1u};
    const PxVec4 weights[]={PxVec4(.5f,.25f,.25f,0),PxVec4(.375f,.5f,.125f,0)};
    const PxVec4 points[]={tri?PxVec4(.25f,.25f,0,0):PxVec4(0.f),tri?PxVec4(.5f,.125f,0,0):PxVec4(1,0,0,0)};
    d.actor[a]=&actor;
    d.actor[b]=rigid;
    d.type[a]=tri?Type::eTRIANGLE:Type::eVERTEX;
    d.type[b]=rigid?Type::eRIGID:Type::eWORLD;
    d.indices[a]={indices,4,count};
    if(tri) d.coords[a]={weights,16,count};
    d.coords[b]={points,16,count};
    d.pose[b]=PxTransform(PxVec3(.001953125f,0,0));
    return sdk.createDeformableAttachment(d);
}
static PxTransform pinStaticPose(bool moved)
{
    const float sign=moved?-1.f:1.f;
    return PxTransform(PxVec3(-.00390625f,.001953125f,0)*sign);
}
