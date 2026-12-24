// SPDX-License-Identifier: Apache-2.0
#pragma once
static const PxU32 selfModes=64,selfFrames=16;
static void setupSelfScene(PxSceneDesc& desc,PxU32 mode)
{
    desc.gravity=PxVec3(0,-1.f,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
}
static bool setupSelf(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state,PxU32 side)
{
    const bool edges=(mode&2)!=0;
    PxVec3 points[128];
    PxU32 indices[588],w=0;
    const PxU32 n=side?2*side*side:6;
    if(!side)
    {
        const PxVec3 initial[]={{0,0,0},{1,0,0},{0,1,0},{.25f,.25f,1},{1.5f,.375f,1},{.375f,1.5f,1}};
        for(PxU32 i=0;i<6;++i) points[i]=initial[i];
        if(edges)
        {
            points[3]=PxVec3(.5f,-.5f,1);
            points[4]=PxVec3(.5f,.875f,1);
            points[5]=PxVec3(1.5f,-.5f,1);
        }
        for(PxU32 i=0;i<6;++i) indices[i]=i;
    }
    else for(PxU32 i=0;i<n;++i)
    {
        const float x=float(i%side),y=float(i/side%side);
        const float center=.5f*float(side-1);
        points[i]=i<n/2?PxVec3(x,y,0):(edges?PxVec3(center+.75f*(x-y),-.5f*center+.75f*(x+y),1):PxVec3(x+.25f,y+.125f,1));
        if(i%side!=side-1 && i/side%side!=side-1)
        {
            indices[w++]=i; indices[w++]=i+1; indices[w++]=i+side;
            indices[w++]=i+1; indices[w++]=i+side+1; indices[w++]=i+side;
        }
    }
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=n;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=side?w/3:2;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,meshDesc,sdk.getPhysicsInsertionCallback());
    auto* mat=sdk.createDeformableSurfaceMaterial(1024.f,.25f,(mode&4)?.25f:0,.03125f);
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
    actor.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,false);
    actor.setSelfCollisionFilterDistance(mode&32?1.125f:.0625f);
    actor.setSolverIterationCounts(4,1);
    actor.setNbCollisionPairUpdatesPerTimestep(mode&8?2:0);
    actor.setNbCollisionSubsteps(mode&16?3:1);
    for(PxU32 i=0;i<n;++i)
    {
        state[i]=PxVec4(points[i],i<n/2 && (mode&8)?0.f:1.f);
        if(i>=n/2) state[i].z=.03125f;
        state[n+i]=PxVec4(i<n/2?0.f:.25f,0,i<n/2?0.f:-.125f,0);
        state[2*n+i]=PxVec4(points[i],0);
    }
    return true;
}

static PxDeformableElementFilter* maskSelf(PxPhysics& sdk,PxDeformableSurface& actor,PxU32 mode)
{
    PxDeformableElementFilterData d;
    const PxU32 zero=0,one=1;
    for(PxU32 i=0;i<2;++i)
    {
        d.actor[i]=&actor;
        if((mode>>3)%3==i) d.groupElementCounts[i]={&zero,4,1};
        else
        {
            d.groupElementCounts[i]={&one,4,1};
            d.groupElementIndices[i]={i?&one:&zero,4,1};
        }
    }
    return sdk.createDeformableElementFilter(d);
}
