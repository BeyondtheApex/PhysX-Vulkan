// SPDX-License-Identifier: Apache-2.0
#pragma once
static const PxU32 surfaceModes=104,largestSurface=289;
static PxU32 surfaceFrames(PxU32 mode) { return mode<32?32u:mode<96?8u:96u; }
static PxU32 surfaceCount(PxU32 mode)
{
    return (mode<32 || mode>=96)?((mode&2)?4u:3u):((mode&2)?289u:9u);
}
static void surfaceWake(PxDeformableSurface& actor,PxU32 mode,PxU32 frame)
{
    if(mode<96) return;
    if(frame==40) actor.setWakeCounter(.125f);
    if(frame==64) actor.setWakeCounter(.4f);
}
static void setupSurfaceScene(PxSceneDesc& desc,PxU32 mode)
{
    desc.gravity=mode>=96?PxVec3(0):PxVec3(0,-9.8125f,0);
    if(mode>=96 && (mode&4)) desc.flags|=PxSceneFlag::eDISABLE_SLEEPING;
    if(mode>=64 && mode<96 && (mode&17)==17) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
}
static bool setupSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state)
{
    const bool grid=mode>=32 && mode<96,fold=grid && mode>=64;
    const PxU32 n=surfaceCount(mode);
    PxVec3 points[largestSurface]={{0,0,0},{1,0,0},{0,1,0},{1,1,0}};
    PxU32 indices[1536]={0,1,2,2,1,3},count=(n-2)*3;
    if(grid)
    {
        count=0;
        const PxU32 width=(mode&2)?17:3;
        for(PxU32 i=0;i<n;++i)
        {
            const PxU32 x=i%width,y=i/width;
            points[i]=PxVec3(.25f*x,.25f*y,fold && x>width/2?.125f*(x-width/2):0);
            if(!x || !y) continue;
            indices[count++]=i-width-1;
            indices[count++]=i-width;
            indices[count++]=i-1;
            indices[count++]=i-1;
            indices[count++]=i-width;
            indices[count++]=i;
        }
    }
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=n;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=count/3;
    PxU16 mats[512];
    if(fold)
    {
        for(PxU32 i=0;i<count/3;++i) mats[i]=PxU16(i%2);
        meshDesc.materialIndices.data=mats;
        meshDesc.materialIndices.stride=sizeof(PxU16);
    }
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,meshDesc,sdk.getPhysicsInsertionCallback());
    const bool damp=(mode&8)!=0;
    auto* mat=sdk.createDeformableSurfaceMaterial(1024.f,.25f,.1f,.03125f,(mode&4)?(grid?1.e4f:.25f):0.f,
                                                  damp?.03125f:0.f,damp?.015625f:0.f);
    auto* other=fold?sdk.createDeformableSurfaceMaterial(1536.f,.3f,.05f,.015625f,(mode&4)?2048.f:0.f):nullptr;
    PxDeformableSurfaceMaterial* table[]={mat,other};
    auto* shape=mesh && mat && (!fold || other)?sdk.createShape(PxTriangleMeshGeometry(mesh),table,fold?2:1,true,
                         PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(mat);
    PX_RELEASE(other);
    const bool attached=shape && actor.attachShape(*shape);
    PX_RELEASE(shape);
    if(!attached || !scene.addActor(actor)) return false;
    if(fold) actor.setDeformableSurfaceFlag(PxDeformableSurfaceFlag::eENABLE_FLATTENING,(mode&16)!=0);
    actor.setLinearDamping(damp?.125f:0.f);
    actor.setMaxLinearVelocity(100.f);
    actor.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    actor.setSolverIterationCounts((mode&16)?6:4,(mode&16)?2:1);
    if(grid) actor.setNbCollisionPairUpdatesPerTimestep((mode&16)?2:0);
    for(PxU32 i=0;i<n;++i)
    {
        state[i]=PxVec4(points[i]+PxVec3(0,2,0),(i==0 && (mode&16))?0.f:1.f+(i%4)*.125f);
        state[i+n]=PxVec4(0,0,0,0);
        state[i+2*n]=PxVec4(points[i],0.f);
    }
    if(mode<96)
    {
        state[1].x+=.03125f;
        state[n-1].z+=.125f;
        state[n+1].y=-.25f;
        state[n+2].x=.125f;
    }
    return true;
}
