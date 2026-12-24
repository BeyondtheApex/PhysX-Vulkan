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

static bool setupPatch(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state,PxU32 id,bool adjacent)
{
    PX_UNUSED(adjacent);
    PxVec3 points[25];
    PxU32 indices[96],w=0;
    for(PxU32 i=0;i<25;++i)
    {
        points[i]=PxVec3(float(i%5),float(i/5),id?.03125f:0.f);
        if(i%5!=4 && i/5!=4)
        {
            indices[w++]=i; indices[w++]=i+1; indices[w++]=i+5;
            indices[w++]=i+1; indices[w++]=i+6; indices[w++]=i+5;
        }
    }
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=25;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=32;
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
    if(id) actor.getShape()->setSimulationFilterData(PxFilterData(0,1,0,0));
    if(!scene.addActor(actor)) return false;
    actor.getShape()->setContactOffset(.0625f);
    actor.getShape()->setRestOffset(.03125f);
    actor.setLinearDamping(0);
    actor.setMaxLinearVelocity(100.f);
    actor.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    actor.setSelfCollisionFilterDistance(1.125f);
    actor.setSolverIterationCounts(mode&32?8:4,1);
    actor.setNbCollisionPairUpdatesPerTimestep(mode&8?2:0);
    actor.setNbCollisionSubsteps(mode&16?3:1);
    for(PxU32 i=0;i<25;++i)
    {
        state[i]=PxVec4(points[i],id==0 && (mode&8)?0.f:1.f);
        if(id) state[i].z=.03125f;
        state[25+i]=PxVec4(id?.25f:0.f,0,id?-.125f:0.f,0);
        state[50+i]=PxVec4(points[i],0);
        if(id) state[50+i].z=1;
    }
    return true;
}

static PxDeformableAttachment* stitch(PxPhysics& sdk,PxDeformableSurface& first,PxDeformableSurface& second,PxU32 mode,bool grid)
{
    const PxU32 indices[]={grid?(mode&2?25u:3u):0u,grid?(mode&2?6u:17u):0u};
    const PxVec4 w0[]={PxVec4(.5f,.25f,.25f,0),PxVec4(.375f,.5f,.125f,0)};
    const PxVec4 w1[]={PxVec4(1,0,0,0),PxVec4(.8125f,.1875f,0,0)};
    const PxU32 i=(mode>>6)&1,n=(mode&4)?2:1;
    PxDeformableAttachmentData d;
    d.actor[i]=&first;
    d.actor[1-i]=&second;
    d.type[0]=d.type[1]=PxDeformableAttachmentTargetType::eTRIANGLE;
    d.indices[0]=d.indices[1]={indices,sizeof(PxU32),n};
    d.coords[i]={w0,sizeof(PxVec4),n};
    d.coords[1-i]={grid?w0:w1,sizeof(PxVec4),n};
    return sdk.createDeformableAttachment(d);
}

// Each endpoint has exactly one triangle. The three descriptions should
// all suppress both vertex/face and edge/edge contacts for the whole pair.
static PxDeformableElementFilter* maskDuo(PxPhysics& sdk,PxDeformableSurface** actors,PxU32 mode)
{
    PxDeformableElementFilterData d;
    const PxU32 zero=0,one=1;
    const PxU32 first=(mode>>2)&1;
    for(PxU32 i=0;i<2;++i)
    {
        d.actor[i]=actors[first^i];
        if((mode>>3)%3==i) d.groupElementCounts[i]={&zero,4,1};
        else
        {
            d.groupElementCounts[i]={&one,4,1};
            d.groupElementIndices[i]={&zero,4,1};
        }
    }
    return sdk.createDeformableElementFilter(d);
}
