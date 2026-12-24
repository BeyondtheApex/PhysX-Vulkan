// SPDX-License-Identifier: Apache-2.0
#pragma once
static const PxU32 pinModes=128,pinFrames=16;
static PxFilterFlags floorFilter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                                PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return a.word2 || b.word2 ? PxFilterFlag::eSUPPRESS : PxFilterFlag::eDEFAULT;
}
// Cases 5 and 8 are independent repeats of the preceding CUDA captures.
static bool usesSurfaceGrid(PxU32 kind) { return (kind>=7 && kind<=9) || kind==17 || kind==25 || kind==33 || kind==35 || kind==43; }
static void setupPinnedSurfaceScene(PxSceneDesc& desc,PxU32 mode,PxU32 kind)
{
    desc.gravity=kind>=3?PxVec3(-1.f,kind==4?-1.f:0,0):PxVec3(0,-1.f,0);
    if(kind>=6) desc.gravity=PxVec3(0,0,-1.f);
    if(kind==4) desc.filterShader=floorFilter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
}
static bool setupPinnedSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxScene& scene,PxU32 mode,PxVec4* state,PxU32 kind,
                               float meshOffsetX=0.f)
{
    const bool grid=usesSurfaceGrid(kind);
    const PxU32 n=grid?25u:3u;
    PxVec3 points[25]={{0,0,0},{1,0,0},{0,1,0}};
    PxU32 indices[96]={0,1,2},w=0;
    if(grid) for(PxU32 i=0;i<n;++i)
    {
        points[i]=PxVec3(float(i%5),float(i/5),0.f);
        if(i%5!=4 && i/5!=4)
        {
            indices[w++]=i; indices[w++]=i+1; indices[w++]=i+5;
            indices[w++]=i+1; indices[w++]=i+6; indices[w++]=i+5;
        }
    }
    if(meshOffsetX!=0) for(PxU32 i=0;i<n;++i) points[i].x+=meshOffsetX;
    PxTriangleMeshDesc meshDesc;
    meshDesc.points.data=points;
    meshDesc.points.stride=sizeof(PxVec3);
    meshDesc.points.count=n;
    meshDesc.triangles.data=indices;
    meshDesc.triangles.stride=3*sizeof(PxU32);
    meshDesc.triangles.count=grid?32:1;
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
    for(PxU32 i=0;i<n;++i)
    {
        state[i]=PxVec4(points[i],i==2 && (mode&16)?0.f:1.f);
        state[n+i]=kind>=3 && state[i].w!=0?PxVec4((mode&2)?-.25f:0.f,(mode&4)?.125f:0.f,0,0):PxVec4(0.f);
        if(kind>=6 && state[i].w!=0)
            state[n+i]=PxVec4((mode&4)?.125f:0.f,(mode&8)?.0625f:0.f,(mode&2)?-.25f:0.f,0);
        state[2*n+i]=PxVec4(points[i],0);
    }
    return true;
}

static PxDeformableAttachment* anchorSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxU32 mode,PxRigidActor* rigid)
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

static PxRigidStatic* addSurfacePlanes(PxPhysics& sdk,PxScene& scene,PxU32 mode,bool corner)
{
    auto* mat=sdk.createMaterial(.375f,(mode&8)?.25f:0,0);
    auto* rigid=sdk.createRigidStatic(PxTransform(PxVec3((mode&32)?-.03515625f:-.02734375f,0,0)));
    auto* shape=mat && rigid?PxRigidActorExt::createExclusiveShape(*rigid,PxPlaneGeometry(),*mat):nullptr;
    if(mat && corner) mat->setFrictionCombineMode(PxCombineMode::Enum((mode>>2)&3));
    auto* wall=corner && shape?PxRigidActorExt::createExclusiveShape(*rigid,PxPlaneGeometry(),*mat):nullptr;
    if(wall)
    {
        shape->setLocalPose(PxTransform(PxQuat(.125f,PxVec3(0,0,1))));
        wall->setLocalPose(PxTransform(PxVec3(0,-.029296875f,0),PxQuat(PxHalfPi,PxVec3(0,0,1))));
        if(mode&16) wall->setSimulationFilterData(PxFilterData(0,0,1,0));
    }
    PX_RELEASE(mat);
    if(!shape || (corner && !wall) || !scene.addActor(*rigid)) PX_RELEASE(rigid);
    return rigid;
}
#include "CookPrism.h"
static PxShape* addSurfaceHull(PxPhysics& sdk,PxRigidStatic& rigid,PxMaterial& material,PxU32 mode,PxU32 kind)
{
    const PxU32 sides=kind==22?4u:(kind==24?32u:7u);
    PxVec3 points[64];
    for(PxU32 i=0;i<sides;++i)
    {
        const float angle=PxTwoPi*float(i)/float(sides);
        points[i]=PxVec3(PxCos(angle),-.5f,PxSin(angle));
        points[i+sides]=PxVec3(points[i].x,.5f,points[i].z);
    }
    PxMeshScale scale(PxVec3(.1875f,.5f,.125f),PxQuat(mode&16?.25f:0.f,PxVec3(0,1,0)));
    if(sides==4)
    {
        for(PxU32 i=0;i<8;++i) points[i]=PxVec3(i&1?.1875f:-.1875f,i&2?.125f:-.125f,i&4?.25f:-.25f);
        scale=PxMeshScale();
    }
    PxConvexMesh* mesh=nullptr;
    if(sides==32) mesh=cookMaxPrism(sdk,points);
    else
    {
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        PxConvexMeshDesc desc;
        desc.points={points,sizeof(PxVec3),2*sides};
        desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        mesh=PxCreateConvexMesh(params,desc,sdk.getPhysicsInsertionCallback());
    }
    PxShape* shape=mesh && mesh->isGpuCompatible()?
        PxRigidActorExt::createExclusiveShape(rigid,PxConvexMeshGeometry(mesh,scale),material):nullptr;
    PX_RELEASE(mesh);
    return shape;
}
#include "SurfaceTerrainCases.h"
static PxRigidStatic* addSurfaceObstacle(PxPhysics& sdk,PxScene& scene,PxU32 mode,PxU32 kind)
{
    if(kind>=42) return addSurfaceField(sdk,scene,mode,kind);
    if(kind>=31) return addSurfaceTerrain(sdk,scene,mode,kind);
    if(kind<6) return addSurfacePlanes(sdk,scene,mode,kind==4);
    const bool grid=usesSurfaceGrid(kind);
    const float z=grid?(kind==9?-10.f:-.27734375f):((mode&32)?-.28515625f:-.27734375f);
    const PxVec3 centers[]={PxVec3(.25f,.25f,z),PxVec3(.5f,-.015625f,z),PxVec3(-.015625f,-.015625f,z),PxVec3(.5f,.515625f,z)};
    const PxVec3 interior[]={PxVec3(1.25f,1.25f,z),PxVec3(1.5f,1.5f,z),PxVec3(2.f,2.f,z),PxVec3(1.5f,1.515625f,z)};
    const PxQuat q=kind==10?PxQuat(mode&16?.125f:0.f,PxVec3(0,0,1)):PxQuat(PxIdentity);
    const bool box=kind>=15;
    const PxQuat tilt=kind>=23?PxQuat(PxHalfPi,PxVec3(1,0,0)):kind==16?PxQuat(mode&16?.125f:-.0625f,PxVec3(1,0,0)):q;
    auto* rigid=sdk.createRigidStatic(PxTransform((grid?interior:centers)[(mode>>1)&3],tilt));
    auto* mat=sdk.createMaterial(.375f,(mode&8)?.25f:0,0);
    PxShape* shape=nullptr;
    if(rigid && mat)
    {
        if(kind>=22) shape=addSurfaceHull(sdk,*rigid,*mat,mode,kind);
        else if(box) shape=PxRigidActorExt::createExclusiveShape(*rigid,PxBoxGeometry(.1875f,.125f,.25f),*mat);
        else if(kind==10) shape=PxRigidActorExt::createExclusiveShape(*rigid,PxCapsuleGeometry(.25f,.1875f),*mat);
        else shape=PxRigidActorExt::createExclusiveShape(*rigid,PxSphereGeometry(.25f),*mat);
    }
    PX_RELEASE(mat);
    if(!shape || !scene.addActor(*rigid)) PX_RELEASE(rigid);
    return rigid;
}
static PxU32 surfaceScenario(PxU32 index)
{
    if(index<11) return index;
    const PxU32 scenarios[]={3,6,10,7,15,16,17,15,17,17,17,22,23,24,25,23,25,25,25,24,31,32,33,34,35,32,34,33,35,33,35,42,43,42,43,43,43,31};
    return scenarios[index-11];
}
static PxDeformableElementFilter* filterSurface(PxPhysics& sdk,PxDeformableSurface& actor,PxRigidStatic& rigid,
                                                PxU32 mode,bool grid,bool reverse)
{
    PxDeformableElementFilterData d;
    const PxU32 side=((mode>>1)&1)^PxU32(reverse);
    d.actor[side]=&actor;
    d.actor[1-side]=&rigid;
    const PxU32 n=grid?(mode&16?32u:16u):1u;
    const PxU32 filterSizes[]={grid?n/2:1u,0,n/2,0};
    PxU32 ids[64]={};
    for(PxU32 i=0;i<n;++i) ids[i*2]=grid && n==16?2*i:i;
    d.groupElementCounts[side]={filterSizes,8,grid?2u:1u};
    d.groupElementIndices[side]={ids,8,n};
    return sdk.createDeformableElementFilter(d);
}
