// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeCook.h"

static PxDeformableVolumeMesh* cookPartner(PxPhysics& sdk,bool tip)
{
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    if(!tip)
    {
        vertices.pushBack(PxVec3(0));
        vertices.pushBack(PxVec3(1,0,0));
        vertices.pushBack(PxVec3(0,1,0));
        vertices.pushBack(PxVec3(0,0,1));
    }
    else
    {
        vertices.pushBack(PxVec3(.25f,.25f,0));
        vertices.pushBack(PxVec3(.50f,.25f,-.5f));
        vertices.pushBack(PxVec3(.25f,0,-.5f));
        vertices.pushBack(PxVec3(.25f,.25f,-.5f));
    }
    for(PxU32 i=0;i<4;++i) indices.pushBack(i);
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    PxTetrahedronMeshDesc mesh(vertices,indices);
    return PxCreateDeformableVolumeMesh(params,mesh,mesh,PxDeformableVolumeSimulationDataDesc(),sdk.getPhysicsInsertionCallback());
}

static bool attachPartner(PxPhysics& sdk,PxScene& scene,PxDeformableVolume& body,PxU32 index,PxU32 mode,PxDeformableVolumeMesh*& asset,bool dense=false)
{
    if(dense)
    {
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        asset=cookDenseVolume(params,sdk.getPhysicsInsertionCallback());
    }
    else asset=cookPartner(sdk,index==1);
    auto* mat=sdk.createDeformableVolumeMaterial(200000.f,.3f,index?.125f:.075f);
    if(!asset || !mat || asset->getSimulationMesh()->getNbVertices()!=(dense?729u:4u) ||
       asset->getCollisionMesh()->getNbVertices()!=(dense?729u:4u)) return false;
    auto* shape=sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&mat,1,true,
                                PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE);
    if(!shape) return false;
    shape->setRestOffset(index?.009765625f:.005859375f);
    const bool ok=body.attachShape(*shape) &&
        body.attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData()) && scene.addActor(body);
    shape->release();
    mat->release();
    if(!ok) return false;
    body.setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,(mode&4)==0);
    body.setSolverIterationCounts((mode&8) && index==0?4:8,1);
    return true;
}

static void initializePartner(PxDeformableVolume& body,PxU32 index,PxU32 mode,PxVec4* x,PxVec4* v,PxVec4* c,PxVec4* r)
{
    using Ext=PxDeformableVolumeExt;
    const float offset=mode<16 && (mode&2)?-.125f:-.00390625f;
    Ext::transform(body,PxTransform(PxVec3(0,2,index?offset:0)),1.f,x,v,c,r);
    Ext::updateMass(body,100.f,50.f,x);
    if(index) for(PxU32 i=0;i<4;++i) v[i].x=.0625f;
    Ext::copyToDevice(body,PxDeformableVolumeDataFlag::eALL,x,v,c,r);
}

static PxDeformableElementFilter* filterPartners(PxPhysics& sdk,PxDeformableVolume& target,PxDeformableVolume& tip,PxU32 mode)
{
    PxU32 id=0,one=1,zero=0;
    PxDeformableElementFilterData filter;
    filter.actor[0]=&tip;
    filter.actor[1]=&target;
    filter.groupElementCounts[0]={&one,4,1};
    filter.groupElementCounts[1]={(mode&2)?&zero:&one,4,1};
    filter.groupElementIndices[0]={&id,4,1};
    if(!(mode&2)) filter.groupElementIndices[1]={&id,4,1};
    return sdk.createDeformableElementFilter(filter);
}

enum class VolumePartner { Volume,Plane,Sphere,Mixed,Filtered,Capsule,Box,Hull,HullPair,Mesh,Field,Interior,Sdf,SdfPair,Kinematic,DriverFilter,DriverMask,Dynamic,Compound,Anchor,AnchorIdentity,AnchorRetain,AnchorPair,Moving,TetPair };

struct VolumeCase
{
    const char* flag;
    const char* trace;
    PxU32 modes;
    bool single;
};
static constexpr VolumeCase volumeCases[]={
    {"pair","volume-pair-v2.ref",24,false},
    {"plane","volume-floor-v1.ref",32,true},
    {"sphere","volume-sphere-v1.ref",36,true},
    {"mixed","volume-blend-v1.ref",24,false},
    {"filtered","volume-static-filter-v1.ref",16,true},
    {"capsule","volume-capsule-v1.ref",48,true},
    {"box","volume-box-v1.ref",48,true},
    {"hull","volume-hull-v1.ref",64,true},
    {"hullpair","volume-hull-pair-v1.ref",16,true},
    {"mesh","volume-mesh-v1.ref",48,true},
    {"field","volume-field-v1.ref",48,true},
    {"interior","volume-interior-v1.ref",10,true},
    {"sdf","volume-sdf-v1.ref",64,true},
    {"sdfpair","volume-sdf-pair-v1.ref",16,true},
    {"kinematic","volume-kinematic-v1.ref",160,true},
    {"driverfilter","volume-driver-filter-v1.ref",64,true},
    {"drivermask","volume-driver-field-mask-v1.ref",4,true},
    {"dynamic","volume-dynamic-v1.ref",128,true},
    {"compound","volume-compound-v1.ref",160,true},
    {"anchor","volume-anchor-v1.ref",64,true},
    {"anchoridentity","volume-anchor-identity-v1.ref",64,true},
    {"anchorretain","volume-anchor-retain-v1.ref",64,true},
    {"anchorpair","volume-anchor-pair-v1.ref",32,true},
    {"moving","volume-moving-v1.ref",192,true},
    {"tetpair","volume-tet-pair-v1.ref",128,false},
};

#include "CookPrism.h"
#include "SDFCook.h"

static PxShape* volumeHull(PxPhysics& sdk,PxMaterial& material,PxU32 mode)
{
    const PxU32 sides=mode>=32?32:mode>=16?5:4;
    PxVec3 vertices[64];
    for(PxU32 j=0;j<sides;++j)
    {
        float angle=PxTwoPi*float(j)/float(sides);
        vertices[j]=PxVec3(PxCos(angle),-.5f,PxSin(angle));
        vertices[j+sides]=PxVec3(vertices[j].x,.5f,vertices[j].z);
    }
    PxConvexMesh* mesh=nullptr;
    if(sides==32) mesh=cookMaxPrism(sdk,vertices);
    else
    {
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        PxConvexMeshDesc desc;
        desc.points.count=2*sides;
        desc.points.stride=sizeof(PxVec3);
        desc.points.data=vertices;
        desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        mesh=PxCreateConvexMesh(params,desc,sdk.getPhysicsInsertionCallback());
    }
    if(!mesh) return nullptr;
    const PxVec3 scale=mode>=48?PxVec3(.0625f,.25f,.09375f):PxVec3(.1875f,.3125f,.25f);
    const PxQuat axes=mode>=16 && mode<48?PxQuat(.375f,PxVec3(0,0,1)):PxQuat(PxIdentity);
    auto* shape=mesh->isGpuCompatible() && mesh->getNbVertices()==2*sides?
        sdk.createShape(PxConvexMeshGeometry(mesh,PxMeshScale(scale,axes)),material,true):nullptr;
    mesh->release();
    return shape;
}

static PxShape* volumeFieldMesh(PxPhysics& sdk,PxMaterial& material,PxU32 mode)
{
    const PxU32 test=mode/16;
    auto* mesh=scenesdf::cook((mode/4)%4,test==3,sdk.getPhysicsInsertionCallback());
    if(!mesh || !mesh->getSDF()) { PX_RELEASE(mesh); return nullptr; }
    PxMeshScale scale;
    if(test>=2) scale=PxMeshScale(PxVec3(.375f,.5625f,.625f),PxQuat(.375f,PxVec3(0,1,0)));
    auto* shape=sdk.createShape(PxTriangleMeshGeometry(mesh,scale),material,true);
    mesh->release();
    if(!shape) return nullptr;
    const PxVec3 center=test==0?PxVec3(-1.f,2.25f,.3125f):
                        test==1?PxVec3(-.96875f,2.25f,.3125f):
                        test==2?PxVec3(-.375f,2.f,.125f):PxVec3(-.34375f,2.5f,.3125f);
    const PxQuat rot=test>=2?PxQuat(-.375f,PxVec3(0,0,1)):PxQuat(PxIdentity);
    shape->setLocalPose(PxTransform(center,rot));
    return shape;
}

static PxShape* volumeTerrain(PxPhysics& sdk,PxMaterial& mat,PxU32 mode,bool field)
{
    const PxU32 dim=mode<16?2:mode<32?5:19;
    const float step=dim==2?4.f:dim==5?1.f:.25f;
    const float half=.5f*float(dim-1)*step;
    PxShape* shape=nullptr;
    if(field)
    {
        PxHeightFieldSample samples[19*19]={};
        for(PxU32 i=0;i<dim*dim;++i)
        {
            if(mode>=16 && (i&1)) samples[i].setTessFlag();
            if(mode>=32) samples[i].height=PxI16(int(i%5)-2);
            if(mode>=40) samples[i].materialIndex1=PxHeightFieldMaterial::eHOLE;
        }
        PxHeightFieldDesc desc;
        desc.nbRows=desc.nbColumns=dim;
        desc.samples.data=samples;
        desc.samples.stride=sizeof(*samples);
        auto* grid=PxCreateHeightField(desc,sdk.getPhysicsInsertionCallback());
        if(!grid) return nullptr;
        shape=sdk.createShape(PxHeightFieldGeometry(grid,PxMeshGeometryFlags(),.00390625f,step,step),mat,true);
        grid->release();
    }
    else
    {
        PxVec3 points[19*19];
        PxU32 triangles[18*18*6],count=0;
        for(PxU32 i=0;i<dim*dim;++i)
        {
            const PxU32 r=i/dim,c=i%dim;
            const float h=mode>=32?float(int(i%5)-2)*.00390625f:0.f;
            points[i]=PxVec3(float(r)*step,h,float(c)*step);
            if(r+1==dim || c+1==dim) continue;
            PxU32 ids[]={i,i+1,i+dim,i+1+dim,i+dim,i+1};
            if(mode>=8 && mode<16) { PxSwap(ids[1],ids[2]); PxSwap(ids[4],ids[5]); }
            for(PxU32 id:ids) triangles[count++]=id;
        }
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        PxTriangleMeshDesc desc;
        desc.points={points,sizeof(*points),dim*dim};
        desc.triangles={triangles,3*sizeof(PxU32),count/3};
        auto* mesh=PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
        if(!mesh) return nullptr;
        PxMeshScale scale;
        if(mode>=32) scale=PxMeshScale(PxVec3(1.125f,1.f,.875f),PxQuat(.375f,PxVec3(0,1,0)));
        shape=sdk.createShape(PxTriangleMeshGeometry(mesh,scale),mat,true);
        mesh->release();
    }
    if(shape)
    {
        const PxQuat rot(-PxHalfPi+(mode>=24 && mode<32?.0625f:0.f),PxVec3(0,0,1));
        shape->setLocalPose(PxTransform(PxVec3(mode>=40?.03125f:0,2.f+half+.25f,-half+.1875f),rot));
    }
    return shape;
}

static PxShape* volumeObstacleShape(PxPhysics& sdk,PxU32 mode,VolumePartner kind)
{
    auto* mat=sdk.createMaterial(.4f,(mode&4)?.3f:.075f,0);
    if(!mat) return nullptr;
    if(mode>=16) mat->setFrictionCombineMode(PxCombineMode::Enum((mode>>1)&3));
    const bool sphere=kind==VolumePartner::Sphere;
    const bool capsule=kind==VolumePartner::Capsule;
    const bool box=kind==VolumePartner::Box;
    const PxVec3 extents=mode>=32?PxVec3(.0625f,.09375f,.125f):PxVec3(.125f,.15625f,.1875f);
    const bool hull=kind==VolumePartner::Hull;
    const bool terrain=kind==VolumePartner::Mesh || kind==VolumePartner::Field;
    const bool sdf=kind==VolumePartner::Sdf;
    auto* shape=sdf?volumeFieldMesh(sdk,*mat,mode):
                terrain?volumeTerrain(sdk,*mat,mode,kind==VolumePartner::Field):
                hull?volumeHull(sdk,*mat,mode):
                box?sdk.createShape(PxBoxGeometry(extents),*mat,true):
                capsule?sdk.createShape(PxCapsuleGeometry(mode>=32?.0625f:.25f,.1875f),*mat,true):
                sphere?sdk.createShape(PxSphereGeometry(mode>=32?.0625f:.25f),*mat,true):
                       sdk.createShape(PxPlaneGeometry(),*mat,true);
    mat->release();
    if(!shape) return nullptr;
    if(hull)
    {
        const PxVec3 center=mode>=48?PxVec3(.03125f,2.1875f,.1875f):
                            mode>=16?PxVec3(-.21875f,2.25f,.109375f):PxVec3(-.1875f,2.25f,.25f);
        const PxQuat rot=mode>=16?PxQuat(-1.125f,PxVec3(0,1,0)):PxQuat(PxIdentity);
        shape->setLocalPose(PxTransform(center,rot));
    }
    else if(box)
    {
        const PxVec3 center=mode>=40?PxVec3(.03125f,2.1875f,.1875f):
                            mode>=32?PxVec3(-.046875f,2.125f,.125f):
                            mode>=16?PxVec3(-.21875f,2.25f,-.03125f):PxVec3(-.125f,2.25f,.25f);
        const PxQuat rot=mode>=40?PxQuat(.875f,PxVec3(0,0,1)):
                         mode>=16 && mode<32?PxQuat(-1.25f,PxVec3(0,1,0)):PxQuat(PxIdentity);
        shape->setLocalPose(PxTransform(center,rot));
    }
    else if(capsule)
    {
        const PxVec3 center=mode>=40?PxVec3(.0625f,2.125f,.125f):
                            mode>=32?PxVec3(.15625f,2.125f,.125f):
                            mode>=16?PxVec3(-.28125f,2.25f,-.09375f):PxVec3(-.4375f,2.25f,.25f);
        const PxQuat rot=mode>=40?PxQuat(PxHalfPi,PxVec3(0,0,1)):
                         mode>=16 && mode<32?PxQuat(-1.25f,PxVec3(0,1,0)):PxQuat(PxIdentity);
        shape->setLocalPose(PxTransform(center,rot));
    }
    else if(sphere)
    {
        const PxVec3 center=mode>=32?PxVec3(.03125f,2.125f,.125f):
                            mode>=16?PxVec3(-.21875f,2.25f,-.09375f):PxVec3(-.25f,2.25f,.25f);
        shape->setLocalPose(PxTransform(center));
    }
    else if(!terrain && !sdf && mode>=16) shape->setLocalPose(PxTransform(PxVec3(.001953125f,0,0),PxQuat(-.375f,PxVec3(0,1,0))));
    shape->setRestOffset(.00390625f);
    return shape;
}

static PxRigidDynamic* volumeDynamic(PxPhysics& sdk,PxScene& scene,PxU32 mode,bool compound)
{
    if(compound) mode%=80;
    const VolumePartner kinds[]={VolumePartner::Sphere,VolumePartner::Capsule,VolumePartner::Box,
                                 VolumePartner::Hull,VolumePartner::Sdf};
    // Five geometries, then contact wakeup and two remote groups.
    // The remote body's iteration counts matter only while it is active.
    const PxU32 geometry=mode<80?mode/16:mode<96?0:((mode-96)>>1)%5;
    auto* shape=volumeObstacleShape(sdk,0,kinds[geometry]);
    if(!shape) return nullptr;
    const PxU32 variant=(mode>>1)&7;
    auto* body=sdk.createRigidDynamic(PxTransform(PxIdentity));
    if(body)
    {
        body->setMass(variant==1?1.f:8.f);
        body->setMassSpaceInertiaTensor(variant==0?PxVec3(0):PxVec3(.75f,1.25f,1.5f));
        if(variant>=2)
            body->setCMassLocalPose(PxTransform(PxVec3(-.125f,2.25f,.125f),
                variant>=4?PxQuat(.25f,PxVec3(0,0,1)):PxQuat(PxIdentity)));
        body->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,variant!=3);
        if(variant>=3) body->setLinearVelocity(PxVec3(.125f,-.125f,.0625f));
        if(variant>=4) body->setAngularVelocity(PxVec3(.125f,.25f,-.5f));
        if(variant==5) body->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_Z|PxRigidDynamicLockFlag::eLOCK_ANGULAR_X);
        if(variant==6) body->setMaxDepenetrationVelocity(.0625f);
        if(variant==7) body->setSolverIterationCounts(10,2);
        PxShape* second=nullptr;
        if(compound)
        {
            second=volumeObstacleShape(sdk,0,VolumePartner::Sphere);
            if(second) second->setLocalPose(PxTransform(PxVec3(-.25f,2.5f,.125f)));
        }
        if(!body->attachShape(*shape) || (compound && (!second || !body->attachShape(*second))) ||
           !scene.addActor(*body)) PX_RELEASE(body);
        PX_RELEASE(second);
    }
    shape->release();
    if(body && mode>=96)
    {
        body->setGlobalPose(PxTransform(PxVec3(32,0,0)));
        body->setSolverIterationCounts(16,4);
    }
    if(body && mode>=80 && mode<112) body->putToSleep();
    return body;
}
static void dynamicState(const PxRigidDynamic& body,float* dst)
{
    const auto pose=body.getGlobalPose();
    const auto v=body.getLinearVelocity(),w=body.getAngularVelocity();
    const float values[]={pose.p.x,pose.p.y,pose.p.z,pose.q.x,pose.q.y,pose.q.z,pose.q.w,
        v.x,v.y,v.z,w.x,w.y,w.z,body.getWakeCounter(),body.getScene()?(body.isSleeping()?1.f:0.f):-1.f,body.getMass()};
    std::memcpy(dst,values,sizeof(values));
}

static PxRigidDynamic* volumeDriver(PxPhysics& sdk,PxScene& scene,PxU32 mode)
{
    const VolumePartner kinds[]={VolumePartner::Plane,VolumePartner::Sphere,VolumePartner::Capsule,VolumePartner::Box,
                                VolumePartner::Hull,VolumePartner::Mesh,VolumePartner::Field,VolumePartner::Sdf};
    auto* shape=volumeObstacleShape(sdk,0,kinds[mode<128?mode/16:(mode-128)/4]);
    if(!shape) return nullptr;
    auto* body=sdk.createRigidDynamic(PxTransform(PxIdentity));
    if(body)
    {
        body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        if(mode>=128)
        {
            if(mode&2) body->setMaxDepenetrationVelocity(.03125f);
            else body->setRigidDynamicLockFlags(PxRigidDynamicLockFlag::eLOCK_LINEAR_X|PxRigidDynamicLockFlag::eLOCK_ANGULAR_Z);
        }
        else if(mode%16>=10 && mode%16<14) body->setCMassLocalPose(PxTransform(PxVec3(.25f,1.875f,.0625f)));
        if(!body->attachShape(*shape) || !scene.addActor(*body)) PX_RELEASE(body);
    }
    shape->release();
    return body;
}

static void driveVolume(PxRigidDynamic& body,PxU32 mode,PxU32 frame)
{
    const PxU32 motion=mode>=128?5:(mode>>1)&7;
    if(motion==0 || (motion==6 && frame>=8 && frame<16)) return;
    const float u=float(frame<16?frame+1:31-frame)/1024.f;
    PxVec3 offset(0);
    PxQuat rotation(PxIdentity);
    if(motion==1) offset.x=u;
    if(motion==2) offset.y=u;
    if(motion==3) rotation=PxQuat(-u*.25f,PxVec3(0,0,1));
    if(motion==4) rotation=PxQuat(u,PxVec3(1,0,0));
    if(motion>=5)
    {
        offset=motion==7?PxVec3(-u,u,-.5f*u):PxVec3(u,.5f*u,-u);
        rotation=PxQuat(-u,PxVec3(0,0,1));
    }
    body.setKinematicTarget(PxTransform(offset,rotation));
}

static PxRigidStatic* volumeGround(PxPhysics& sdk,PxScene& scene,PxU32 mode,VolumePartner kind=VolumePartner::Plane)
{
    auto* shape=volumeObstacleShape(sdk,mode,kind);
    if(!shape) return nullptr;
    auto* floor=sdk.createRigidStatic(PxTransform(PxIdentity));
    const bool ok=floor && floor->attachShape(*shape) && scene.addActor(*floor);
    if(!ok) PX_RELEASE(floor);
    shape->release();
    return ok?floor:nullptr;
}

// Each pair has one moving actor plus a static or independently moving
// companion. Remove the filtered endpoint's peer when lifting the filter.
static bool volumeCompanion(PxPhysics& sdk,PxScene& scene,PxU32 mode,PxRigidStatic*& floor,PxRigidDynamic*& peer)
{
    if(mode&2) peer=volumeDriver(sdk,scene,16);
    else floor=volumeGround(sdk,scene,0,VolumePartner::Sphere);
    return floor || peer;
}
static void moveDrivers(PxRigidDynamic*& driver,PxRigidStatic*& floor,PxRigidDynamic*& peer,PxU32 mode,PxU32 frame)
{
    if(frame==4)
    {
        if(mode&4) { PX_RELEASE(driver); }
        else { PX_RELEASE(floor); PX_RELEASE(peer); }
    }
    if(driver) driveVolume(*driver,2,frame);
    if(peer) driveVolume(*peer,4,frame);
}
static void initializeFloorBody(PxDeformableVolume& body,PxU32 mode,PxVec4* x,PxVec4* v,PxVec4* c,PxVec4* r)
{
    using Ext=PxDeformableVolumeExt;
    Ext::transform(body,PxTransform(PxVec3((mode&2) && mode<32?.125f:.00390625f,2,0)),1.f,x,v,c,r);
    Ext::updateMass(body,100.f,50.f,x);
    for(PxU32 i=0;i<4;++i) v[i]=PxVec4(0,(mode&8)?.75f:.0625f,0,v[i].w);
    Ext::copyToDevice(body,PxDeformableVolumeDataFlag::eALL,x,v,c,r);
}

static PxRigidStatic* secondHull(PxPhysics& sdk,PxScene& scene,PxRigidStatic& first,PxU32 mode)
{
    PxShape* base=nullptr;
    if(first.getShapes(&base,1)!=1) return nullptr;
    auto* material=sdk.createMaterial(.35f,.15f,0);
    if(!material) return nullptr;
    const bool share=(mode&8)==0;
    auto geometry=static_cast<const PxConvexMeshGeometry&>(base->getGeometry());
    geometry.scale=PxMeshScale(PxVec3(.125f,.25f,.09375f),PxQuat(.25f,PxVec3(0,1,0)));
    auto* shape=share?sdk.createShape(geometry,*material,true):volumeHull(sdk,*material,16);
    material->release();
    if(!shape) return nullptr;
    shape->setRestOffset(.00390625f);
    const PxVec3 center(1.f+(share?.125f:.1875f),2.f,0.f);
    auto* actor=sdk.createRigidStatic(PxTransform(center,PxQuat(.25f,PxVec3(0,0,1))));
    const bool ok=actor && actor->attachShape(*shape) && scene.addActor(*actor);
    shape->release();
    if(!ok) PX_RELEASE(actor);
    return actor;
}

static bool volumeObstacles(PxPhysics& sdk,PxScene& scene,VolumePartner kind,PxU32 mode,
                            PxRigidStatic*& first,PxRigidStatic*& second)
{
    first=second=nullptr;
    if(kind==VolumePartner::Interior)
    {
        if(mode<2) return true;
        const auto g=mode<4?VolumePartner::Sphere:mode<6?VolumePartner::Box:
                     mode<8?VolumePartner::Mesh:VolumePartner::Field;
        first=volumeGround(sdk,scene,0,g);
        PxShape* shape=nullptr;
        if(!first || first->getShapes(&shape,1)!=1) return false;
        if(g==VolumePartner::Sphere) shape->setGeometry(PxSphereGeometry(.046875f));
        else if(g==VolumePartner::Box) shape->setGeometry(PxBoxGeometry(.04f,.05f,.06f));
        else if(g==VolumePartner::Mesh)
        {
            auto geo=static_cast<const PxTriangleMeshGeometry&>(shape->getGeometry());
            geo.scale=PxMeshScale(.03125f);
            shape->setGeometry(geo);
        }
        else
        {
            auto geo=static_cast<const PxHeightFieldGeometry&>(shape->getGeometry());
            geo.rowScale=geo.columnScale=.125f;
            shape->setGeometry(geo);
        }
        shape->setLocalPose(PxTransform(PxVec3(.5f,2.5f,.5f)));
        return true;
    }
    if(kind==VolumePartner::Volume || kind==VolumePartner::TetPair) return true;
    if(kind==VolumePartner::Mixed)
    {
        first=volumeGround(sdk,scene,mode&15,VolumePartner::Plane);
        second=volumeGround(sdk,scene,mode&15,VolumePartner::Sphere);
        return first && second;
    }
    if(kind==VolumePartner::SdfPair)
    {
        const PxU32 format=(mode>>1)&3;
        first=volumeGround(sdk,scene,16+4*format,VolumePartner::Sdf);
        PxShape* base=nullptr;
        if(!first || first->getShapes(&base,1)!=1) return false;
        auto geometry=static_cast<const PxTriangleMeshGeometry&>(base->getGeometry());
        auto* other=(mode&8)?scenesdf::cook((format+1)&3,false,sdk.getPhysicsInsertionCallback()):nullptr;
        if(mode&8)
        {
            if(!other || !other->getSDF()) { PX_RELEASE(other); return false; }
            geometry.triangleMesh=other;
        }
        geometry.scale=PxMeshScale(PxVec3(.5f,.25f,.375f));
        auto* material=sdk.createMaterial(.35f,.15f,0);
        auto* shape=material?sdk.createShape(geometry,*material,true):nullptr;
        PX_RELEASE(material);
        PX_RELEASE(other);
        if(!shape) return false;
        shape->setRestOffset(.00390625f);
        second=sdk.createRigidStatic(PxTransform(PxVec3(1.46875f,2.f,0)));
        const bool ok=second && second->attachShape(*shape) && scene.addActor(*second);
        shape->release();
        return ok;
    }
    if(kind==VolumePartner::HullPair)
    {
        first=volumeGround(sdk,scene,32+(mode&7),VolumePartner::Hull);
        if(!first) return false;
        second=secondHull(sdk,scene,*first,mode);
        return second!=nullptr;
    }
    if(kind==VolumePartner::Filtered)
    {
        first=volumeGround(sdk,scene,0,(mode&2)?VolumePartner::Sphere:VolumePartner::Plane);
        if(mode&8)
            second=volumeGround(sdk,scene,0,(mode&2)?VolumePartner::Plane:VolumePartner::Sphere);
        return first && (!(mode&8) || second);
    }
    first=volumeGround(sdk,scene,mode,kind);
    return first!=nullptr;
}

static PxDeformableElementFilter* filterRigid(PxPhysics& sdk,PxDeformableVolume& volume,PxRigidActor& rigid,PxU32 mode)
{
    PxDeformableElementFilterData data;
    const PxU32 side=(mode>>2)&1;
    data.actor[side]=&volume;
    data.actor[1-side]=&rigid;
    PxU32 id=0,count=1;
    data.groupElementCounts[side]={&count,4,1};
    data.groupElementIndices[side]={&id,4,1};
    return sdk.createDeformableElementFilter(data);
}

static bool worldTet(PxU32 mode) { return (mode&2) && !(mode&16); }

static bool anchorObstacles(PxPhysics& sdk,PxScene& scene,VolumePartner kind,PxU32 mode,
                            PxRigidStatic*& floor,PxRigidStatic*& ball)
{
    if((mode&16) || ((kind==VolumePartner::AnchorIdentity || kind==VolumePartner::AnchorPair) && worldTet(mode)))
    {
        floor=sdk.createRigidStatic((mode&16)?PxTransform(PxVec3(.5f,1.f,.25f)):PxTransform(PxIdentity));
        if(!floor || !scene.addActor(*floor)) return false;
    }
    return !(mode&32) || (ball=volumeGround(sdk,scene,0,VolumePartner::Sphere))!=nullptr;
}

static PxDeformableAttachment* anchorVolume(PxPhysics& sdk,PxDeformableVolume& volume,PxRigidActor* rigid,const PxVec4* points,PxU32 mode)
{
    using Type=PxDeformableAttachmentTargetType;
    PxDeformableAttachmentData d;
    const PxU32 a=(mode>>3)&1,b=1-a,count=(mode&4)?2:1;
    const bool tet=(mode&2)!=0;
    const PxU32 indices[]={0,tet?0u:2u};
    const PxVec4 weights[]={PxVec4(.5f,.125f,.125f,.25f),PxVec4(.25f,.25f,.375f,.125f)};
    PxVec4 targets[2];
    for(PxU32 i=0;i<count;++i)
    {
        PxVec3 x=points[indices[i]].getXYZ();
        if(tet)
        {
            x=PxVec3(0);
            const auto* mesh=volume.getSimulationMesh();
            for(PxU32 j=0;j<4;++j)
            {
                const PxU32 idx=(mesh->getTetrahedronMeshFlags()&PxTetrahedronMeshFlag::e16_BIT_INDICES)?static_cast<const PxU16*>(mesh->getTetrahedrons())[j]:
                                                        static_cast<const PxU32*>(mesh->getTetrahedrons())[j];
                x+=points[idx].getXYZ()*weights[i][j];
            }
        }
        if(rigid) x=rigid->getGlobalPose().transformInv(x);
        targets[i]=PxVec4(x,0);
    }
    d.actor[a]=&volume;
    d.actor[b]=rigid;
    d.type[a]=tet?Type::eTETRAHEDRON:Type::eVERTEX;
    d.type[b]=rigid?Type::eRIGID:Type::eWORLD;
    d.indices[a]={indices,4,count};
    if(tet) d.coords[a]={weights,16,count};
    d.coords[b]={targets,16,count};
    d.pose[b]=PxTransform(PxVec3(.001953125f,0,0));
    return sdk.createDeformableAttachment(d);
}
static void moveAnchor(PxDeformableAttachment*& anchor,PxU32 mode,PxU32 frame)
{
    if(frame==24) { PX_RELEASE(anchor); return; }
    // Stock CUDA lacks updatePose for world tetrahedra.
    if(worldTet(mode)) return;
    if(frame==6) anchor->updatePose(PxTransform(PxVec3(.00390625f,.001953125f,0)));
    if(frame==15) anchor->updatePose(PxTransform(PxVec3(0,0,.001953125f),PxQuat(.00390625f,PxVec3(1,0,0))));
}

static PxFilterFlags suppressVolumeTwins(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                                         PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return a.word2 && b.word2?PxFilterFlag::eSUPPRESS:PxFilterFlag::eDEFAULT;
}

static PxU32 anchorMotion(PxU32 mode)
{
    const PxU32 variants[]={0,3,5,6,1,4,5,7};
    return 16+2*variants[(mode/8)%8]+mode%2;
}
static PxRigidDynamic* anchorDriver(PxPhysics& sdk,PxScene& scene,PxU32 mode)
{
    const PxU32 variant=mode>=128?8+mode%2:2*((mode/8)%8)+mode%2;
    auto* driver=mode<64?volumeDriver(sdk,scene,anchorMotion(mode)):volumeDynamic(sdk,scene,variant,false);
    if(driver && !(mode&32))
    {
        PxShape* shape=nullptr;
        if(driver->getShapes(&shape,1)!=1) { PX_RELEASE(driver); return nullptr; }
        shape->setLocalPose(PxTransform(PxVec3(-12,0,0)));
    }
    if(driver && mode>=128 && !(mode&16)) driver->putToSleep();
    return driver;
}
static bool moveEndpoint(PxScene& scene,PxRigidDynamic& driver,PxU32 mode,PxU32 frame)
{
    if(mode<64) driveVolume(driver,anchorMotion(mode),frame);
    if(mode>=128 && (mode&16))
    {
        if(frame==3) scene.removeActor(driver);
        if(frame==5 && !scene.addActor(driver)) return false;
    }
    return true;
}

static PxVec4 tetWeights(const PxDeformableVolume& volume,const PxVec4& w)
{
    auto* mesh=volume.getSimulationMesh();
    const auto* ids=mesh->getTetrahedrons();
    PxVec4 weights;
    for(PxU32 k=0;k<4;++k)
    {
        const PxU32 v=(mesh->getTetrahedronMeshFlags()&PxTetrahedronMeshFlag::e16_BIT_INDICES)?
                       static_cast<const PxU16*>(ids)[k]:static_cast<const PxU32*>(ids)[k];
        weights[k]=w[v];
    }
    return weights;
}

static PxDeformableAttachment* attachVolumes(PxPhysics& sdk,PxDeformableVolume& target,PxDeformableVolume& tip,PxU32 mode)
{
    const PxU32 indices[]={0,0};
    const PxVec4 w0[]={tetWeights(target,PxVec4(.5f,.25f,.25f,0)),tetWeights(target,PxVec4(.5625f,.234375f,.203125f,0))};
    const PxVec4 w1[]={tetWeights(tip,PxVec4(1,0,0,0)),tetWeights(tip,PxVec4(.875f,0,.125f,0))};
    PxDeformableAttachmentData d;
    const PxU32 i=(mode>>4)&1,n=(mode&4)?2:1;
    d.actor[i]=&target;
    d.actor[1-i]=&tip;
    d.type[0]=d.type[1]=PxDeformableAttachmentTargetType::eTETRAHEDRON;
    d.indices[0]=d.indices[1]={indices,sizeof(PxU32),n};
    d.coords[i]={w0,sizeof(PxVec4),n};
    d.coords[1-i]={w1,sizeof(PxVec4),n};
    return sdk.createDeformableAttachment(d);
}
