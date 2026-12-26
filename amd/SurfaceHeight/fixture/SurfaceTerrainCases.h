// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCook.h"
static PxRigidStatic* addSurfaceField(PxPhysics& sdk,PxScene& scene,PxU32 mode,PxU32 kind)
{
    auto* mesh=scenesdf::cook((mode>>1)&3,false,sdk.getPhysicsInsertionCallback());
    const bool grid=kind==43;
    const PxVec3 center(grid?2.f:.375f,grid?2.f:.375f,(mode&32)?-.53515625f:-.52734375f);
    auto* rigid=sdk.createRigidStatic(PxTransform(center,PxQuat((mode&8)?.125f:0.f,PxVec3(0,0,1))));
    auto* mat=sdk.createMaterial(.375f,(mode&8)?.25f:0.f,0);
    PxMeshScale scale;
    if(mode&16) scale=PxMeshScale(PxVec3(1.125f,.875f,1),PxQuat(.25f,PxVec3(0,0,1)));
    auto* shape=rigid && mat && mesh && mesh->getSDF()?PxRigidActorExt::createExclusiveShape(*rigid,
        PxTriangleMeshGeometry(mesh,scale),*mat):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(mat);
    if(!shape || !scene.addActor(*rigid)) PX_RELEASE(rigid);
    return rigid;
}
static PxRigidStatic* addSurfaceTerrain(PxPhysics& sdk,PxScene& scene,PxU32 mode,PxU32 kind,
                                        bool layered=false,bool reflected=false)
{
    const bool field=kind==34 || kind==35,grid=kind==33 || kind==35;
    const bool single=kind==31;
    const PxU32 dim=grid?11:5;
    const float step=grid?.5f:.375f;
    const float dz=(mode&32) && !grid?-.03515625f:-.02734375f;
    const PxVec3 origin=single || layered?PxVec3(0,0,dz):field?
        PxVec3(-.1875f,grid?4.375f:1.3125f,dz):PxVec3(-.1875f,-.1875f,dz);
    const PxQuat pose=field?PxQuat(PxHalfPi,PxVec3(1,0,0)):
        PxQuat(!single && (mode&2)?.0625f:0.f,PxVec3(0,0,1));
    auto* rigid=sdk.createRigidStatic(PxTransform(origin,pose));
    auto* mat=sdk.createMaterial(.375f,(mode&8)?.25f:0.f,0);
    PxShape* shape=nullptr;
    if(rigid && mat && field)
    {
        PxHeightFieldSample samples[121]={};
        for(PxU32 i=0;i<dim*dim;++i)
        {
            if((i^mode)&1) samples[i].setTessFlag();
            if(mode&4) samples[i].height=PxI16(int(i%5)-2);
            if((mode&2) && i%3==1) samples[i].materialIndex1=PxHeightFieldMaterial::eHOLE;
        }
        PxHeightFieldDesc desc;
        desc.nbRows=desc.nbColumns=dim;
        desc.samples.data=samples;
        desc.samples.stride=sizeof(*samples);
        auto* hf=PxCreateHeightField(desc,sdk.getPhysicsInsertionCallback());
        if(hf) shape=PxRigidActorExt::createExclusiveShape(*rigid,
            PxHeightFieldGeometry(hf,PxMeshGeometryFlags(),.001953125f,step,step),*mat);
        PX_RELEASE(hf);
    }
    else if(rigid && mat)
    {
        PxVec3 points[121]={{-2,-2,0},{5,-2,0},{-2,5,0}};
        PxU32 indices[600]={0,1,2},w=0;
        if(!single) for(PxU32 i=0;i<dim*dim;++i)
        {
            const float z=mode&4?float(int(i%5)-2)*.001953125f:0.f;
            points[i]=PxVec3(float(i%dim)*step,float(i/dim)*step,z);
            if(i%dim==dim-1 || i/dim==dim-1) continue;
            indices[w++]=i; indices[w++]=i+1; indices[w++]=i+dim;
            indices[w++]=i+1; indices[w++]=i+1+dim; indices[w++]=i+dim;
        }
        // Four faces at distinct depths cover the same test triangle.
        if(layered)
        {
            for(PxU32 i=0;i<4;++i)
            {
                const float z=-float(i)*.001953125f;
                points[3*i]=PxVec3(-.125f,-.125f,z);
                points[3*i+1]=PxVec3(1.5f,-.125f,z);
                points[3*i+2]=PxVec3(-.125f,1.5f,z);
            }
            for(PxU32 i=0;i<12;++i) indices[i]=i;
            w=12;
        }
        // Pre-reflect the source triangle and restore its front face so
        // each sign mask represents the same oriented world-space ground.
        PxMeshScale scale;
        if(single && reflected)
        {
            scale=PxMeshScale(PxVec3(mode&2?-1.f:1.f,mode&4?-1.f:1.f,mode&8?-1.f:1.f));
            for(PxU32 i=0;i<3;++i) points[i]=points[i].multiply(scale.scale);
            if(scale.hasNegativeDeterminant())
            {
                indices[1]=2;
                indices[2]=1;
            }
        }
        PxTriangleMeshDesc desc;
        desc.points={points,sizeof(PxVec3),single?3u:(layered?12u:dim*dim)};
        desc.triangles={indices,sizeof(PxU32)*3,single?1u:w/3};
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        auto* mesh=PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
        if(!single && (mode&16)) scale=PxMeshScale(PxVec3(1.125f,.875f,1),PxQuat(.25f,PxVec3(0,0,1)));
        if(mesh) shape=PxRigidActorExt::createExclusiveShape(*rigid,PxTriangleMeshGeometry(mesh,scale),*mat);
        PX_RELEASE(mesh);
    }
    PX_RELEASE(mat);
    if(!shape || !scene.addActor(*rigid)) PX_RELEASE(rigid);
    return rigid;
}
