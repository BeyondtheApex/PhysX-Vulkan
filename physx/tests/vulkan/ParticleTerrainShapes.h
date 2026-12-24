// SPDX-License-Identifier: Apache-2.0
#pragma once

bool addMesh(PxPhysics& sdk,PxRigidActor& floor,PxMaterial& solid,bool triangle)
{
    PxCookingParams cooking(sdk.getTolerancesScale());
    cooking.buildGPUData=true;
    if(triangle)
    {
        PxVec3 points[]={{-1,.265625f,-1},{-1,.265625f,2},{2,.265625f,-1}};
        PxU32 indices[]={0,1,2};
        PxTriangleMeshDesc mesh;
        mesh.points.data=points; mesh.points.count=3; mesh.points.stride=sizeof(PxVec3);
        mesh.triangles.data=indices; mesh.triangles.count=1; mesh.triangles.stride=3*sizeof(PxU32);
        auto* tri=PxCreateTriangleMesh(cooking,mesh,sdk.getPhysicsInsertionCallback());
        if(!tri) return false;
        auto* shape=PxRigidActorExt::createExclusiveShape(floor,PxTriangleMeshGeometry(tri),solid);
        tri->release();
        return shape!=nullptr;
    }
    else
    {
        PxVec3 points[8];
        for(PxU32 k=0;k<8;++k) points[k]=PxVec3((k&1)?1.f:-1.f,(k&2)?.265625f:-.265625f,(k&4)?1.f:-1.f);
        PxConvexMeshDesc hull;
        hull.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        hull.points.data=points; hull.points.count=8; hull.points.stride=sizeof(PxVec3);
        auto* mesh=PxCreateConvexMesh(cooking,hull,sdk.getPhysicsInsertionCallback());
        if(!mesh) return false;
        auto* shape=PxRigidActorExt::createExclusiveShape(floor,PxConvexMeshGeometry(mesh),solid);
        mesh->release();
        return shape!=nullptr;
    }
}

bool addField(PxPhysics& sdk,PxRigidActor& floor,PxMaterial& solid)
{
    PxHeightFieldSample samples[16]={};
    PxHeightFieldDesc desc;
    desc.nbRows=desc.nbColumns=4;
    desc.samples.data=samples;
    desc.samples.stride=sizeof(PxHeightFieldSample);
    auto* field=PxCreateHeightField(desc,sdk.getPhysicsInsertionCallback());
    if(!field) return false;
    const PxHeightFieldGeometry geometry(field,PxMeshGeometryFlags(),1,1,1);
    auto* shape=PxRigidActorExt::createExclusiveShape(floor,geometry,solid);
    field->release();
    if(shape) shape->setLocalPose(PxTransform(PxVec3(-1.25f,.265625f,-1.25f)));
    return shape!=nullptr;
}
