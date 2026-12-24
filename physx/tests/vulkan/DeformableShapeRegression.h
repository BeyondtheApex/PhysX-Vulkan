// SPDX-License-Identifier: Apache-2.0
// Detached simulation shapes own both the cooked mesh and its material.
static bool testDeformableShapes(PxPhysics& physics)
{
    const PxU32 shapes=physics.getNbShapes();
    const PxU32 volumes=physics.getNbDeformableVolumeMaterials();
    const PxU32 surfaces=physics.getNbDeformableSurfaceMaterials();
    const PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 triangles[]={0,2,1,0,1,3,0,3,2,1,2,3};
    PxTriangleMeshDesc desc;
    desc.points.count=4;
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=points;
    desc.triangles.count=4;
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.data=triangles;
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=physics.getPhysicsInsertionCallback();
    PxDeformableVolumeMesh* asset=PxDeformableVolumeExt::createDeformableVolumeMeshNoVoxels(params,desc,insert);
    PxTriangleMesh* mesh=PxCreateTriangleMesh(params,desc,insert);
    PxDeformableVolumeMaterial* v[2]={};
    PxDeformableSurfaceMaterial* s[2]={};
    PxMaterial* rigid[2]={};
    PxShape *volume=nullptr,*surface=nullptr;
    auto verify=[&]() {
        if(!asset || !mesh) return false;
        auto* tetra=asset->getCollisionMesh();
        const PxU32 tc=tetra->getReferenceCount(),mc=mesh->getReferenceCount();
        for(PxU32 i=0;i<2;++i)
        {
            rigid[i]=physics.createMaterial(.1f,.2f,.3f);
            v[i]=physics.createDeformableVolumeMaterial(900.f+i,.2f,.1f);
            s[i]=physics.createDeformableSurfaceMaterial(400.f+i,.3f,.2f);
            if(!rigid[i] || !v[i] || !s[i]) return false;
        }
        const PxShapeFlags flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
        volume=physics.createShape(PxTetrahedronMeshGeometry(tetra),v,1,true,flags);
        surface=physics.createShape(PxTriangleMeshGeometry(mesh),s,1,true,flags);
        if(!volume || !surface || !volume->isExclusive() || !surface->isExclusive() ||
           volume->getFlags()!=flags || surface->getFlags()!=flags ||
           volume->getNbMaterials()!=1 || surface->getNbMaterials()!=1 ||
           tetra->getReferenceCount()!=tc+1 || mesh->getReferenceCount()!=mc+1 ||
           physics.getNbShapes()!=shapes+2) return false;
        asset->release();
        asset=nullptr;
        mesh->release();
        mesh=nullptr;
        for(PxU32 i=0;i<17;++i)
        {
            PxDeformableVolumeMaterial* a=nullptr;
            PxDeformableSurfaceMaterial* b=nullptr;
            PxU32 j=i%2,k=1-j;
            if(volume->getDeformableVolumeMaterials(&a,1)!=1 || a!=v[j] ||
               surface->getDeformableSurfaceMaterials(&b,1)!=1 || b!=s[j] ||
               volume->getDeformableVolumeMaterials(&a,1,1) || surface->getDeformableSurfaceMaterials(&b,1,1) ||
               v[j]->getReferenceCount()!=2 || s[j]->getReferenceCount()!=2 ||
               v[k]->getReferenceCount()!=1 || s[k]->getReferenceCount()!=1) return false;
            auto* first=volume->getMaterialFromInternalFaceIndex(0);
            auto* other=surface->getMaterialFromInternalFaceIndex(0);
#ifdef TEST_CUDA
            if(i==0) std::printf("CUDA FEM face lookup matches volume/surface/distractor V/S %u %u %u %u\n",
                                unsigned(first==v[j]),unsigned(other==s[j]),unsigned(first==rigid[j]),unsigned(other==rigid[j]));
#else
            if(first!=v[j] || other!=s[j]) return false;
#endif
            volume->setDeformableVolumeMaterials(v+k,1);
            surface->setDeformableSurfaceMaterials(s+k,1);
        }
        return v[1]->getReferenceCount()==2 && s[1]->getReferenceCount()==2;
    };
    bool ok=verify();
    for(auto* p:rigid) if(p) p->release();
    for(auto* p:v) if(p) p->release();
    for(auto* p:s) if(p) p->release();
    if(volume) volume->release();
    if(surface) surface->release();
    if(asset) asset->release();
    if(mesh) mesh->release();
    ok=ok && physics.getNbShapes()==shapes && physics.getNbDeformableVolumeMaterials()==volumes &&
       physics.getNbDeformableSurfaceMaterials()==surfaces;
    if(ok) std::puts("Public FEM shapes: cooked volume and surface, 17 replacements, mesh and material lifetime passed");
    return ok;
}
