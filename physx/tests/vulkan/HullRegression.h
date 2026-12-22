// SPDX-License-Identifier: Apache-2.0
#pragma once

// Ignore scheduling order across actors, but preserve every point's order
// within a patch, including repetitions on incident features.
struct HullLog final : ContactLog
{
    struct Entry
    {
        PxRigidDynamic* actor;
        unsigned count;
        PxContactPairPoint contacts[6];
    };
    std::vector<Entry> entries;
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        for(auto& e:entries) if(h.actors[0]==e.actor || h.actors[1]==e.actor)
        {
            if(count!=1 || e.count || !(pairs[0].events&PxPairFlag::eNOTIFY_TOUCH_FOUND))
            { valid=false; return; }
            e.count=pairs[0].extractContacts(e.contacts,6);
            valid &= e.count>0 && e.count<=4 && e.count==pairs[0].contactCount;
            return;
        }
        valid=false;
    }
};

// QuickHull can merge features at the GPU limits. Supply the exact 64
// vertices, 96 edges and 32-sided caps to the SDK cook for this boundary.
static PxConvexMesh* cookMaxPrism(PxPhysics& physics,const PxVec3* v)
{
    PxHullPolygon faces[34]={};
    PxU32 indices[192];
    faces[0]={{0,-1,0,-0.5f},32,0};
    faces[1]={{0,1,0,-0.5f},32,32};
    for(unsigned i=0;i<32;++i)
    {
        const unsigned j=(i+1)%32,k=64+4*i;
        indices[i]=i;
        indices[32+i]=63-i;
        indices[k]=i; indices[k+1]=i+32; indices[k+2]=j+32; indices[k+3]=j;
        const PxPlane p(v[i],v[i+32],v[j+32]);
        faces[2+i]={{p.n.x,p.n.y,p.n.z,p.d},4,PxU16(k)};
    }
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    PxConvexMeshDesc desc;
    desc.points.count=64; desc.points.stride=sizeof(*v); desc.points.data=v;
    desc.polygons.count=34; desc.polygons.stride=sizeof(*faces); desc.polygons.data=faces;
    desc.indices.count=192; desc.indices.stride=sizeof(*indices); desc.indices.data=indices;
    auto* mesh=PxCreateConvexMesh(params,desc,physics.getPhysicsInsertionCallback());
    if(mesh && !mesh->isGpuCompatible()) { mesh->release(); return nullptr; }
    return mesh;
}

static bool testHullBatch(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    Dispatcher dispatcher;
    HullLog log;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&log;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    auto* material=physics.createMaterial(0.5f,0.5f,0);
    auto* ground=physics.createRigidStatic(PxTransform(PxVec3(0),PxQuat(0.5f,0.5f,0.5f,0.5f)));
    auto* surface=physics.createShape(PxPlaneGeometry(),*material);
    ground->attachShape(*surface);
    surface->release();
    scene->addActor(*ground);
    std::vector<PxRigidStatic*> supports;
    unsigned row=0;
    bool ok=true;
    for(unsigned sides:{3u,5u,8u,16u,17u,32u})
    {
        PxVec3 v[64];
        for(unsigned i=0;i<sides;++i)
        {
            float a=PxTwoPi*float(i)/float(sides);
            v[i]=PxVec3(PxCos(a),-0.5f,PxSin(a));
            v[i+sides]=PxVec3(v[i].x,0.5f,v[i].z);
        }
        auto* mesh=sides==32 ? cookMaxPrism(physics,v) : cookHull(physics,v,sides*2);
        if(!mesh) { std::printf("Hull cooking failed for %u sides\n",sides); ok=false; break; }
        PxHullPolygon face;
        unsigned largest=0;
        for(unsigned i=0;i<mesh->getNbPolygons();++i)
            if(mesh->getPolygonData(i,face)) largest=PxMax(largest,unsigned(face.mNbVerts));
        std::printf("Prism %u, cooked vertices %u, faces %u, largest face %u\n",
            sides,mesh->getNbVertices(),mesh->getNbPolygons(),largest);
        ok &= mesh->getNbVertices()==sides*2 && mesh->getNbPolygons()==sides+2 && largest==PxMax(4u,sides);
        for(unsigned variant=0;variant<3;++variant)
        {
            const PxMeshScale scale=variant ? PxMeshScale(PxVec3(1.25f,0.85f,0.7f),
                PxQuat(0.42f,variant==1 ? PxVec3(0,1,0) : PxVec3(0,0,1))) : PxMeshScale();
            const PxQuat q=variant==2 ? PxQuat(0.63f,PxVec3(1,0,0)) : PxQuat(PxIdentity);
            float height=0;
            for(unsigned i=0;i<2*sides;++i) height=PxMax(height,-q.rotate(scale.transform(v[i])).y);
            const float x=4.f*(float(3*row+variant)-9.f);
            auto* body=physics.createRigidDynamic(PxTransform(PxVec3(x,height-0.01f,0),q));
            auto* shape=physics.createShape(PxConvexMeshGeometry(mesh,scale),*material);
            body->attachShape(*shape);
            shape->release();
            body->setLinearVelocity(PxVec3(0,-0.5f,0));
            scene->addActor(*body);
            HullLog::Entry entry={};
            entry.actor=body;
            log.entries.push_back(entry);
        }
        // Exercise the same cooked data from all five mesh paths in
        // one submission. The long capsule spans the polygon with both
        // endpoints outside, requiring ordered edge contacts.
        for(unsigned variant=0;variant<8;++variant)
        {
            const bool tilted=variant>=3 && variant<6;
            const PxQuat q=tilted ? PxQuat(0.28f,0.f,0.f,0.96f) : PxQuat(PxIdentity);
            const PxVec3 origin(6.f*(float(row)-2.5f),2,5.f+4.f*float(variant));
            auto* support=physics.createRigidStatic(PxTransform(origin,q));
            PxMeshScale scale(PxVec3(1.25f,1,0.75f),PxQuat(0.42f,PxVec3(0,1,0)));
            auto* hull=physics.createShape(PxConvexMeshGeometry(mesh,scale),*material);
            support->attachShape(*hull);
            hull->release();
            scene->addActor(*support);
            supports.push_back(support);
            const PxMeshScale topScale(PxVec3(0.625f,0.5f,0.5f),PxQuat(0.31f,PxVec3(0,1,0)));
            auto* shape=variant==6 ? physics.createShape(PxBoxGeometry(0.375f,0.25f,0.3125f),*material) :
                variant==7 ? physics.createShape(PxConvexMeshGeometry(mesh,topScale),*material) :
                variant%3==0 ? physics.createShape(PxSphereGeometry(0.25f),*material) :
                physics.createShape(PxCapsuleGeometry(0.25f,variant%3==1 ? 0.25f : 1.75f),*material);
            auto* body=physics.createRigidDynamic(PxTransform(origin+q.rotate(PxVec3(0,0.74f,0.0625f)),q));
            body->attachShape(*shape);
            shape->release();
            body->setLinearVelocity(PxVec3(0,-0.5f,0));
            scene->addActor(*body);
            HullLog::Entry entry={};
            entry.actor=body;
            log.entries.push_back(entry);
        }
        ++row;
        mesh->release();
    }
    PxU32 error=0;
    ok &= scene->simulate(1.f/60.f) && scene->fetchResults(true,&error) && !error && log.valid;
    unsigned points=0;
    for(unsigned i=0;i<log.entries.size();++i)
    {
        const auto& e=log.entries[i];
        const unsigned variant=i%11;
        if(variant<3) ok &= e.count>0 && (variant==2 || e.count==(i<3 ? 3u : 4u));
        else if(variant<9) ok &= e.count==(variant%3==0 ? 1u : 2u);
        else ok &= e.count>=3 && e.count<=4;
        for(unsigned j=0;j<e.count;++j)
        {
            const auto& c=e.contacts[j];
            ok &= c.position.isFinite() && c.normal.isNormalized() && c.impulse.isFinite() && PxIsFinite(c.separation);
            std::fprintf(trace,"h %u %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                i,j,e.count,c.position.x,c.position.y,c.position.z,c.normal.x,c.normal.y,c.normal.z,
                c.separation,c.impulse.x,c.impulse.y,c.impulse.z);
            ++points;
        }
        e.actor->release();
    }
    for(auto* support:supports) support->release();
    ground->release();
    material->release();
    scene->release();
    std::printf("Cooked prism batch: %zu instances, %u points: %s\n",log.entries.size(),points,ok ? "PASS" : "FAIL");
    return ok;
}
