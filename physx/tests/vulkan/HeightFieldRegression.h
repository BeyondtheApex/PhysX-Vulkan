// SPDX-License-Identifier: Apache-2.0
#pragma once

struct FieldLog final : ContactLog
{
    struct Entry
    {
        PxRigidDynamic* actor;
        unsigned events,patches,count;
        PxContactPairPoint hits[24];
    };
    std::vector<Entry> entries;
    void onContact(const PxContactPairHeader& h,const PxContactPair* pairs,PxU32 count) override
    {
        for(auto& e:entries) if(h.actors[0]==e.actor || h.actors[1]==e.actor)
        {
            if(count!=1 || e.events) { valid=false; return; }
            const auto& p=pairs[0];
            e.events=unsigned(p.events);
            e.patches=p.patchCount;
            e.count=p.extractContacts(e.hits,24);
            valid &= e.patches<=4 && e.count+(padded ? e.patches : 0)==p.contactCount && e.count<=6*e.patches;
            const bool swapped=p.shapes[0]->getGeometry().getType()==PxGeometryType::eHEIGHTFIELD;
            for(unsigned j=0;j<e.count;j++)
            {
                const auto& hit=e.hits[j];
                valid &= (swapped ? hit.internalFaceIndex1 : hit.internalFaceIndex0)==PX_MAX_U32 &&
                         hit.normal.isNormalized() && hit.position.isFinite() && hit.impulse.isFinite();
            }
            return;
        }
        valid=false;
    }
};

// Keep the probes further apart than the contact margins, including on
// the cropped boundary of the field. No inter-probe solver dependencies.
static bool testHeightField(PxPhysics& physics,DeviceContext& context,FILE* trace,bool average=false)
{
    Dispatcher dispatcher;
    FieldLog log;
    PxSceneDesc desc(physics.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=notifyContacts;
    desc.simulationEventCallback=&log;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    log.padded=average;
    if(average) desc.flags|=PxSceneFlag::eENABLE_AVERAGE_POINT;
    desc.solverType=PxSolverType::eTGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    const PxTransform pose(PxVec3(-8,3,-6),PxQuat(0.5f,0.5f,0.5f,0.5f));
    desc.gravity=pose.rotate(PxVec3(0,-9.81f,0));
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    auto* scene=physics.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(physics,desc,context);
#endif
    if(!scene) return false;
    constexpr unsigned rows=35,cols=41;
    constexpr float sx=1.25f,sy=1.f/64.f,sz=0.875f;
    std::vector<PxHeightFieldSample> samples(rows*cols);
    for(unsigned r=0;r<rows;r++) for(unsigned c=0;c<cols;c++)
    {
        auto& s=samples[r*cols+c];
        s.height=r<16 ? PxI16(-4) : PxI16(int((r*13+c*7+r*c*3)%19)-9);
        s.materialIndex0=0;
        s.materialIndex1=0;
        if((r+c)%2) s.setTessFlag();
    }
    for(unsigned c=0;c<cols;c++)
    {
        auto& s=samples[8*cols+c];
        s.materialIndex0=PxHeightFieldMaterial::eHOLE;
        s.materialIndex1=PxHeightFieldMaterial::eHOLE;
        if(c%2) s.setTessFlag();
    }
    PxHeightFieldDesc grid;
    grid.nbRows=rows;
    grid.nbColumns=cols;
    grid.samples.data=samples.data();
    grid.samples.stride=sizeof(samples[0]);
    auto* field=PxCreateHeightField(grid,physics.getPhysicsInsertionCallback());
    if(!field) { scene->release(); return false; }
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* ground=physics.createRigidStatic(pose);
    auto* surface=physics.createShape(PxHeightFieldGeometry(field,PxMeshGeometryFlags(),sy,sx,sz),*mat);
    bool ok=surface && ground->attachShape(*surface) && scene->addActor(*ground);
    auto* ball=physics.createShape(PxSphereGeometry(0.375f),*mat);
    for(unsigned i=0;i<143 && ok;i++)
    {
        const unsigned r=2+3*(i/13),c=2+3*(i%13);
        const float u=r==8 ? 0.5f : r==11 ? 0.f : r<=14 ? 0.25f : (i%5)*0.21875f;
        const float v=r==11 ? 0.f : r==8 ? 0.5f : r<=14 ? 0.125f : (i%7)*0.15625f;
        const float y=(r<=14 ? -4.f : field->getHeight(float(r)+u,float(c)+v))*sy+0.375f;
        const PxVec3 center((float(r)+u)*sx,y,(float(c)+v)*sz);
        auto* b=physics.createRigidDynamic(PxTransform(pose.transform(center)));
        b->setSolverIterationCounts(8,3);
        ok &= b->attachShape(*ball) && scene->addActor(*b);
        FieldLog::Entry e={};
        e.actor=b;
        log.entries.push_back(e);
    }
    // A second row shares the surface and the dispatch with the spheres.
    // Cross cell diagonals and exercise independent contact impulses.
    auto* capsule=physics.createShape(PxCapsuleGeometry(0.375f,0.25f),*mat);
    for(unsigned i=0;i<13 && ok;i++)
    {
        const PxVec3 center(0.5f*sx,0.375f-4.f*sy,(2.375f+3*i)*sz);
        auto* b=physics.createRigidDynamic(PxTransform(pose.transform(center)));
        b->setSolverIterationCounts(8,3);
        ok &= b->attachShape(*capsule) && scene->addActor(*b);
        FieldLog::Entry e={};
        e.actor=b;
        log.entries.push_back(e);
    }
    capsule->release();
    // A third row shares one cooked, nonuniformly scaled hull across
    // instances. Its bottom pentagon spans several field triangles.
    PxVec3 vertices[10];
    for(unsigned i=0;i<5;i++) {
        const float angle=PxTwoPi*i/5;
        vertices[i]=PxVec3(PxCos(angle),PxSin(angle),-1);
        vertices[i+5]=PxVec3(PxCos(angle),PxSin(angle),1);
    }
    auto* hull=cookHull(physics,vertices,10);
    if(!hull) return false;
    auto* poly=physics.createShape(PxConvexMeshGeometry(hull,PxMeshScale(PxVec3(0.4f,0.3125f,0.375f))),*mat);
    auto* box=physics.createShape(PxBoxGeometry(0.4f,0.3125f,0.375f),*mat);
    hull->release();
    for(unsigned i=0;i<13 && ok;i++)
    {
        const PxVec3 center(3.75f*sx,0.375f-4.f*sy,(2.375f+3*i)*sz);
        auto* b=physics.createRigidDynamic(PxTransform(pose.transform(center)));
        b->setSolverIterationCounts(8,3);
        ok &= b->attachShape(i%2 ? *poly : *box) && scene->addActor(*b);
        FieldLog::Entry e={};
        e.actor=b;
        log.entries.push_back(e);
    }
    poly->release();
    box->release();
    unsigned points=0,patches=0;
    for(unsigned f=0;f<6 && ok;f++)
    {
        for(auto& e:log.entries) e.count=e.patches=e.events=0;
        PxU32 error=0;
        ok &= scene->simulate(1.f/60.f) && scene->fetchResults(true,&error) && !error && log.valid;
        for(unsigned i=0;i<log.entries.size();i++)
        {
            const auto& e=log.entries[i];
            const auto pos=e.actor->getGlobalPose().p,vel=e.actor->getLinearVelocity();
            const bool hole=i/13==2;
            if(i<65) ok &= hole ? e.count==0 && !e.events && vel.z<0 :
                               e.count>0 && e.patches==1 && PxAbs(vel.z)<1e-5f;
            if(i>=143) ok &= e.count>=(i>=156 ? 3u : 2u) && e.patches==1;
            ok &= pos.isFinite() && vel.isFinite();
            std::fprintf(trace,"g %u %u %u %u %u %.9g %.9g %.9g %.9g %.9g %.9g",f+(average ? 6 : 0),i,e.events,e.patches,e.count,
                         pos.x,pos.y,pos.z,vel.x,vel.y,vel.z);
            for(unsigned j=0;j<e.count;j++)
            {
                const auto& h=e.hits[j];
                const unsigned face=h.internalFaceIndex0==PX_MAX_U32 ? h.internalFaceIndex1 : h.internalFaceIndex0;
                // Padded CUDA streams with multiple hits use inconsistent
                // face offsets. Check these against the ordinary CUDA run.
#ifdef TEST_CUDA
                if(!average || e.count==1)
#endif
                    ok &= face/2<rows*cols && field->getTriangleMaterialIndex(face)!=PxHeightFieldMaterial::eHOLE;
                std::fprintf(trace," %u %u %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g",
                             h.internalFaceIndex0,h.internalFaceIndex1,h.position.x,h.position.y,h.position.z,
                             h.normal.x,h.normal.y,h.normal.z,h.separation,h.impulse.x,h.impulse.y,h.impulse.z);
            }
            std::fputc('\n',trace);
            points+=e.count;
            patches+=e.patches;
        }
    }
    for(auto& e:log.entries) e.actor->release();
    ball->release();
    ground->release();
    if(surface) surface->release();
    field->release();
    mat->release();
    scene->release();
    std::printf("Heightfield%s: %u points, %u patches, 143 spheres + 13 capsules + 7 boxes + 6 hulls: %s\n",average ? " + average" : "",points,patches,ok ? "PASS" : "FAIL");
    return ok;
}

// Keep the transforms and object addresses fixed while changing the surface
// under a sphere. A cached manifold cannot detect these edits from motion.
static bool testFieldUpdates(PxPhysics& physics,DeviceContext& context,FILE* trace)
{
    Dispatcher dispatcher;
    FieldLog log;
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
    PxHeightFieldSample samples[49]={};
    PxHeightFieldDesc grid;
    grid.nbRows=grid.nbColumns=7;
    grid.samples.data=samples;
    grid.samples.stride=sizeof(samples[0]);
    auto* field=PxCreateHeightField(grid,physics.getPhysicsInsertionCallback());
    if(!field) { scene->release(); return false; }
    auto* mat=physics.createMaterial(0.5f,0.5f,0);
    auto* ground=physics.createRigidStatic(PxTransform(PxIdentity));
    const PxHeightFieldGeometry geometry(field,PxMeshGeometryFlags(),1.f/64.f,1,1);
    auto* surface=physics.createShape(geometry,*mat,true);
    auto* ball=physics.createShape(PxSphereGeometry(0.375f),*mat);
    auto* actor=physics.createRigidDynamic(PxTransform(PxVec3(2.125f,0.375f,2.25f)));
    bool ok=surface && ground->attachShape(*surface) && scene->addActor(*ground) &&
            actor->attachShape(*ball) && scene->addActor(*actor);
    FieldLog::Entry entry={};
    entry.actor=actor;
    log.entries.push_back(entry);
    // A second field uses a different row stride. The retained BV32
    // surface between them must not be overwritten by either upload.
    auto* fixed=physics.createRigidStatic(PxTransform(PxVec3(16,-0.5f,0)));
    auto* triangle=triangleSurface(physics,*mat,1);
    auto* control=physics.createRigidDynamic(PxTransform(PxVec3(16,0.375f,0)));
    ok &= triangle && fixed->attachShape(*triangle) && scene->addActor(*fixed) &&
          control->attachShape(*ball) && scene->addActor(*control);
    entry.actor=control;
    log.entries.push_back(entry);
    grid.nbColumns=5;
    auto* second=PxCreateHeightField(grid,physics.getPhysicsInsertionCallback());
    const PxHeightFieldGeometry other(second,PxMeshGeometryFlags(),1.f/128.f,1,1);
    auto* otherSurface=second ? physics.createShape(other,*mat,true) : nullptr;
    auto* base=physics.createRigidStatic(PxTransform(PxVec3(32,0,0)));
    auto* probe=physics.createRigidDynamic(PxTransform(PxVec3(34.125f,0.375f,2.25f)));
    ok &= otherSurface && base->attachShape(*otherSurface) && scene->addActor(*base) &&
          probe->attachShape(*ball) && scene->addActor(*probe);
    entry.actor=probe;
    log.entries.push_back(entry);
    PxHeightFieldSample patch[4]={};
    grid.nbRows=grid.nbColumns=2;
    grid.samples.data=patch;
    for(unsigned frame=0;frame<10 && ok;frame++)
    {
        const bool hole=frame==4 || frame==5;
        const bool diagonal=frame>=2 && frame<8;
        if(frame && !(frame&1))
        {
            const unsigned previous=field->getTimestamp();
            for(auto& s:patch) s.height=frame==6 ? -1 : 0;
            patch[0].materialIndex1=PxU8(hole ? 127 : 0);
            if(diagonal) patch[0].setTessFlag();
            else patch[0].clearTessFlag();
            ok &= field->modifySamples(2,2,grid,true) && field->getTimestamp()!=previous;
            surface->setGeometry(geometry);
        }
        if(frame==2 || frame==7)
        {
            for(auto& s:patch) s.height=frame==2 ? -3 : 0;
            patch[0].materialIndex1=0;
            patch[0].clearTessFlag();
            ok &= second->modifySamples(2,2,grid,true);
            otherSurface->setGeometry(other);
        }
        for(auto& e:log.entries) e.count=e.patches=e.events=0;
        PxU32 error=0;
        ok &= scene->simulate(1.f/60.f) && scene->fetchResults(true,&error) && !error && log.valid;
        for(unsigned i=0;i<3;i++)
        {
            const auto& e=log.entries[i];
            const unsigned face=e.count ? PxMin(e.hits[0].internalFaceIndex0,e.hits[0].internalFaceIndex1) : PX_MAX_U32;
            const float separation=e.count ? e.hits[0].separation : 0.f;
            const float expected=i==2 && frame>=2 && frame<7 ? 3.f/128.f :
                                 i==0 && (frame==6 || frame==7) ? 1.f/64.f : 0.f;
            const unsigned expectedFace=i==0 ? 32+unsigned(diagonal) : i==1 ? 0 : 24;
            ok &= i==0 && hole ? !e.count : e.count==1 && face==expectedFace && PxAbs(separation-expected)<2e-6f;
            std::fprintf(trace,"e %u %u %u %u %u %u %.9g\n",frame,i,e.events,e.patches,e.count,face,separation);
            if(!ok) std::printf("Field edit %u actor %u: count %u face %u separation %.9g events %u error %u\n",
                                frame,i,e.count,face,separation,e.events,error);
        }
    }
    probe->release();
    base->release();
    if(otherSurface) otherSurface->release();
    if(second) second->release();
    control->release();
    fixed->release();
    if(triangle) triangle->release();
    actor->release();
    ball->release();
    ground->release();
    if(surface) surface->release();
    field->release();
    mat->release();
    scene->release();
    std::printf("Heightfield sample edits: %s\n",ok ? "PASS" : "FAIL");
    return ok;
}
