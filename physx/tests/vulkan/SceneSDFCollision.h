// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCook.h"

namespace scenesdf {
#ifndef TEST_CUDA
static bool splitCount(unsigned count)
{
    std::vector<PxContactPatch> patches(count);
    std::vector<PxExtendedContact> points(count);
    std::vector<PxFrictionPatch> friction(count);
    std::vector<float> impulses(count);
    for(unsigned i=0;i<count;i++)
    {
        patches[i].normal=PxVec3(0,1,0);
        patches[i].startContactIndex=PxU16(i);
        patches[i].nbContacts=1;
        patches[i].internalFlags=PxContactPatch::eCOMPRESSED_MODIFIED_CONTACT;
        points[i].contact=PxVec3(float(i),0,0);
        points[i].separation=-0.125f;
        impulses[i]=float(i+1);
        friction[i].anchorCount=1;
        friction[i].anchorPositions[0]=points[i].contact;
        friction[i].anchorImpulses[0]=PxVec3(0,0,impulses[i]);
    }
    PxContactPair pair={};
    pair.contactPatches=reinterpret_cast<const PxU8*>(patches.data());
    pair.contactPoints=reinterpret_cast<const PxU8*>(points.data());
    pair.frictionPatches=reinterpret_cast<const PxU8*>(friction.data());
    pair.contactImpulses=impulses.data();
    pair.contactCount=pair.patchCount=255;
    pair.flags=PxContactPairFlag::eINTERNAL_HAS_IMPULSES;
    if(count>255)
    {
        pair.flags|=PxContactPairFlag::eINTERNAL_EXTENDED_CONTACT_COUNT;
        pair.flags|=PxContactPairFlag::eINTERNAL_EXTENDED_PATCH_COUNT;
        patches[0].pad[0]=PxU16(count);
    }
    pair.contactStreamSize=PxU16(PxMin(65535u,96*count));
    pair.requiredBufferSize=100*count;
    std::vector<PxContactPairFrictionAnchor> anchors(count);
    if(pair.extractFrictionAnchors(anchors.data(),count)!=count || anchors.back().impulse.z!=float(count))
        return false;
    std::vector<PxU8> storage(pair.requiredBufferSize+16,0x5a);
    PxContactPair copy;
    pair.bufferContacts(&copy,storage.data());
    std::vector<PxContactPairPoint> out(count);
    if(copy.getContactStreamSize()!=96*count || copy.getPatchCount()!=count ||
       copy.getContactCount()!=count || copy.extractContacts(out.data(),count)!=count ||
       copy.contactPoints!=storage.data()+64*count ||
       (count>255 && copy.contactImpulses!=reinterpret_cast<float*>(storage.data()+96*count))) return false;
    for(unsigned i=0;i<count;i++)
        if(out[i].position.x!=float(i) || out[i].impulse.y!=float(i+1)) return false;
    for(unsigned i=0;i<16;i++) if(storage[pair.requiredBufferSize+i]!=0x5a) return false;
    return true;
}

static bool extendedCount()
{
    for(unsigned n:{255u,256u,682u,683u,896u}) if(!splitCount(n)) return false;
    // Exercise the public ABI at the largest unmodified SDF manifold.
    constexpr unsigned count=768,patches=128;
    std::vector<PxContactPatch> h(patches);
    std::vector<PxContact> points(count);
    std::vector<float> impulses(count);
    for(unsigned i=0;i<patches;++i)
    {
        h[i].normal=PxVec3(0,1,0);
        h[i].startContactIndex=PxU16(6*i);
        h[i].nbContacts=6;
        h[i].internalFlags=0;
    }
    for(unsigned i=0;i<count;++i)
    {
        points[i].contact=PxVec3(float(i),0,0);
        points[i].separation=-0.125f;
        impulses[i]=float(i+1);
    }
    PxContactPair pair={};
    pair.contactPatches=reinterpret_cast<const PxU8*>(h.data());
    pair.contactPoints=reinterpret_cast<const PxU8*>(points.data());
    pair.contactImpulses=impulses.data();
    pair.contactCount=255;
    pair.patchCount=patches;
    pair.flags=PxContactPairFlag::eINTERNAL_EXTENDED_CONTACT_COUNT|PxContactPairFlag::eINTERNAL_HAS_IMPULSES;
    pair.contactStreamSize=patches*64+count*16;
    pair.requiredBufferSize=pair.contactStreamSize+count*4;
    std::vector<PxU8> storage(pair.requiredBufferSize);
    PxContactPair copy;
    pair.bufferContacts(&copy,storage.data());
    std::fill(impulses.begin(),impulses.end(),0.f);
    std::vector<PxContactPairPoint> result(count);
    if(copy.getContactCount()!=count || copy.extractContacts(result.data(),count)!=count) return false;
    for(unsigned i=0;i<count;++i)
        if(result[i].position.x!=float(i) || result[i].impulse.y!=float(i+1)) return false;
    return true;
}
#endif
struct Collision : ContactLog, PxContactModifyCallback
{
    unsigned calls=0,edited=0,patches=0,zeroNormals=0;
    float deepest=0,maxError=0;
    struct Sample { PxVec3 point,normal; float separation; };
    bool capture=false;
    std::vector<Sample> samples;
    void onContactModify(PxContactModifyPair* pairs,PxU32 n) override
    {
        ++calls;
        for(unsigned i=0;i<n;i++)
        {
            auto& set=pairs[i].contacts;
            edited+=set.size();
            for(unsigned k=0;k<set.size();k++)
            {
                valid &= set.getPoint(k).isFinite() && set.getNormal(k).isNormalized();
                if(capture) samples.push_back({set.getPoint(k),set.getNormal(k),set.getSeparation(k)});
                set.setMaxImpulse(k,0.125f);
            }
        }
    }
    void onContact(const PxContactPairHeader&,const PxContactPair* pairs,PxU32 n) override
    {
        for(unsigned i=0;i<n;i++)
        {
            const auto& pair=pairs[i];
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_PERSISTS) ++persist;
            if(pair.events&PxPairFlag::eNOTIFY_TOUCH_LOST) { ++lost; continue; }
            PxContactPairPoint data[896];
            const auto size=pair.extractContacts(data,896);
#ifdef TEST_CUDA
            valid &= size>0 && size==pair.contactCount && pair.patchCount>0;
#else
            // The ordinary sphere-mesh stream reserves one unused average
            // slot per patch. SDF pairs have no face-index padding.
            const bool faces=pair.patchCount && (reinterpret_cast<const PxContactPatch*>(
                pair.contactPatches)->internalFlags&PxContactPatch::eHAS_FACE_INDICES);
            valid &= size>0 && size+(padded && faces ? pair.patchCount : 0)==pair.getContactCount() && pair.patchCount>0;
#endif
#ifdef TEST_CUDA
            patches+=pair.patchCount;
#else
            patches+=pair.getPatchCount();
#endif
            points+=size;
            for(unsigned j=0;j<size;++j)
            {
                const auto& pt=data[j];
                maxError=PxMax(maxError,PxAbs(pt.normal.magnitude()-1));
                if(pt.normal.isZero()) ++zeroNormals;
#ifdef TEST_CUDA
                // Keep the SDK's exact zero-isosurface degeneracy visible in the trace.
                valid &= pt.normal.isNormalized() || (pt.normal.isZero() && pt.separation==0);
#else
                valid &= pt.normal.isNormalized();
#endif
                valid &= pt.position.isFinite() && pt.impulse.isFinite() &&
                         PxIsFinite(pt.separation);
                impulse+=pt.impulse.magnitude();
                deepest=PxMin(deepest,pt.separation);
            }
        }
    }
};

static PxFilterFlags editSdf(PxFilterObjectAttributes a,PxFilterData x,PxFilterObjectAttributes b,
                             PxFilterData y,PxPairFlags& flags,const void* block,PxU32 bytes)
{
    auto result=notifyContacts(a,x,b,y,flags,block,bytes);
    flags|=PxPairFlag::eMODIFY_CONTACTS;
    return result;
}

static bool collide(PxPhysics& physics,DeviceContext& ctx,PxSolverType::Enum solver,bool modify,FILE* trace,
                    unsigned mode=0)
{
    Dispatcher dispatcher;
    Collision log;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=modify ? editSdf : notifyContacts;
    d.simulationEventCallback=&log;
    if(modify) d.contactModifyCallback=&log;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.solverType=solver;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    auto* scene=physics.createScene(d);
#else
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    sceneread::Allocation host;
    constexpr unsigned bytes=128*1024;
    if(!extendedCount() || !host.init(PxGetVulkanDevice(ctx),bytes,true)) return false;
#endif
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.25f,0.25f,0);
    auto* base=cook(0,false,physics.getPhysicsInsertionCallback(),mode!=1);
    auto* top=cook(2,mode==2,physics.getPhysicsInsertionCallback());
    const float height=mode==2 ? 1.613f : 1.49f;
    if(!base || !top || !mat) return false;
    auto* floor=physics.createRigidStatic(PxTransform(PxIdentity));
    auto* body=physics.createRigidDynamic(PxTransform(0,height,0));
    auto* a=physics.createShape(PxTriangleMeshGeometry(base),*mat,true);
    auto* b=physics.createShape(PxTriangleMeshGeometry(top),*mat,true);
    if(!a || !b || !floor->attachShape(*a) || !body->attachShape(*b)) return false;
    a->release(); b->release(); base->release(); top->release();
    scene->addActor(*floor);
    scene->addActor(*body);
    bool ok=true;
    for(unsigned i=0;i<6;++i)
    {
        log=Collision();
        log.capture=modify;
        if(i==3) body->setGlobalPose(PxTransform(0,4,0));
        if(i==0 || i==4)
        {
            body->setGlobalPose(PxTransform(0,height,0));
            body->setLinearVelocity(PxVec3(0,-1,0));
            body->setAngularVelocity(PxVec3(0));
        }
        scene->simulate(1.f/128);
        if(!scene->fetchResults(true)) { ok=false; break; }
        const auto pose=body->getGlobalPose();
        const auto v=body->getLinearVelocity();
#ifndef TEST_CUDA
        PxVulkanContactRead read;
        read.data=host.buffer;
        read.dataBytes=bytes;
        if(!PxCopyVulkanContactData(*scene,ctx,read)) return false;
        const auto* data=static_cast<const PxU8*>(host.mapped);
        const auto& header=*reinterpret_cast<const PxVulkanContactHeader*>(data);
        if(header.status || header.requiredBytes>bytes || header.pairCount!=unsigned(i!=3)) return false;
        if(header.pairCount)
        {
            const auto& pair=*reinterpret_cast<const PxVulkanContactPair*>(data+16);
            if(pair.nbContacts!=log.points || pair.nbPatches!=log.patches || pair.pointStride!=(modify ? 32u : 16u) ||
               pair.contactPatches!=80 || pair.contactPoints!=80+64*log.patches ||
               pair.contactForces!=pair.contactPoints+pair.pointStride*log.points ||
               pair.frictionPatches!=pair.contactForces+4*log.points ||
               pair.frictionPatches+52*log.patches>header.requiredBytes) return false;
            const auto* impulse=reinterpret_cast<const float*>(data+pair.contactForces);
            float sum=0;
            for(unsigned j=0;j<log.points;++j)
            {
                if(!PxIsFinite(impulse[j]) || impulse[j]<0 || (modify && impulse[j]>0.125001f)) return false;
                sum+=impulse[j];
            }
            if(PxAbs(sum-log.impulse)>2.e-6f) return false;
        }
#endif
        const auto w=body->getAngularVelocity();
        std::fprintf(trace,"SDF_COLLIDE %u %u %u %u %u %u %u %u %u %u %u %.9g %.9g %.9g %.9g"
                     " %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g",
                     unsigned(solver),unsigned(modify),mode,i,log.found,log.persist,log.lost,log.patches,
                     log.points,log.edited,log.zeroNormals,log.deepest,log.impulse,pose.p.y,v.y,pose.p.x,pose.p.z,
                     pose.q.x,pose.q.y,pose.q.z,pose.q.w,v.x,v.z,w.x,w.y,w.z);
        for(const auto& s:log.samples)
            std::fprintf(trace," %.9g %.9g %.9g %.9g %.9g %.9g %.9g",s.point.x,s.point.y,s.point.z,
                         s.normal.x,s.normal.y,s.normal.z,s.separation);
        std::fputc('\n',trace);
        ok &= log.valid && pose.isValid() && v.isFinite();
        if(!log.valid || !pose.isValid() || !v.isFinite())
            std::fprintf(stderr,"SDF invalid at %u valid %d normal deviation %.9g pose %d v %d\n",
                         i,log.valid,log.maxError,pose.isValid(),v.isFinite());
        if(i==3) ok &= log.lost==1 && !log.points && !log.edited;
        else
        {
            ok &= log.found==unsigned(i==0 || i==4) && log.persist==unsigned(i!=0 && i!=4) &&
                  !log.lost && log.points && log.edited==(modify ? log.points : 0u);
            if(i==0 || i==4) ok &= log.impulse>0 && v.y>-1;
        }
    }
    body->release(); floor->release(); mat->release(); scene->release();
    return ok;
}
// Keep all copies at the origin, separated by filter data, to avoid
// translating the reflected points through unequal floating-point offsets.
static PxFilterFlags isolate(PxFilterObjectAttributes a,PxFilterData x,PxFilterObjectAttributes b,
                             PxFilterData y,PxPairFlags& flags,const void* block,PxU32 bytes)
{
    if(x.word0!=y.word0) return PxFilterFlag::eKILL;
    return notifyContacts(a,x,b,y,flags,block,bytes);
}

struct MirroredCollision : Collision
{
    std::vector<PxContactPairPoint> results[8];
    unsigned patchesPerPair[8]={};
    void onContact(const PxContactPairHeader& header,const PxContactPair* pairs,PxU32 n) override
    {
        Collision::onContact(header,pairs,n);
        for(unsigned i=0;i<n;i++)
        {
            const auto& pair=pairs[i];
            const auto k=size_t(pair.shapes[0]->userData);
            if(k>=8 || pair.shapes[0]->userData!=pair.shapes[1]->userData || patchesPerPair[k])
            { valid=false; return; }
            patchesPerPair[k]=pair.patchCount;
            results[k].resize(pair.contactCount);
            valid &= pair.extractContacts(results[k].data(),pair.contactCount)==results[k].size();
        }
    }
};

static bool mirrored(PxPhysics& physics,DeviceContext& ctx,bool dual,PxSolverType::Enum solver,FILE* trace)
{
    Dispatcher dispatcher;
    MirroredCollision log;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=isolate;
    d.simulationEventCallback=&log;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.solverType=solver;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    auto* scene=physics.createScene(d);
#else
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
#endif
    auto* mat=physics.createMaterial(0.f,0.f,0);
    auto* base=cook(0,false,physics.getPhysicsInsertionCallback(),dual);
    auto* top=cook(2,true,physics.getPhysicsInsertionCallback());
    if(!scene || !base || !top || !mat) return false;
    auto signs=[](unsigned i) { return PxVec3(i&1 ? -1.f : 1.f,i&2 ? -1.f : 1.f,i&4 ? -1.f : 1.f); };
    PxRigidStatic* floor[8];
    PxRigidDynamic* body[8];
    for(unsigned i=0;i<8;i++)
    {
        const PxVec3 s=signs(i);
        PxMeshScale scale(s.multiply(PxVec3(1.25f,0.875f,1.125f)));
        floor[i]=physics.createRigidStatic(PxTransform(PxIdentity));
        body[i]=physics.createRigidDynamic(PxTransform(0,s.y*1.613f*0.875f,0));
        auto* a=physics.createShape(PxTriangleMeshGeometry(base,scale),*mat,true);
        auto* b=physics.createShape(PxTriangleMeshGeometry(top,scale),*mat,true);
        if(!a || !b) return false;
        for(auto* shape:{a,b})
        {
            shape->setSimulationFilterData(PxFilterData(i,0,0,0));
            shape->userData=reinterpret_cast<void*>(size_t(i));
        }
        if(!floor[i]->attachShape(*a) || !body[i]->attachShape(*b)) return false;
        body[i]->setLinearVelocity(PxVec3(0,-s.y,0));
        a->release(); b->release();
        scene->addActor(*floor[i]);
        scene->addActor(*body[i]);
    }
    base->release(); top->release(); mat->release();
    PxU32 errors=0;
    bool ok=scene->simulate(1.f/128) && scene->fetchResults(true,&errors) && !errors &&
            log.valid && !log.results[0].empty() && body[0]->getLinearVelocity().y>-1;
    for(unsigned i=0;i<8;i++)
    {
        // Write state in the positive-scale frame. Angular velocity and
        // quaternion vector parts transform as axial vectors.
        const auto s=signs(i),axial=s*(s.x*s.y*s.z);
        const auto v=body[i]->getLinearVelocity().multiply(s),w=body[i]->getAngularVelocity().multiply(axial);
        const auto pose=body[i]->getGlobalPose();
        const auto pos=pose.p.multiply(s),q=pose.q.getImaginaryPart().multiply(axial);
        float impulse=0;
        for(const auto& point:log.results[i]) impulse+=point.impulse.magnitude();
        std::fprintf(trace,"SDF_MIRROR %u %u %u %u %zu %.9g %.9g %.9g %.9g %.9g %.9g %.9g"
                           " %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                     unsigned(solver),unsigned(dual),i,log.patchesPerPair[i],log.results[i].size(),impulse,
                     v.x,v.y,v.z,w.x,w.y,w.z,pos.x,pos.y,pos.z,q.x,q.y,q.z,pose.q.w);
        ok &= pose.isValid() && v.isFinite() && w.isFinite();
    }
    float worst=0;
#ifndef TEST_CUDA
    ok &= log.found==8;
    auto check=[&](PxVec3 v) {
        ok &= v.isFinite();
        worst=PxMax(worst,v.abs().maxElement());
    };
    for(unsigned i=1;i<8 && ok;i++)
    {
        const PxVec3 s=signs(i),axial=s*(s.x*s.y*s.z);
        if(log.patchesPerPair[i]!=log.patchesPerPair[0] || log.results[i].size()!=log.results[0].size())
        { ok=false; break; }
        for(size_t j=0;j<log.results[0].size();j++)
        {
            const auto& x=log.results[0][j];
            const auto& y=log.results[i][j];
            ok &= x.position.multiply(s)==y.position && x.normal.multiply(s)==y.normal && x.separation==y.separation;
            check(x.impulse.multiply(s)-y.impulse);
        }
        check(body[0]->getLinearVelocity().multiply(s)-body[i]->getLinearVelocity());
        check(body[0]->getAngularVelocity().multiply(axial)-body[i]->getAngularVelocity());
        check(body[0]->getGlobalPose().p.multiply(s)-body[i]->getGlobalPose().p);
        const auto a=body[0]->getGlobalPose().q,b=body[i]->getGlobalPose().q;
        check(a.getImaginaryPart().multiply(axial)-b.getImaginaryPart());
        ok &= PxAbs(a.w-b.w)<2.e-6f;
    }
#endif
    std::printf("SDF mirror %u dual %d: %u pairs, %u patches, %u points, valid %d\n",
                unsigned(solver),dual,log.found,log.patches,log.points,ok);
    for(auto* actor:body) actor->release();
    for(auto* actor:floor) actor->release();
    scene->release();
    return ok && worst<2.e-6f;
}

#ifndef TEST_CUDA
static PxFilterFlags editMarked(PxFilterObjectAttributes a,PxFilterData x,PxFilterObjectAttributes b,
                                PxFilterData y,PxPairFlags& flags,const void* block,PxU32 bytes)
{
    const auto result=notifyContacts(a,x,b,y,flags,block,bytes);
    if(x.word1 || y.word1) flags|=PxPairFlag::eMODIFY_CONTACTS;
    return result;
}

// Cross a scan workgroup boundary with SDF managers, share one mesh with
// ordinary narrow phase, then remove and reinsert actors between queries.
static bool mixed(PxPhysics& physics,DeviceContext& ctx,bool edited)
{
    enum : unsigned { count=131,total=count+2,bytes=1024*1024 };
    Dispatcher dispatcher;
    Collision log;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=editMarked;
    if(edited)
    {
        d.contactModifyCallback=&log;
        d.flags|=PxSceneFlag::eENABLE_AVERAGE_POINT;
    }
    d.simulationEventCallback=&log;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.solverType=PxSolverType::eTGS;
    sceneread::Allocation host,input;
    if(!host.init(PxGetVulkanDevice(ctx),bytes,true) ||
       !input.init(PxGetVulkanDevice(ctx),32,true)) return false;
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    auto* mat=physics.createMaterial(0.25f,0.25f,0);
    auto* base=cook(0,false,physics.getPhysicsInsertionCallback());
    auto* top=cook(2,false,physics.getPhysicsInsertionCallback());
    if(!scene || !base || !top || !mat) return false;
    auto* slab=physics.createShape(PxTriangleMeshGeometry(base),*mat);
    auto* lid=physics.createShape(PxTriangleMeshGeometry(top),*mat);
    auto* marked=physics.createShape(PxTriangleMeshGeometry(top),*mat);
    if(!marked) return false;
    marked->setSimulationFilterData(PxFilterData(0,1,0,0));
    auto changed=[&](unsigned i) { return edited && i<count && i%3==1; };
    auto* field=physics.createShape(PxTriangleMeshGeometry(base),*mat,true);
    auto* sphere=physics.createShape(PxSphereGeometry(0.5f),*mat);
    auto* box=physics.createShape(PxBoxGeometry(1.f,0.75f,0.5f),*mat);
    if(!slab || !lid || !field || !sphere || !box) return false;
    PxRigidActor* floor[total];
    PxRigidDynamic* body[total];
    for(unsigned i=0;i<total;i++)
    {
        const PxTransform pose(4.f*i,0,0);
        if(i==1) floor[i]=physics.createRigidDynamic(pose);
        else floor[i]=physics.createRigidStatic(pose);
        body[i]=physics.createRigidDynamic(PxTransform(4.f*i,4,0));
        if(!floor[i]->attachShape(i==0 ? *field : i==count+1 ? *box : *slab) ||
           !body[i]->attachShape(changed(i) ? *marked : i<count ? *lid : *sphere)) return false;
        scene->addActor(*floor[i]);
        scene->addActor(*body[i]);
    }
    for(auto* s:{slab,lid,sphere,field,box,marked}) s->release();
    mat->release(); base->release(); top->release();

    auto step=[&](unsigned frame) {
        log=Collision();
        log.padded=edited;
        unsigned active=0,found=0,lost=0;
        if(frame==1) field->setSimulationFilterData(PxFilterData(1,0,0,0));
        auto touches=[](unsigned f,unsigned i) {
            return f<5 && (i>=count || (f!=3 && (f!=1 || !(i&1))));
        };
        for(unsigned i=0;i<total;i++)
        {
            const bool on=touches(frame,i),before=touches(frame-1,i);
            active+=on; found+=on && !before; lost+=before && !on;
            if(frame==2 && !before)
            {
                scene->removeActor(*body[i]);
                scene->addActor(*body[i]);
            }
            if(frame==4 && !i)
            {
                scene->removeActor(*floor[i]);
                scene->addActor(*floor[i]);
            }
            if(i==1)
            {
                auto* dyn=floor[i]->is<PxRigidDynamic>();
                dyn->setGlobalPose(PxTransform(4.f*i,0,0));
                dyn->setLinearVelocity(PxVec3(0));
                dyn->setAngularVelocity(PxVec3(0));
            }
            body[i]->setGlobalPose(PxTransform(4.f*i,on ? (i<count ? 1.49f : 1.24f) : 4.f,0));
            body[i]->setLinearVelocity(PxVec3(0,-1,0));
            body[i]->setAngularVelocity(PxVec3(0));
        }
        PxU32 errors=0;
        if(!scene->simulate(1.f/128) || !scene->fetchResults(true,&errors) || errors) return false;
        std::printf("Mixed SDF %u: %u found, %u persist, %u lost, %u patches, %u points\n",
                    frame,log.found,log.persist,log.lost,log.patches,log.points);
        if(!log.valid || log.found!=found || log.persist!=active-found || log.lost!=lost)
        {
            std::fprintf(stderr,"FAIL expected %u/%u/%u valid %u normal error %.9g edits %u\n",
                         found,active-found,lost,unsigned(log.valid),log.maxError,log.edited);
            return false;
        }
        PxVulkanContactRead read;
        read.data=host.buffer;
        read.dataBytes=bytes;
        if(!PxCopyVulkanContactData(*scene,ctx,read)) return false;
        const auto* h=static_cast<const PxVulkanContactHeader*>(host.mapped);
        if(h->status || h->requiredBytes>bytes || h->pairCount!=active) return false;
        const auto* pairs=reinterpret_cast<const PxVulkanContactPair*>(h+1);
        const auto* data=static_cast<const PxU8*>(host.mapped);
        bool seen[total]={};
        unsigned cursor=16+64*active,points=0,patches=0,modified=0;
        for(unsigned j=0;j<active;j++)
        {
            const auto& p=pairs[j];
            unsigned i=0;
            while(i<total && p.actor0!=PxU64(size_t(body[i])) && p.actor1!=PxU64(size_t(body[i]))) ++i;
            if(i==total || seen[i] || !touches(frame,i) ||
               (p.actor0!=PxU64(size_t(floor[i])) && p.actor1!=PxU64(size_t(floor[i]))) ||
               !p.nbContacts || !p.nbPatches || p.pointStride!=(changed(i) ? 32u : 16u) || p.contactPatches!=cursor ||
               p.contactPoints!=cursor+64*p.nbPatches || p.contactForces!=p.contactPoints+p.pointStride*p.nbContacts ||
               p.frictionPatches!=p.contactForces+(i==count ? 8 : 4)*p.nbContacts) return false;
            seen[i]=true;
            const unsigned padding=edited && i==count ? p.nbPatches : 0u;
            if(p.nbContacts<=padding) return false;
            points+=p.nbContacts-padding;
            if(changed(i)) modified+=p.nbContacts;
            patches+=p.nbPatches;
            cursor=(p.frictionPatches+52*p.nbPatches+15)&~15u;
            if(cursor>h->requiredBytes) return false;
            const auto* impulses=reinterpret_cast<const float*>(data+p.contactForces);
            float sum=0;
            for(unsigned k=0;k<p.nbContacts;k++)
            {
                if(!PxIsFinite(impulses[k]) || impulses[k]<0 || (changed(i) && impulses[k]>0.125001f)) return false;
                if(k>=p.nbContacts-padding && impulses[k]!=0) return false;
                sum+=impulses[k];
            }
            if(sum<=0 || !(body[i]->getLinearVelocity().y>-1)) return false;
        }
        if(log.edited!=modified || points!=log.points || patches!=log.patches || cursor!=h->requiredBytes) return false;
        PxVulkanSDFQuery q;
        q.input=input.buffer; q.inputBytes=32; q.counts=4; q.points=16;
        q.output=host.buffer; q.outputBytes=16; q.count=q.maxPointCount=1;
        auto* ids=static_cast<PxU32*>(input.mapped);
        ids[0]=field->getGPUIndex(); ids[1]=1;
        // Away from the medial axis, the trilinear interpolant is planar.
        reinterpret_cast<PxVec4*>(input.mapped)[1]=PxVec4(0,0,0.25f,0);
        if(!PxEvaluateVulkanSDFDistances(*scene,ctx,q)) return false;
        const float distance=static_cast<const PxVec4*>(host.mapped)->w;
        return PxAbs(distance+0.25f)<1.e-5f;
    };
    bool ok=true;
    for(unsigned f=0;f<5 && ok;f++) ok=step(f);
    for(auto* a:body) a->release();
    for(auto* a:floor) a->release();
    scene->release();
    return ok;
}

// An open ring of densely tessellated pads touching a closed SDF cylinder.
// A single real shape pair needs more than eight bits of contact count.
static PxTriangleMesh* ring(PxPhysics& physics,bool field)
{
    std::vector<PxVec3> v;
    std::vector<PxU32> faces;
    if(field)
    {
        constexpr unsigned sides=128;
        for(unsigned i=0;i<sides;i++)
        {
            const float angle=PxTwoPi*i/sides;
            for(float z:{-0.5f,0.5f}) v.emplace_back(PxCos(angle),PxSin(angle),z);
            const unsigned a=2*i,b=2*((i+1)%sides);
            faces.insert(faces.end(),{a,b,b+1,a,b+1,a+1,2*sides,b,a,2*sides+1,a+1,b+1});
        }
        v.emplace_back(0.f,0.f,-0.5f);
        v.emplace_back(0.f,0.f,0.5f);
    }
    else
    {
        constexpr unsigned pads=64,n=24;
        for(unsigned i=0;i<pads;i++)
        {
            const float angle=PxTwoPi*i/pads;
            const PxVec3 normal(PxCos(angle),PxSin(angle),0),tangent(-normal.y,normal.x,0);
            for(unsigned y=0;y<=n;y++) for(unsigned x=0;x<=n;x++)
            {
                const unsigned a=unsigned(v.size()),b=a+n+1;
                v.push_back(normal*0.99f+tangent*(0.024f*(float(x)/n-0.5f))+PxVec3(0,0,0.04f*(float(y)/n-0.5f)));
                if(x<n && y<n) faces.insert(faces.end(),{a,b,b+1,a,b+1,a+1});
            }
        }
    }
    PxTriangleMeshDesc desc;
    desc.points.count=unsigned(v.size());
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=v.data();
    desc.triangles.count=unsigned(faces.size()/3);
    desc.triangles.stride=3*sizeof(unsigned);
    desc.triangles.data=faces.data();
    PxSDFDesc sdf;
    sdf.spacing=1.f/32;
    desc.sdfDesc=field ? &sdf : nullptr;
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    return PxCreateTriangleMesh(params,desc,physics.getPhysicsInsertionCallback());
}

struct LargeCollision : Collision
{
    unsigned threshold=0;
    bool split=false,mergeOne=false;
    std::vector<PxU8> storage;
    PxContactPair saved={};
    void onContactModify(PxContactModifyPair* pairs,PxU32 n) override
    {
        Collision::onContactModify(pairs,n);
        if(!split) return;
        for(unsigned i=0;i<n;i++)
        {
            auto& set=pairs[i].contacts;
            for(unsigned j=0;j<set.size();j++)
            {
                const auto axis=set.getNormal(j);
                const PxVec3 radial=PxVec3(axis.x,axis.y,0).getNormalized();
                const float sign=((j&1)!=0) != (mergeOne && j!=0) ? 0.25f : -0.25f;
                set.setNormal(j,mergeOne && j==1 ? set.getNormal(0) :
                              (radial+PxVec3(0,0,sign)).getNormalized());
            }
        }
    }
    void onContact(const PxContactPairHeader& header,const PxContactPair* pairs,PxU32 n) override
    {
        Collision::onContact(header,pairs,n);
        if(n!=1 || !storage.empty()) { valid=false; return; }
        const auto& pair=*pairs;
        threshold=PxU32(pair.events)&thresholds::mask;
        if(pair.contactCount!=255 || !(pair.flags&PxContactPairFlag::eINTERNAL_EXTENDED_CONTACT_COUNT) ||
           !pair.contactImpulses || pair.getContactStreamSize()!=64*patches+(edited ? 32 : 16)*points ||
           pair.patchCount!=PxMin(patches,255u) || (split && patches+unsigned(mergeOne)!=points) ||
           bool(pair.flags&PxContactPairFlag::eINTERNAL_EXTENDED_PATCH_COUNT)!=split ||
           pair.requiredBufferSize!=pair.getContactStreamSize()+4*points) { valid=false; return; }
        storage.resize(pair.requiredBufferSize+16,0x5a);
        pair.bufferContacts(&saved,storage.data());
        valid &= saved.contactPatches==storage.data() && saved.contactPoints==storage.data()+64*patches &&
                 saved.contactImpulses==reinterpret_cast<float*>(storage.data()+pair.getContactStreamSize());
    }

    bool verify(const void* snapshot,PxU32 bytes) const
    {
        const auto& h=*static_cast<const PxVulkanContactHeader*>(snapshot);
        if(!valid || storage.empty() || h.status || h.pairCount!=1 || h.requiredBytes>bytes ||
           saved.getContactCount()!=points || saved.getPatchCount()!=patches) return false;
        const auto* data=static_cast<const PxU8*>(snapshot);
        const auto& p=*reinterpret_cast<const PxVulkanContactPair*>(data+16);
        if(p.nbContacts!=points || p.nbPatches!=patches || p.pointStride!=(edited ? 32u : 16u) ||
           p.contactPatches!=80 || p.contactPoints!=80+64*patches ||
           p.contactForces!=80u+saved.getContactStreamSize() || p.frictionPatches!=80+saved.requiredBufferSize ||
           p.frictionPatches+52*patches>h.requiredBytes ||
           std::memcmp(storage.data(),data+80,saved.requiredBufferSize)) return false;
        for(unsigned i=0;i<16;i++) if(storage[saved.requiredBufferSize+i]!=0x5a) return false;
        std::vector<PxContactPairPoint> copy(points);
        if(saved.extractContacts(copy.data(),points)!=points) return false;
        float total=0;
        for(unsigned i=0;i<points;i++)
        {
            const auto& point=copy[i];
            const float f=saved.contactImpulses[i];
            if(!point.position.isFinite() || !point.normal.isNormalized() || !PxIsFinite(f) || f<0 ||
               (edited && f>0.125001f) || point.impulse!=point.normal*f) return false;
            total+=point.impulse.magnitude();
        }
        return total==impulse;
    }
};

static PxFilterFlags thresholdEdit(PxFilterObjectAttributes a,PxFilterData x,PxFilterObjectAttributes b,
                                   PxFilterData y,PxPairFlags& flags,const void* block,PxU32 bytes)
{
    const auto result=thresholds::report(a,x,b,y,flags,block,bytes);
    flags|=PxPairFlag::eMODIFY_CONTACTS;
    return result;
}

static bool largeRun(PxPhysics& physics,DeviceContext& ctx,bool edit,PxSolverType::Enum solver,bool split)
{
    Dispatcher dispatcher;
    LargeCollision log;
    sceneread::Allocation host;
    constexpr unsigned bytes=128*1024;
    if(!host.init(PxGetVulkanDevice(ctx),bytes,true)) return false;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=edit ? thresholdEdit : thresholds::report;
    if(edit) d.contactModifyCallback=&log;
    d.simulationEventCallback=&log;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.solverType=solver;
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
    auto* mat=physics.createMaterial(0.25f,0.25f,0);
    auto* base=ring(physics,false);
    auto* top=ring(physics,true);
    if(!scene || !mat || !base || !top) return false;
    auto* floor=physics.createRigidStatic(PxTransform(PxIdentity));
    auto* body=physics.createRigidDynamic(PxTransform(PxIdentity));
    auto* a=physics.createShape(PxTriangleMeshGeometry(base),*mat,true);
    auto* b=physics.createShape(PxTriangleMeshGeometry(top),*mat,true);
    if(!a || !b || !floor->attachShape(*a) || !body->attachShape(*b)) return false;
    a->release(); b->release(); base->release(); top->release(); mat->release();
    scene->addActor(*floor);
    scene->addActor(*body);
    PxVulkanContactRead read;
    read.data=host.buffer;
    read.dataBytes=bytes;
    constexpr float dt=1.f/128;
    constexpr unsigned expected[]={0,thresholds::found,thresholds::persist,thresholds::lost,0};
    float previous=0;
    bool ok=true;
    for(unsigned step=0;step<(split ? 5u : 4u) && ok;step++)
    {
        // A threshold based on the full preceding manifold distinguishes
        // summing a single patch from summing the whole shape pair.
        log=LargeCollision();
        log.split=split && step!=3;
        // Both counts exceed the 8-bit event field. The partition and
        // friction history nevertheless have to shrink by exactly one.
        log.mergeOne=split && step==2;
        const float limit=step==0 || step>=3 ? 1.e7f : 0.75f*previous/dt;
        body->setContactReportThreshold(limit);
        body->setGlobalPose(PxTransform(PxIdentity));
        body->setLinearVelocity(PxVec3(0));
        body->setAngularVelocity(PxVec3(0));
        PxU32 errors=0;
        ok=scene->simulate(dt) && scene->fetchResults(true,&errors) && !errors;
        std::printf("Large SDF %u edit %d step %u: %u patches, %u points, %u edits, %.7g impulse, threshold %x\n",
                    unsigned(solver),edit,step,log.patches,log.points,log.edited,log.impulse,log.threshold);
        ok &= log.found==unsigned(!step) && log.persist==unsigned(step!=0) && !log.lost &&
              log.points>255 && log.valid && log.edited==(edit ? log.points : 0u) && log.impulse>0 &&
              log.threshold==expected[step] && (log.impulse>limit*dt)==(step==1 || step==2) &&
              body->getGlobalPose().isValid() && body->getLinearVelocity().isFinite();
        previous=log.impulse;
        ok=ok && PxCopyVulkanContactData(*scene,ctx,read) && log.verify(host.mapped,bytes);
    }
    body->release(); floor->release(); scene->release();
    // No address in the SDK-owned contact stream can be used at this point.
    return ok && log.verify(host.mapped,bytes);
}

static bool largePair(PxPhysics& physics,DeviceContext& ctx,bool edit,PxSolverType::Enum solver)
{
    return largeRun(physics,ctx,edit,solver,false) && (!edit || largeRun(physics,ctx,true,solver,true));
}
#endif
}
