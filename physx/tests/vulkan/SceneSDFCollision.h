// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCook.h"

namespace scenesdf {
#ifndef TEST_CUDA
static bool extendedCount()
{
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
            valid &= size>0 && size==pair.getContactCount() && pair.patchCount>0;
#endif
            patches+=pair.patchCount;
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
                     " %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n",
                     unsigned(solver),unsigned(modify),mode,i,log.found,log.persist,log.lost,log.patches,
                     log.points,log.edited,log.zeroNormals,log.deepest,log.impulse,pose.p.y,v.y,pose.p.x,pose.p.z,
                     pose.q.x,pose.q.y,pose.q.z,pose.q.w,v.x,v.z,w.x,w.y,w.z);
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
}
