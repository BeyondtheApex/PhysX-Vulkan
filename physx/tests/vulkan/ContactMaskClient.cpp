// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#endif

namespace {
struct World
{
    PxScene* scene=nullptr;
    PxRigidDynamic* moving=nullptr;
    PxRigidStatic* fixed=nullptr;
    PxMaterial* material=nullptr;
    ~World() { PX_RELEASE(moving); PX_RELEASE(fixed); PX_RELEASE(material); PX_RELEASE(scene); }
};

PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    // Keep overlap and manager count constant. A sweep-only pair must
    // not inherit a discrete report when it takes over the same slot.
    flags=(a.word0|b.word0)?PxPairFlag::eDETECT_CCD_CONTACT:PxPairFlag::eDETECT_DISCRETE_CONTACT;
    return PxFilterFlag::eDEFAULT;
}

struct Reader
{
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    Context* context=nullptr;
    PxGpuContactPair* pair=nullptr;
    PxU32* count=nullptr;
    ~Reader()
    {
        if(pair) C::freeDeviceBuffer(*context,pair);
        if(count) C::freeDeviceBuffer(*context,count);
    }
    bool init(Context& gpu)
    {
        context=&gpu;
        pair=C::allocDeviceBuffer<PxGpuContactPair>(gpu,1);
        count=C::allocDeviceBuffer<PxU32>(gpu,1);
        return pair && count;
    }
    bool read(PxScene& scene,Context& gpu,PxVec4& result)
    {
        // With no GPU pairs CUDA can leave the destination count alone.
        PxU32 n=0;
        C::copyHToD(gpu,count,&n,1);
        if(!scene.getDirectGPUAPI().copyContactData(pair,count,1)) return false;
        C::copyDToH(gpu,&n,count,1);
        if(!n) return true;
        PxGpuContactPair p;
        C::copyDToH(gpu,&p,pair,1);
        if(n!=1 || p.nbContacts!=1 || p.nbPatches!=1 || !p.contactPoints) return false;
        PxContact point;
        C::copyDToH(gpu,&point,reinterpret_cast<PxContact*>(p.contactPoints),1);
        result=PxVec4(float(n),float(p.nbContacts),float(p.nbPatches),point.contact.x);
        return true;
    }
#else
    RegressionAllocation buffer;
    static constexpr PxU32 bytes=512;
    bool init(Context& gpu) { return buffer.init(PxGetVulkanDevice(gpu),bytes,true); }
    bool read(PxScene& scene,Context& gpu,PxVec4& result)
    {
        PxVulkanContactRead r;
        r.data=buffer.buffer;
        r.dataBytes=bytes;
        r.maxPairs=1;
        if(!PxCopyVulkanContactData(scene,gpu,r)) return false;
        const auto* h=static_cast<const PxVulkanContactHeader*>(buffer.mapped);
        if(h->status || h->requiredBytes>bytes) return false;
        if(!h->pairCount) return true;
        const auto* p=reinterpret_cast<const PxVulkanContactPair*>(h+1);
        if(h->pairCount!=1 || p->nbContacts!=1 || p->nbPatches!=1 ||
           p->pointStride!=sizeof(PxContact) || p->contactPoints>bytes-sizeof(PxContact)) return false;
        PxContact point;
        std::memcpy(&point,static_cast<const PxU8*>(buffer.mapped)+p->contactPoints,sizeof(point));
        result=PxVec4(float(h->pairCount),float(p->nbContacts),float(p->nbPatches),point.contact.x);
        return true;
    }
#endif
};

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.cpuDispatcher=&cpu;
    d.filterShader=filter;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    d.gravity=PxVec3(0);
    d.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    d.cudaContextManager=&gpu;
    d.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,gpu);
#endif
    auto* a=w.moving=sdk.createRigidDynamic(PxTransform(PxIdentity));
    auto* b=w.fixed=sdk.createRigidStatic(PxTransform(.25f,0,0));
    auto* mat=w.material=sdk.createMaterial(0,0,0);
    const PxSphereGeometry sphere(.125f);
    if(!w.scene || !a || !b || !mat || !PxRigidActorExt::createExclusiveShape(*b,sphere,*mat)) return false;
    auto* shape=PxRigidActorExt::createExclusiveShape(*a,sphere,*mat);
    Reader reader;
    if(!shape || !w.scene->addActor(*a) || !w.scene->addActor(*b) || !reader.init(gpu)) return false;
    for(PxU32 step=0;step<4;step++)
    {
        if(step && (mode&4)) w.scene->removeActor(*a);
        const PxU32 off=(step+((mode>>1)&1))&1;
        shape->setSimulationFilterData(PxFilterData(off,0,0,0));
        if(step && (mode&4) && !w.scene->addActor(*a)) return false;
        if(step && (mode&8) && !w.scene->resetFiltering(*a)) return false;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true)) return false;
        PxVec4 sample(0.f);
        if(!reader.read(*w.scene,gpu,sample) || !trace.compare(&sample,1,step,"contact stream")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    // Both solvers and both initial masks. Change only filter data, then
    // force manager reconstruction via reinsertion or resetFiltering.
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11};
    return sceneTraceMain(argc,argv,"Contact mask",modes,run);
}
