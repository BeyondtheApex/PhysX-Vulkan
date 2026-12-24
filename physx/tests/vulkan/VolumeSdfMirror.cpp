// SPDX-License-Identifier: Apache-2.0
// Independent four-cell volume against a reflected SDF box.
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableVolume.h>
#include "RegressionDevice.h"
#endif
using namespace physx;
#include "SDFCook.h"

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif

struct MirrorTrace
{
    FILE* file=nullptr;
    PxU32 samples=0,errors=0,different=0,checks=0,misses=0;
    float peak=0.f;
    bool record(const float* data,PxU32 n)
    {
        for(PxU32 i=0;i<n;++i) if(!std::isfinite(data[i])) return false;
#if defined(TEST_VOLUME_SDF_MIRROR) && !defined(TEST_CUDA)
        float ref[64];
        if(n>64 || std::fread(ref,sizeof(float),n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!std::isfinite(ref[i])) return false;
            const float diff=std::abs(ref[i]-data[i]);
            peak=PxMax(peak,diff);
            if(std::memcmp(ref+i,data+i,sizeof(float))) ++different;
            if(diff>1.e-5f)
            {
                if(!errors) std::printf("First difference at %u CUDA %.9g Vulkan %.9g\n",samples+i,ref[i],data[i]);
                ++errors;
            }
        }
#else
        if(std::fwrite(data,sizeof(float),n,file)!=n) return false;
#endif
        samples+=n;
        return true;
    }
};

struct Actor
{
    PxDeformableVolume* body=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
#ifdef TEST_CUDA
    PxCudaContextManager* cuda=nullptr;
#endif
    ~Actor()
    {
#ifdef TEST_CUDA
        if(p) PX_EXT_PINNED_MEMORY_FREE(*cuda,p);
        if(v) PX_EXT_PINNED_MEMORY_FREE(*cuda,v);
        if(c) PX_EXT_PINNED_MEMORY_FREE(*cuda,c);
        if(r) PX_EXT_PINNED_MEMORY_FREE(*cuda,r);
#else
        PxFreeVulkanVolumeHostMirror(p,v,c,r);
#endif
        PX_RELEASE(body);
        PX_RELEASE(asset);
    }
    bool sample(MirrorTrace& trace)
    {
#ifdef TEST_CUDA
        cuda->acquireContext();
        auto* driver=cuda->getCudaContext();
        auto copy=[&](PxVec4* dst,PxVec4* src){
            return driver->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),256)==0;
        };
        bool ok=copy(p,body->getSimPositionInvMassBufferD()) && copy(v,body->getSimVelocityBufferD()) &&
                copy(c,body->getPositionInvMassBufferD()) && copy(r,body->getRestPositionBufferD());
        cuda->releaseContext();
        if(!ok) return false;
#else
        const PxVulkanVolumeHostData view={p,v,c,r,16,16};
        if(!PxDownloadVulkanVolumeData(*body,view,PxDeformableVolumeDataFlag::eALL)) return false;
#endif
        const auto b=body->getWorldBounds(1.f);
        if(b.isEmpty() || !b.isValid()) return false;
        for(auto* values:{p,v,c,r})
            for(PxU32 i=0;i<16;++i) if(!trace.record(&values[i].x,4)) return false;
        const float extra[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                             body->getWakeCounter(),float(body->isSleeping())};
        return trace.record(extra,8);
    }
};

bool test(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,PxU32 mode,MirrorTrace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=PxVec3(0.f);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&256?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    struct Owner { PxScene* scene; ~Owner(){ PX_RELEASE(scene); } };
#ifdef TEST_CUDA
    desc.cudaContextManager=&context;
    Owner world{sdk.createScene(desc)};
#else
    Owner world{PxCreateVulkanScene(sdk,desc,context)};
#endif
    if(!world.scene) return false;
    // Low three bits select scale signs, the next two the obstacle and filter.
    // Bit 5 places the leading vertices exactly on the analytical box face.
    // Bits 6-7 select SDF storage and bit 8 selects the solver.
    const PxU32 kind=(mode>>3)&3;
    // Block 512 scans the positive-scale planar contact from both sides.
    const bool scan=mode>=512;
    const float gap=scan?(float(mode&7)-3.f)/512.f:(mode&32?0.f:-.015625f);
    const PxVec3 scale=scan?PxVec3(1.25f,1.f,.875f):PxVec3(mode&1?-1.25f:1.25f,mode&2?-1.f:1.f,mode&4?-.875f:.875f);
    const PxTransform pose(PxVec3(-1.25f,2.f,0.f));
    struct Obstacle
    {
        PxRigidActor* rigid=nullptr;
        ~Obstacle(){ PX_RELEASE(rigid); }
    } obstacle;
    auto* mesh=scenesdf::cook((mode>>6)&3,false,sdk.getPhysicsInsertionCallback());
    auto* material=sdk.createMaterial(0.f,0.f,0.f);
    auto* collider=mesh && mesh->getSDF() && material?
        sdk.createShape(PxTriangleMeshGeometry(mesh,PxMeshScale(scale)),*material,true):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(material);
    if(!collider) return false;
    collider->setRestOffset(.00390625f);
    auto* dynamic=kind>=2?sdk.createRigidDynamic(pose):nullptr;
    if(dynamic)
    {
        dynamic->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,kind==2);
        dynamic->setMass(8.f);
        dynamic->setMassSpaceInertiaTensor(PxVec3(1.f));
    }
    auto& rigid=obstacle.rigid;
    if(kind>=2) rigid=dynamic;
    else rigid=sdk.createRigidStatic(pose);
    bool installed=rigid && rigid->attachShape(*collider) && world.scene->addActor(*rigid);
    collider->release();
    if(!installed) return false;

    Actor a;
#ifdef TEST_CUDA
    a.cuda=&context;
    a.body=sdk.createDeformableVolume(context);
#else
    a.body=PxCreateVulkanDeformableVolume(sdk,context);
#endif
    if(!a.body) return false;
    PxArray<PxVec3> vertices;
    PxArray<PxU32> indices;
    // Four disconnected cells allow independent hit and mask observations.
    for(PxU32 i=0;i<4;++i)
    {
        const PxVec3 origin(0.f,i&1?.21875f:-.28125f,i&2?.15625f:-.21875f);
        vertices.pushBack(origin);
        vertices.pushBack(origin+PxVec3(.25f,0,0));
        vertices.pushBack(origin+PxVec3(.125f,.1875f,0));
        vertices.pushBack(origin+PxVec3(.125f,0,.1875f));
        for(PxU32 j=0;j<4;++j) indices.pushBack(4*i+j);
    }
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    PxTetrahedronMeshDesc descTet(vertices,indices);
    a.asset=PxCreateDeformableVolumeMesh(params,descTet,descTet,PxDeformableVolumeSimulationDataDesc(),sdk.getPhysicsInsertionCallback());
    if(!a.asset || a.asset->getSimulationMesh()->getNbVertices()!=16 ||
       a.asset->getCollisionMesh()->getNbVertices()!=16 || a.asset->getCollisionMesh()->getNbTetrahedrons()!=4) return false;
    // Find each leading vertex from the public collision tetrahedron index.
    // CPU, simulation and GPU cooking orders need not agree.
    const auto& collision=*a.asset->getCollisionMesh();
    const auto& simulation=*a.asset->getSimulationMesh();
    const void* tet=collision.getTetrahedrons();
    const auto small=collision.getTetrahedronMeshFlags().isSet(PxTetrahedronMeshFlag::e16_BIT_INDICES);
    PxU32 leading[4]={};
    for(PxU32 i=0;i<4;++i)
    {
        PxU32 count=0;
        for(PxU32 j=4*i;j<4*i+4;++j)
        {
            const auto v=small?PxU32(static_cast<const PxU16*>(tet)[j]):static_cast<const PxU32*>(tet)[j];
            if(v>=16) return false;
            const auto& p=collision.getVertices()[v];
            if(p.x==0.f)
                for(PxU32 k=0;k<16;++k) if(simulation.getVertices()[k]==p) { leading[i]=k; ++count; }
        }
        if(count!=1) return false;
    }
    std::printf("Leading %u %u %u %u %u\n",mode,leading[0],leading[1],leading[2],leading[3]);
    auto* mat=sdk.createDeformableVolumeMaterial(20000.f,.3f,0.f);
    auto* shape=mat?sdk.createShape(PxTetrahedronMeshGeometry(a.asset->getCollisionMesh()),&mat,1,true,
                                  PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE):nullptr;
    PX_RELEASE(mat);
    if(!shape) return false;
    shape->setRestOffset(.005859375f);
    installed=a.body->attachShape(*shape) &&
        a.body->attachSimulationMesh(*a.asset->getSimulationMesh(),*a.asset->getDeformableVolumeAuxData()) &&
        world.scene->addActor(*a.body);
    shape->release();
    if(!installed) return false;
    a.body->setSolverIterationCounts(4,1);
    a.body->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    using Ext=PxDeformableVolumeExt;
#ifdef TEST_CUDA
    Ext::allocateAndInitializeHostMirror(*a.body,a.cuda,a.p,a.v,a.c,a.r);
#else
    Ext::allocateAndInitializeHostMirror(*a.body,nullptr,a.p,a.v,a.c,a.r);
#endif
    if(!a.p || !a.v || !a.c || !a.r) return false;
    Ext::transform(*a.body,PxTransform(PxVec3(gap,2.f,0.f)),1.f,a.p,a.v,a.c,a.r);
    Ext::updateMass(*a.body,100.f,50.f,a.p);
    Ext::copyToDevice(*a.body,PxDeformableVolumeDataFlag::eALL,a.p,a.v,a.c,a.r);

    struct Filter { PxDeformableElementFilter* item=nullptr; ~Filter(){ PX_RELEASE(item); } } filter;
    if(kind)
    {
        const PxU32 side=mode&1;
        const PxU32 ids[]={0,2},count=2;
        PxDeformableElementFilterData d;
        d.actor[side]=a.body;
        d.actor[1-side]=rigid;
        d.groupElementCounts[side]={&count,4,1};
        d.groupElementIndices[side]={ids,4,2};
        filter.item=sdk.createDeformableElementFilter(d);
        if(!filter.item) return false;
    }
    for(PxU32 f=0;f<4;++f)
    {
        if(f==2) PX_RELEASE(filter.item);
        if(kind==2) dynamic->setKinematicTarget(pose);
        PxU32 status=0;
        if(!world.scene->simulate(1.f/128.f) || !world.scene->fetchResults(true,&status) || status || !a.sample(trace)) return false;
        if(f==0 || f==2)
        {
            const float initial=gap;
            for(PxU32 i=0;i<4;++i)
            {
                const bool masked=kind && !f && !(i&1);
                const float x=a.p[leading[i]].x;
                ++trace.checks;
                if(masked?std::abs(x-initial)>1.e-5f:x<=initial) ++trace.misses;
            }
        }
        const auto frame=rigid->getGlobalPose();
        const auto v=dynamic?dynamic->getLinearVelocity():PxVec3(0.f);
        const auto w=dynamic?dynamic->getAngularVelocity():PxVec3(0.f);
        const float values[]={frame.p.x,frame.p.y,frame.p.z,frame.q.x,frame.q.y,frame.q.z,frame.q.w,v.x,v.y,v.z,w.x,w.y,w.z};
        if(!trace.record(values,13)) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_VOLUME_SDF_MIRROR
    constexpr int args=2;
#else
    constexpr int args=3;
#endif
#ifdef TEST_CUDA
    if(argc!=args) return 1;
#else
    if(!regressionDevice::parse(argc,argv,args)) return 1;
#endif
#ifndef TEST_VOLUME_SDF_MIRROR
    PxU32 mode=0;
    const char* end=argv[2]+std::strlen(argv[2]);
    const auto parsed=std::from_chars(argv[2],end,mode);
    if(parsed.ec!=std::errc() || parsed.ptr!=end || (mode>512 || (mode&7))) return 1;
    const PxU32 blocks[]={mode};
#else
    const PxU32 blocks[]={0,8,80,152,264};
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* base=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!base) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*base,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*base,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*base,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    MirrorTrace trace;
#if defined(TEST_VOLUME_SDF_MIRROR) && !defined(TEST_CUDA)
    const char* access="rb";
#else
    const char* access="wbx";
#endif
    ok=ok && sdk && cpu && !fopen_s(&trace.file,argv[1],access);
    for(PxU32 block:blocks)
        for(PxU32 i=0;ok && i<8;++i) ok=test(*sdk,*ctx,*cpu,block+i,trace);
#if defined(TEST_VOLUME_SDF_MIRROR) && !defined(TEST_CUDA)
    if(ok && (std::fgetc(trace.file)!=EOF || std::ferror(trace.file))) ok=false;
#endif
    if(trace.file && std::fclose(trace.file)) ok=false;
    std::printf("Mirror SDF full: %u components, %u outliers, peak %.9g, %u bit differences\n",
                trace.samples,trace.errors,trace.peak,trace.different);
    std::printf("Mirror geometry %u checks, %u failures\n",trace.checks,trace.misses);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    base->release();
#if defined(TEST_VOLUME_SDF_MIRROR) && !defined(TEST_CUDA)
    return !ok?1:trace.errors || trace.misses?2:0;
#else
    return ok?0:1;
#endif
}
