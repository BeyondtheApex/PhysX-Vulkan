// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanDeformableVolume.h>
#include "RegressionDevice.h"
#endif
#ifdef TEST_MIXED_FILTER
#define TEST_CONTACTS
#endif
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace physx;

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook final : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif
PxFilterFlags filter(PxFilterObjectAttributes a,PxFilterData,PxFilterObjectAttributes b,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    // Keep direct cloth-volume contacts disabled in this attachment test.
    if(PxGetFilterObjectType(a)==PxFilterObjectType::eRIGID_DYNAMIC ||
       PxGetFilterObjectType(b)==PxFilterObjectType::eRIGID_DYNAMIC) return PxFilterFlag::eDEFAULT;
#ifdef TEST_CONTACTS
    return PxFilterFlag::eDEFAULT;
#else
    return PxFilterFlag::eSUPPRESS;
#endif
}

struct World
{
    PxScene* scene=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxDeformableVolume* volume=nullptr;
    PxDeformableSurface* surface=nullptr;
    PxDeformableAttachment* link=nullptr;
    PxDeformableElementFilter* mask=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxDeformableVolumeMaterial* material=nullptr;
    PxShape* shape=nullptr;
    ~World()
    {
        PX_RELEASE(mask);
        PX_RELEASE(link);
        PX_RELEASE(rigid);
        PX_RELEASE(surface);
        PX_RELEASE(volume);
        PX_RELEASE(shape);
        PX_RELEASE(material);
        PX_RELEASE(asset);
        PX_RELEASE(scene);
    }
};
using S=PxDeformableSurfaceDataFlag;
using V=PxDeformableVolumeDataFlag;
struct Snapshot
{
    PxVec4 surface[9],volume[16],reports[4];
    bool transfer(Context& ctx,World& w,bool upload)
    {
#ifdef TEST_CUDA
        PxScopedCudaLock lock(ctx);
        auto copy=[&](PxVec4* device,PxVec4* host,PxU32 n)
        {
            const auto addr=reinterpret_cast<CUdeviceptr>(device);
            auto* driver=ctx.getCudaContext();
            return device && !(upload?driver->memcpyHtoD(addr,host,n*16):driver->memcpyDtoH(host,addr,n*16));
        };
        if(!copy(w.surface->getPositionInvMassBufferD(),surface,3) ||
           !copy(w.surface->getVelocityBufferD(),surface+3,3) ||
           !copy(w.surface->getRestPositionBufferD(),surface+6,3) ||
           !copy(w.volume->getSimPositionInvMassBufferD(),volume,4) ||
           !copy(w.volume->getSimVelocityBufferD(),volume+4,4) ||
           !copy(w.volume->getPositionInvMassBufferD(),volume+8,4) ||
           !copy(w.volume->getRestPositionBufferD(),volume+12,4)) return false;
        if(upload) { w.surface->markDirty(S::eALL); w.volume->markDirty(V::eALL); }
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanSurfaceHostData s={surface,surface+3,surface+6,3};
        PxVulkanVolumeHostData v={volume,volume+4,volume+8,volume+12,4,4};
        if(upload) return PxUploadVulkanSurfaceData(*w.surface,s,S::eALL) && PxUploadVulkanVolumeData(*w.volume,v,V::eALL);
        return PxDownloadVulkanSurfaceData(*w.surface,s,S::eALL) && PxDownloadVulkanVolumeData(*w.volume,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        PxDeformableBody* bodies[]={w.surface,w.volume};
        for(PxU32 i=0;i<2;++i)
        {
            const auto b=bodies[i]->getWorldBounds(1.f);
            if(!b.isValid() || b.isEmpty()) return false;
            reports[2*i]=PxVec4(b.minimum,bodies[i]->getWakeCounter());
            reports[2*i+1]=PxVec4(b.maximum,bodies[i]->isSleeping()?1.f:0.f);
        }
        return true;
    }
};
static_assert(sizeof(Snapshot)==29*16,"Canonical body state");

bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    PxVec3 p[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
#ifdef TEST_CONTACTS
    if(mode&128) for(auto& point:p) point.x+=4.f;
#endif
    const PxU32 ids[]={0,1,2,3};
    PxTetrahedronMeshDesc t;
    t.points.data=p; t.points.stride=sizeof(PxVec3); t.points.count=4;
    t.tetrahedrons.data=ids; t.tetrahedrons.stride=16; t.tetrahedrons.count=1;
    auto* asset=w.asset=PxCreateDeformableVolumeMesh(params,t,t,PxDeformableVolumeSimulationDataDesc(),insert);
    auto* vm=w.material=sdk.createDeformableVolumeMaterial(1024.f,.25f,mode&32?.25f:0.f);
    const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    auto* vs=w.shape=asset && vm?sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&vm,1,true,flags):nullptr;
    const bool volume=vs && w.volume->attachShape(*vs) &&
        w.volume->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
    if(!volume) return false;

    PxTriangleMeshDesc d;
    d.points.data=p; d.points.stride=sizeof(PxVec3); d.points.count=3;
    d.triangles.data=ids; d.triangles.stride=12; d.triangles.count=1;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,d,insert);
    auto* sm=sdk.createDeformableSurfaceMaterial(1024.f,.25f,mode&32?.5f:0.f,.03125f);
    auto* ss=mesh && sm?sdk.createShape(PxTriangleMeshGeometry(mesh),&sm,1,true,flags):nullptr;
    const bool surface=ss && w.surface->attachShape(*ss);
    PX_RELEASE(ss);
    PX_RELEASE(sm);
    PX_RELEASE(mesh);
    if(!surface || !w.scene->addActor(*w.volume) || !w.scene->addActor(*w.surface)) return false;
    w.volume->setSolverIterationCounts(mode&8?6:4,1);
    w.surface->setSolverIterationCounts(mode&4?5:4,mode&8?3:1);
    w.volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    w.surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    w.surface->setLinearDamping(0);
#ifdef TEST_CONTACTS
    w.surface->getShape()->setContactOffset(.0625f);
    w.surface->getShape()->setRestOffset(.03125f);
    w.volume->getShape()->setContactOffset(.0625f);
    w.volume->getShape()->setRestOffset(.015625f);
#endif
    for(PxU32 i=0;i<4;++i)
    {
        s.volume[i]=s.volume[i+8]=PxVec4(p[i],1);
        s.volume[i+4]=PxVec4(PxZero);
        s.volume[i+12]=PxVec4(p[i],0);
#ifdef TEST_CONTACTS
        if(mode&16) { s.volume[i].x+=4.f; s.volume[i+8].x+=4.f; }
#endif
    }
    for(PxU32 i=0;i<3;++i)
    {
        s.surface[i]=PxVec4(p[i]+PxVec3(0,0,-.015625f),1);
        s.surface[i+3]=PxVec4(0,0,-.125f,0);
        s.surface[i+6]=PxVec4(p[i],0);
#ifdef TEST_CONTACTS
        if(!(mode&64)) { s.surface[i].x+=.25f; s.surface[i].y+=.25f; }
        if(mode&16) s.surface[i].x+=4.f;
        if(mode&32) s.surface[i+3].x=.25f;
        s.surface[i].z=(mode&8)?.00390625f:-.03125f;
#endif
    }
    return true;
}

bool attach(PxPhysics& sdk,World& w,PxU32 mode)
{
    const PxU32 id[]={0,0};
    const PxU32 a=(mode>>2)&1,b=1-a,n=(mode&8)?2u:1u;
    const PxVec4 weights[]={PxVec4(.5f,.25f,.25f,0),PxVec4(.25f,.25f,.5f,0)};
    PxDeformableAttachmentData d;
    d.actor[a]=w.volume; d.actor[b]=w.surface;
    d.type[a]=PxDeformableAttachmentTargetType::eTETRAHEDRON;
    d.type[b]=PxDeformableAttachmentTargetType::eTRIANGLE;
    d.indices[a]=d.indices[b]={id,4,n};
    d.coords[a]=d.coords[b]={weights,16,n};
    w.link=sdk.createDeformableAttachment(d);
    if(!w.link) return false;
    PxActor *x=nullptr,*y=nullptr;
    w.link->getActors(x,y);
    return x==d.actor[0] && y==d.actor[1];
}

struct Trace
{
    FILE* file=nullptr;
    PxU32 samples=0,errors=0,different=0;
    float peak=0;
    bool compare(const PxVec4* values,PxU32 n,PxU32 frame,const char* label)
    {
        for(PxU32 i=0;i<n;++i) if(!values[i].isFinite()) return false;
        samples+=4*n;
#ifdef TEST_CUDA
        PX_UNUSED(frame); PX_UNUSED(label);
        return std::fwrite(values,16,n,file)==n;
#else
        PxVec4 reference[16];
        if(std::fread(reference,16,n,file)!=n) return false;
        for(PxU32 i=0;i<n;++i)
        {
            if(!reference[i].isFinite()) return false;
            for(PxU32 j=0;j<4;++j)
            {
                const float a=reference[i][j],b=values[i][j],diff=std::abs(a-b);
                peak=PxMax(peak,diff);
                if(std::memcmp(&a,&b,4)) ++different;
                if(diff>1e-6f)
                {
                    if(!errors) std::printf("First difference frame=%u %s[%u][%u] CUDA %.9g Vulkan %.9g\n",frame,label,i,j,a,b);
                    ++errors;
                }
            }
        }
        return true;
#endif
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.surface=sdk.createDeformableSurface(ctx);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.surface=PxCreateVulkanDeformableSurface(sdk,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.surface || !w.volume || !setup(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    if(mode&2 && !attach(sdk,w,mode)) return false;
#ifdef TEST_MIXED_FILTER
    PxDeformableElementFilterData data;
    const PxU32 side=(mode>>8)&1;
    data.actor[side]=w.surface;
    data.actor[1-side]=w.volume;
    const PxU32 id=0,one=1;
    for(PxU32 i=0;i<2;++i)
    {
        if(mode&(i==side?512u:1024u))
        {
            if(mode&2048u)
            {
                data.groupElementCounts[i].count=1;
                data.groupElementCounts[i].data=&id;
                data.groupElementCounts[i].stride=4;
            }
            continue;
        }
        data.groupElementCounts[i].count=data.groupElementIndices[i].count=1;
        data.groupElementCounts[i].data=&one;
        data.groupElementIndices[i].data=&id;
        data.groupElementCounts[i].stride=data.groupElementIndices[i].stride=4;
    }
    w.mask=sdk.createDeformableElementFilter(data);
    if(!w.mask) return false;
    PxActor *left=nullptr,*right=nullptr;
    w.mask->getActors(left,right);
    if(left!=data.actor[0] || right!=data.actor[1]) return false;
#endif
#ifdef TEST_DYNAMIC
    // One dynamic sphere touches both FEM actors. It must see impulses
    // from the surface before the volume reads its velocities.
    w.rigid=sdk.createRigidDynamic(PxTransform(PxVec3(.25f,.25f,-.24609375f)));
    auto* mat=sdk.createMaterial(.25f,.125f,0);
    auto* sphere=mat && w.rigid?PxRigidActorExt::createExclusiveShape(*w.rigid,PxSphereGeometry(.25f),*mat):nullptr;
    PX_RELEASE(mat);
    if(!sphere) return false;
    w.rigid->setMass(1.5f);
    w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
    w.rigid->setLinearVelocity(PxVec3(.125f,0,.25f));
    w.rigid->setSolverIterationCounts(mode&8?7:4,mode&4?2:1);
    if(!w.scene->addActor(*w.rigid)) return false;
#endif
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==8 && (mode&4)) PX_RELEASE(w.link);
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,w,false) || !s.report(w)) return false;
        if(frame==0)
            std::printf("Mode %u first vz surface %.9g volume %.9g\n",mode,s.surface[3].z,s.volume[4].z);
        if(!trace.compare(s.surface,9,frame,"surface") || !trace.compare(s.volume,16,frame,"volume") ||
           !trace.compare(s.reports,4,frame,"reports")) return false;
#ifdef TEST_DYNAMIC
        const auto pose=w.rigid->getGlobalPose();
        const PxVec4 rigid[]={PxVec4(pose.p,float(w.rigid->isSleeping())),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                             PxVec4(w.rigid->getLinearVelocity(),0),PxVec4(w.rigid->getAngularVelocity(),0)};
        if(!trace.compare(rigid,4,frame,"rigid")) return false;
#endif
    }
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    const char* openMode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    const char* openMode="rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid() && PxGetPhysicsGpu();
#else
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    bool ok=ctx!=nullptr;
#endif
    Trace total;
    ok=ok && cpu && sdk && !fopen_s(&total.file,argv[1],openMode);
#ifdef TEST_CONTACTS
#ifdef TEST_MIXED_FILTER
    const PxU32 modes[]={0,1,256,257,512,513,768,769,1024,1025,1280,1281,
                         2560,2561,2816,2817,3072,3073,3328,3329};
#else
    // 16/17 move the live state before step one. 128/129 translate
    // both cooked rest meshes too, including their starting broad phase.
    // The final pair also projects the triangle-tetrahedron attachment.
    const PxU32 modes[]={0,1,8,9,16,17,128,129,32,33,64,65,2,3};
#endif
#else
    const PxU32 modes[]={0,1,2,3,6,7,10,11,14,15};
#endif
    for(PxU32 mode:modes)
    {
        if(!ok) break;
        Trace trace{total.file};
        ok=run(*sdk,*ctx,*cpu,mode,trace);
        std::printf("Mode %u %s %u components, %u outliers, peak %.9g, %u bit differences\n",mode,ok?"complete":"failed",
                    trace.samples,trace.errors,trace.peak,trace.different);
        total.samples+=trace.samples;
        total.errors+=trace.errors;
        total.peak=PxMax(total.peak,trace.peak);
        total.different+=trace.different;
    }
#ifndef TEST_CUDA
    if(ok && (std::fgetc(total.file)!=EOF || std::ferror(total.file))) ok=false;
#endif
    if(total.file && std::fclose(total.file)) ok=false;
#ifdef TEST_CONTACTS
#ifdef TEST_MIXED_FILTER
    const auto label="SurfaceVolumeFilter";
#else
    const auto label="SurfaceVolumeContacts";
#endif
#else
    const auto label="SurfaceVolume";
#endif
    std::printf("%s full: %u components, %u outliers, peak %.9g, %u bit differences\n",label,
                total.samples,total.errors,total.peak,total.different);
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(sdk) sdk->release();
    foundation->release();
    return !ok?1:total.errors?2:0;
}
