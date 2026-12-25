// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDeformableVolume.h>
#include "RegressionDevice.h"
#endif
#include <cstdio>
#include <cmath>
#include <cstring>
using namespace physx;

namespace {
constexpr PxU32 count=3;
#ifdef TEST_PARTICLE_RING
constexpr PxU32 vertices=6,tets=4;
#elif defined(TEST_PARTICLE_MULTITET)
constexpr PxU32 vertices=5,tets=2;
#else
constexpr PxU32 vertices=4,tets=1;
#endif
#include "InstalledClient/ParticleIO.h"
#ifdef TEST_CUDA
struct Hook final : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#endif
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData x,PxFilterObjectAttributes,PxFilterData y,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return x.word0 || y.word0?PxFilterFlag::eSUPPRESS:PxFilterFlag::eDEFAULT;
}

struct World
{
    PxScene* scene=nullptr;
    PxPBDParticleSystem* system=nullptr;
    PxPBDMaterial* pm=nullptr;
#ifdef TEST_CUDA
    PxParticleBuffer* buffer=nullptr;
#else
    PxVulkanParticleBuffer* buffer=nullptr;
#endif
    PxDeformableVolume* volume=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxDeformableVolumeMaterial* material=nullptr;
    PxShape* shape=nullptr;
    ~World()
    {
        PX_RELEASE(system);
        PX_RELEASE(buffer);
        PX_RELEASE(pm);
        PX_RELEASE(volume);
        PX_RELEASE(shape);
        PX_RELEASE(material);
        PX_RELEASE(asset);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableVolumeDataFlag;
struct Snapshot
{
    PxVec4 volume[4*vertices],reports[2];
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
        if(!copy(w.volume->getSimPositionInvMassBufferD(),volume,vertices) ||
           !copy(w.volume->getSimVelocityBufferD(),volume+vertices,vertices) ||
           !copy(w.volume->getPositionInvMassBufferD(),volume+2*vertices,vertices) ||
           !copy(w.volume->getRestPositionBufferD(),volume+3*vertices,vertices)) return false;
        if(upload) w.volume->markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanVolumeHostData v={volume,volume+vertices,volume+2*vertices,volume+3*vertices,vertices,vertices};
        if(upload) return PxUploadVulkanVolumeData(*w.volume,v,V::eALL);
        return PxDownloadVulkanVolumeData(*w.volume,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        const auto b=w.volume->getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,w.volume->getWakeCounter());
        reports[1]=PxVec4(b.maximum,w.volume->isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==(4*vertices+2)*16,"Canonical body state");

bool setup(PxPhysics& sdk,Context& ctx,World& w,Snapshot& s,Particles& data,PxU32 mode)
{
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    // Start with one tet, add a neighbor across z=0 and finally
    // close the ring around the common edge from vertex 0 to 2.
    // Cooking uses the requested prefix of both arrays.
    const PxVec3 p[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1},{0,0,-1},{-1,0,0}};
    const PxU32 ids[]={0,1,2,3,0,2,1,4,0,2,5,3,0,5,2,4};
    PxTetrahedronMeshDesc t;
    t.points.data=p; t.points.stride=sizeof(PxVec3); t.points.count=vertices;
    t.tetrahedrons.data=ids; t.tetrahedrons.stride=16; t.tetrahedrons.count=tets;
    auto* asset=w.asset=PxCreateDeformableVolumeMesh(params,t,t,PxDeformableVolumeSimulationDataDesc(),insert);
    auto* vm=w.material=sdk.createDeformableVolumeMaterial(1024.f,.25f,mode&4?.25f:0.f);
    const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    auto* vs=w.shape=asset && vm?sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&vm,1,true,flags):nullptr;
    const bool volume=vs && w.volume->attachShape(*vs) &&
        w.volume->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
    if(!volume) return false;

    vs->setContactOffset(.03125f);
    if(mode&8) vs->setRestOffset(.0078125f);
    w.pm=sdk.createPBDMaterial(mode&4?.125f:0.f,0,0,0,0,0,0,0,0);
    if(mode&16) w.system->setParticleFlag(PxParticleFlag::eDISABLE_RIGID_COLLISION,true);
    if(!w.pm || !w.scene->addActor(*w.volume) || !w.scene->addActor(*w.system)) return false;
    w.volume->setSolverIterationCounts(mode&8?6:4,1);
    w.volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    w.system->setSolverIterationCounts(4,1);
    if(mode&32) w.system->setParticleFlag(PxParticleFlag::eDISABLE_RIGID_COLLISION,true);
    if((mode&48) && !(w.system->getParticleFlags()&PxParticleFlag::eDISABLE_RIGID_COLLISION)) return false;
    w.system->setRestOffset(.03125f);
    w.system->setContactOffset(.0625f);
    if(!(mode&2)) w.system->setSimulationFilterData(PxFilterData(1,0,0,0));
    const auto phase=w.system->createPhase(w.pm,PxParticlePhaseFlags());
    for(PxU32 i=0;i<vertices;++i)
    {
        s.volume[i]=s.volume[i+2*vertices]=PxVec4(p[i],1);
        s.volume[i+vertices]=PxVec4(PxZero);
        s.volume[i+3*vertices]=PxVec4(p[i],0);
    }
    for(PxU32 i=0;i<count;++i)
    {
        const float x=i==0?.25f:i==1?.625f:.125f;
        // 512 puts every particle near the exposed y=0 faces of the ring.
        const float y=mode&512?.046875f:i==2?.625f:.25f;
        const float z=i && !(mode&8)?-.25f:mode&4?.0078125f:-.015625f;
        data.position[i]=PxVec4(x,y,z,i==2?.5f:1.f);
        data.velocity[i]=PxVec4(mode&4?.125f:0.f,0,.25f,0);
#if defined(TEST_PARTICLE_MULTITET) || defined(TEST_PARTICLE_RING)
        // 64 brings all three particles close to the common edge.
        // 128 selects a sloping face and 256 starts inside the solid.
        if(i==0 || (mode&64))
        {
            data.position[i].x=-.015625f;
            if(mode&128) data.position[i].x=1.0078125f-y;
            if(mode&256) data.position[i].x=.158f;
        }
        else data.position[i].z=-1.5f;
#endif
        data.phase[i]=phase;
    }
    if(!transfer(ctx,*w.buffer,data,true)) return false;
    w.buffer->setNbActiveParticles(count);
    w.buffer->raiseFlags(PxParticleBufferFlag::eALL);
    w.system->addParticleBuffer(w.buffer);
    return true;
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
        if(!file) return true; // Independent capacity probe, finite states only.
        PxVec4 reference[4*vertices];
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

struct RetryFrame { Snapshot body; Particles particles; };

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace,PxU32 limit=0,
         RetryFrame* reference=nullptr,bool retry=false)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    if(limit) desc.gpuDynamicsConfig.maxDeformableVolumeContacts=limit;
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
    w.system=sdk.createPBDParticleSystem(ctx);
    w.buffer=sdk.createParticleBuffer(count+1,&ctx);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    w.buffer=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    Particles data;
    if(!w.scene || !w.system || !w.buffer || !w.volume || !setup(sdk,ctx,w,s,data,mode) || !s.transfer(ctx,w,true)) return false;
    if(retry)
    {
        // Each of the three particles starts in contact with every tet.
        // Failure must reach fetchResults before either actor publishes.
        Snapshot current;
        Particles result;
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) ||
           status!=PxErrorCode::eINTERNAL_ERROR) return false;
        w.scene->fetchResultsParticleSystem();
        if(!current.transfer(ctx,w,false) || !transfer(ctx,*w.buffer,result,false)) return false;
        const bool unchanged=!std::memcmp(s.volume,current.volume,sizeof(s.volume)) &&
                             !std::memcmp(data.position,result.position,sizeof(data.position)) &&
                             !std::memcmp(data.velocity,result.velocity,sizeof(data.velocity)) &&
                             !std::memcmp(data.phase,result.phase,sizeof(data.phase));
        std::printf("Mode %u overflow status=%x unchanged=%u\n",mode,status,unsigned(unchanged));
        if(!unchanged) return false;
#ifndef TEST_CUDA
        PxSimulationStatistics stats;
        w.scene->getSimulationStatistics(stats);
        const auto& demand=stats.gpuDynamicsMemoryConfigStatistics;
        std::printf("Volume demand %u, capacity %u\n",demand.deformableVolumeContacts,limit);
        if(demand.deformableVolumeContacts<=limit || demand.softbodyContacts!=demand.deformableVolumeContacts)
            return false;
#endif
    }
    if(reference)
    {
        // Keep the contacts from the first particle only. Preserve
        // all active particles, solver settings and public volume buffers.
        data.position[1].z=data.position[2].z=tets==1?-.25f:-1.5f;
        if(!transfer(ctx,*w.buffer,data,true)) return false;
        w.buffer->raiseFlags(PxParticleBufferFlag::eALL);
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status) return false;
        w.scene->fetchResultsParticleSystem();
        if(!s.transfer(ctx,w,false) || !s.report(w) || !transfer(ctx,*w.buffer,data,false)) return false;
        if(frame==0)
        {
            std::printf("Mode %u first vz particle %.9g volume %.9g\n",mode,data.velocity[0].z,s.volume[vertices].z);
            if((mode&2) && !(mode&48) && s.volume[vertices].z==0.f) return false;
            if((mode&32) && (s.volume[vertices].z!=0.f || data.velocity[0].z!=.25f)) return false;
        }
        if(reference)
        {
            RetryFrame& original=reference[frame];
            if(!retry) original={s,data};
            else if(std::memcmp(&s,&original.body,sizeof(s)) ||
                    std::memcmp(data.position,original.particles.position,sizeof(data.position)) ||
                    std::memcmp(data.velocity,original.particles.velocity,sizeof(data.velocity)) ||
                    std::memcmp(data.phase,original.particles.phase,sizeof(data.phase))) return false;
        }
        if(!trace.compare(data.position,count,frame,"position") || !trace.compare(data.velocity,count,frame,"velocity") ||
           !trace.compare(s.volume,4*vertices,frame,"volume") || !trace.compare(s.reports,2,frame,"reports")) return false;
    }
    return true;
}
}

int main(int argc,char** argv)
{
    bool capacity=false;
#ifdef TEST_CUDA
    if(argc!=2) return 1;
    if(!std::strcmp(argv[1],"--capacity")) return 1;
    const char* openMode="wb";
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
    capacity=!std::strcmp(argv[1],"--capacity");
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
    ok=ok && cpu && sdk && (capacity || !fopen_s(&total.file,argv[1],openMode));
    if(capacity)
    {
        Trace baseline,restored;
        RetryFrame reference[16];
        constexpr PxU32 begin=tets==1?10:tets==2?74:586;
        constexpr PxU32 samples=2*16*(2*count+4*vertices+2)*4;
        for(PxU32 mode=begin;mode<begin+2 && ok;++mode)
            ok=run(*sdk,*ctx,*cpu,mode,baseline,tets,reference) &&
               run(*sdk,*ctx,*cpu,mode,restored,tets,reference,true) &&
               run(*sdk,*ctx,*cpu,mode,total,tets*count);
        if(ok && (baseline.samples!=samples || restored.samples!=samples || total.samples!=samples)) ok=false;
        if(ok) std::printf("VolumeParticle retry %u components and all phases matched fresh scenes exactly\n",samples);
        std::printf("VolumeParticle capacity %s, %u finite components at exact capacity\n",
                    ok?"passed":"failed",total.samples);
    }
#if defined(TEST_PARTICLE_MULTITET) || defined(TEST_PARTICLE_RING)
    const PxU32 modes[]={
        2,3,6,7,74,75,78,79,130,131,134,135,202,203,206,207,258,259,262,263,330,331,334,335,
#ifdef TEST_PARTICLE_RING
        586,587,590,591,
#endif
    };
#elif defined(TEST_PARTICLE_DISABLE)
    // Enabled, disabled before scene insertion, and disabled afterwards.
    // The flag reads back set in both cases. Compare all states even if
    // the reference registered an initial broad-phase pair before insertion.
    const PxU32 modes[]={2,3,18,19,34,35};
#else
    const PxU32 modes[]={0,1,2,3,6,7,10,11,14,15};
#endif
    for(PxU32 mode:modes)
    {
        if(!ok || capacity) break;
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
    if(ok && !capacity && (std::fgetc(total.file)!=EOF || std::ferror(total.file))) ok=false;
#endif
    if(total.file && std::fclose(total.file)) ok=false;
    if(!capacity)
    {
#ifdef TEST_PARTICLE_RING
        std::printf("VolumeParticleRing full: %u components, %u outliers, peak %.9g, %u bit differences\n",
#elif defined(TEST_PARTICLE_MULTITET)
        std::printf("VolumeParticleMultiTet full: %u components, %u outliers, peak %.9g, %u bit differences\n",
#elif defined(TEST_PARTICLE_DISABLE)
        std::printf("VolumeParticleDisable full: %u components, %u outliers, peak %.9g, %u bit differences\n",
#else
        std::printf("VolumeParticle full: %u components, %u outliers, peak %.9g, %u bit differences\n",
#endif
                    total.samples,total.errors,total.peak,total.different);
    }
    if(cpu) cpu->release();
    if(ctx) ctx->release();
    if(sdk) sdk->release();
    foundation->release();
    return !ok?1:total.errors?2:0;
}
