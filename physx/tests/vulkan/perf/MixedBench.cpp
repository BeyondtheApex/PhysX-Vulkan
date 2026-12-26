// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDeformableVolume.h>
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanDevice.h>
#endif
#include <atomic>
#include "Bench.h"
using namespace physx;

namespace {
template<PxU32 count>
struct IO {
#include "InstalledClient/ParticleIO.h"
};
using Context=IO<1024>::Context;
struct Errors final : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* why,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,why,file,line);
    }
};

struct World
{
    PxScene* scene=nullptr;
    PxRigidStatic* floor=nullptr;
    PxRigidDynamic* ball=nullptr;
    PxDeformableVolume* volume=nullptr;
    PxDeformableVolumeMesh* asset=nullptr;
    PxDeformableSurface* cloth=nullptr;
    PxPBDParticleSystem* system=nullptr;
    PxPBDMaterial* fluid=nullptr;
#ifdef TEST_CUDA
    PxParticleBuffer* buffer=nullptr;
#else
    PxVulkanParticleBuffer* buffer=nullptr;
#endif
    ~World()
    {
        PX_RELEASE(system);
        PX_RELEASE(buffer);
        PX_RELEASE(fluid);
        PX_RELEASE(cloth);
        PX_RELEASE(volume);
        PX_RELEASE(asset);
        PX_RELEASE(ball);
        PX_RELEASE(floor);
        PX_RELEASE(scene);
    }
    static constexpr PxU32 side=9,n=side*side;
    PxVec4 tet[16],sheet[3*n];
    bool build(PxPhysics& sdk)
    {
        auto* mat=sdk.createMaterial(.35f,.25f,0);
        if(!mat) return false;
        floor=PxCreatePlane(sdk,PxPlane(0,1,0,0),*mat);
        ball=PxCreateDynamic(sdk,PxTransform(PxVec3(.2f,.98f,.2f)),PxSphereGeometry(.2f),*mat,100.f);
        mat->release();
        if(!floor || !ball || !scene->addActor(*floor) || !scene->addActor(*ball)) return false;
        ball->setLinearVelocity(PxVec3(.15f,-.8f,0));
        PxCookingParams params(sdk.getTolerancesScale());
        params.buildGPUData=true;
        const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
        PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
        PxU32 indices[]={0,1,2,3};
        PxTetrahedronMeshDesc t;
        t.points={points,sizeof(PxVec3),4};
        t.tetrahedrons={indices,sizeof(indices),1};
        asset=PxCreateDeformableVolumeMesh(params,t,t,PxDeformableVolumeSimulationDataDesc(),sdk.getPhysicsInsertionCallback());
        auto* solid=sdk.createDeformableVolumeMaterial(200000.f,.3f,.075f);
        auto* vs=asset && solid?sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&solid,1,true,flags):nullptr;
        PX_RELEASE(solid);
        const bool ok=vs && volume->attachShape(*vs) &&
            volume->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
        PX_RELEASE(vs);
        if(!ok || !scene->addActor(*volume)) return false;
        volume->setSolverIterationCounts(8,1);
        volume->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
        for(PxU32 i=0;i<4;++i)
        {
            tet[i]=tet[8+i]=PxVec4(points[i]+PxVec3(0,.01171875f,0),.24f);
            tet[i+4]=PxVec4(0,0,0,.24f);
            tet[i+12]=PxVec4(points[i],1);
        }
        // The hanging cloth catches the bulk of the stream while its left
        // edge spills toward the inclined face below the dynamic sphere.
        PxVec3 p[n];
        std::vector<PxU32> tris;
        for(PxU32 i=0;i<n;++i)
        {
            const PxU32 x=i%side,z=i/side;
            p[i]=PxVec3(1.f+float(x)*.15625f,.34375f,float(z)*.125f);
            if(x+1<side && z+1<side)
                tris.insert(tris.end(),{i,i+side,i+1,i+1,i+side,i+side+1});
            sheet[i]=PxVec4(p[i],!z || z+1==side?0.f:1.f);
            sheet[i+n]=PxVec4(PxZero);
            sheet[i+2*n]=PxVec4(p[i],0);
        }
        PxTriangleMeshDesc d;
        d.points={p,sizeof(PxVec3),n};
        d.triangles={tris.data(),3*sizeof(PxU32),PxU32(tris.size()/3)};
        params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
        auto* mesh=PxCreateTriangleMesh(params,d,sdk.getPhysicsInsertionCallback());
        auto* fabric=sdk.createDeformableSurfaceMaterial(8192.f,.25f,.1f,.03125f);
        auto* cs=mesh && fabric && mesh->getNbVertices()==n?sdk.createShape(PxTriangleMeshGeometry(mesh),&fabric,1,true,flags):nullptr;
        PX_RELEASE(mesh);
        PX_RELEASE(fabric);
        const bool attached=cs && cloth->attachShape(*cs);
        PX_RELEASE(cs);
        if(!attached || !scene->addActor(*cloth)) return false;
        cloth->getShape()->setContactOffset(.03125f);
        cloth->getShape()->setRestOffset(.015625f);
        cloth->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
        cloth->setSolverIterationCounts(4,1);
        return true;
    }
    bool transferFem(Context& ctx,bool upload)
    {
        const auto a=PxDeformableVolumeDataFlag::eALL;
        const auto b=PxDeformableSurfaceDataFlag::eALL;
#ifdef TEST_CUDA
        ctx.acquireContext();
        auto copy=[&](PxVec4* device,PxVec4* data,PxU32 size){
            const auto d=reinterpret_cast<CUdeviceptr>(device);
            auto* c=ctx.getCudaContext();
            return device && !(upload?c->memcpyHtoD(d,data,16*size):c->memcpyDtoH(data,d,16*size));
        };
        bool ok=copy(volume->getSimPositionInvMassBufferD(),tet,4) &&
                copy(volume->getSimVelocityBufferD(),tet+4,4) &&
                copy(volume->getPositionInvMassBufferD(),tet+8,4) &&
                copy(volume->getRestPositionBufferD(),tet+12,4) &&
                copy(cloth->getPositionInvMassBufferD(),sheet,n) &&
                copy(cloth->getVelocityBufferD(),sheet+n,n) &&
                copy(cloth->getRestPositionBufferD(),sheet+2*n,n);
        ctx.releaseContext();
        if(ok && upload) { volume->markDirty(a); cloth->markDirty(b); }
        return ok;
#else
        PX_UNUSED(ctx);
        PxVulkanVolumeHostData v={tet,tet+4,tet+8,tet+12,4,4};
        PxVulkanSurfaceHostData s={sheet,sheet+n,sheet+2*n,n};
        if(upload) return PxUploadVulkanVolumeData(*volume,v,a) && PxUploadVulkanSurfaceData(*cloth,s,b);
        return PxDownloadVulkanVolumeData(*volume,v,a) && PxDownloadVulkanSurfaceData(*cloth,s,b);
#endif
    }
};

template<PxU32 size>
bool mixed(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,const bench::Options& o)
{
    World w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.cpuDispatcher=&cpu;
    d.gravity=PxVec3(0,-9.8125f,0);
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    d.filterShader=PxDefaultSimulationFilterShader;
    if(o.tgs) d.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    w.scene=sdk.createScene(d);
    w.volume=sdk.createDeformableVolume(ctx);
    w.cloth=sdk.createDeformableSurface(ctx);
    w.system=sdk.createPBDParticleSystem(ctx,96);
    w.buffer=sdk.createParticleBuffer(size+1,&ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,d,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
    w.cloth=PxCreateVulkanDeformableSurface(sdk,ctx);
    w.system=PxCreateVulkanPBDParticleSystem(sdk,ctx,96);
    w.buffer=PxCreateVulkanParticleBuffer(sdk,size+1,ctx);
#endif
    w.fluid=sdk.createPBDMaterial(.05f,.05f,0,.001f,10.f,.00704f,.0704f,0,0);
    if(!w.scene || !w.volume || !w.cloth || !w.system || !w.buffer || !w.fluid ||
       !w.build(sdk) || !w.transferFem(ctx,true)) return false;
    w.system->setContactOffset(.075f);
    w.system->setRestOffset(.05f);
    w.system->setParticleContactOffset(.09f);
    w.system->setSolidRestOffset(.05f);
    w.system->setFluidRestOffset(.05f);
    w.system->setSolverIterationCounts(4,1);
    if(!w.scene->addActor(*w.system)) return false;
    const auto phase=w.system->createPhase(w.fluid,PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseSelfCollide)|PxParticlePhaseFlag::eParticlePhaseFluid);
    typename IO<size>::Particles data;
    for(PxU32 i=0;i<size;++i)
    {
        data.position[i]=PxVec4(.63f+.1f*float(i%16),.414f+.1f*float(i/128),.08f+.1f*float(i/16%8),1);
        data.velocity[i]=PxVec4(-.3f,-.25f,0,0);
        data.phase[i]=phase;
    }
    if(!IO<size>::transfer(ctx,*w.buffer,data,true)) return false;
    w.buffer->setNbActiveParticles(size);
    w.buffer->raiseFlags(PxParticleBufferFlag::eALL);
    w.system->addParticleBuffer(w.buffer);
    bench::Timer timer(o);
    for(PxU32 f=0;f<o.warmup+o.frames;++f)
    {
        PxU32 status=0;
        timer.begin(ctx);
        if(!w.scene->simulate(1.f/128.f) || !w.scene->fetchResults(true,&status) || status) return false;
        w.scene->fetchResultsParticleSystem();
        timer.end();
    }
    timer.report(ctx,o);
    PxSimulationStatistics stats;
    w.scene->getSimulationStatistics(stats);
    const auto& usage=stats.gpuDynamicsMemoryConfigStatistics;
    if(w.buffer->getNbActiveParticles()!=size || !w.transferFem(ctx,false) ||
       !IO<size>::transfer(ctx,*w.buffer,data,false)) return false;
    const auto pose=w.ball->getGlobalPose();
    if(!pose.isValid() || !w.ball->getLinearVelocity().isFinite() || !w.ball->getAngularVelocity().isFinite()) return false;
    for(const auto& p:w.tet) if(!p.isFinite()) return false;
    for(const auto& p:w.sheet) if(!p.isFinite()) return false;
    for(PxU32 i=0;i<w.n;++i)
        if((i<w.side || i>=w.n-w.side) && (w.sheet[i]-w.sheet[i+2*w.n]).getXYZ().magnitude()>1.e-5f) return false;
    const auto edge=[&](int i){ return (w.tet[i]-w.tet[0]).getXYZ(); };
    const float jacobian=edge(1).dot(edge(2).cross(edge(3)));
    double y=0;
    float peak=0,minY=PX_MAX_F32;
    for(PxU32 i=0;i<size;++i)
    {
        if(!data.position[i].isFinite() || !data.velocity[i].isFinite() ||
           data.position[i].w!=1 || data.phase[i]!=phase) return false;
        y+=data.position[i].y;
        minY=PxMin(minY,data.position[i].y);
        peak=PxMax(peak,data.velocity[i].getXYZ().magnitude());
    }
    std::printf("STATE particles=%u particleContacts=%u surfaceContacts=%u volumeContacts=%u "
                "ballY=%.9g sheetY=%.9g tetY=%.9g ratio=%.9g meanY=%.9g minY=%.9g vmax=%.9g\n",
                size,usage.particleContacts,usage.deformableSurfaceContacts,usage.deformableVolumeContacts,
                pose.p.y,w.sheet[w.n/2].y,w.tet[2].y,jacobian,y/size,minY,peak);
    return PxIsFinite(peak) && PxIsFinite(jacobian) && jacobian>0 && minY>=0;
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || std::strcmp(o.scene,"mixed") ||
       (o.count!=256 && o.count!=1024 && o.count!=2048)) return 2;
    PxDefaultAllocator alloc;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=ctx!=nullptr;
    if(ok) regressionDevice::report(*ctx);
    if(ok && (o.diag || o.check)) PxSetVulkanComputeStatisticsEnabled(*ctx,true);
#endif
    const auto run=o.count==256?mixed<256>:o.count==1024?mixed<1024>:mixed<2048>;
    ok=ok && sdk && cpu && run(*sdk,*ctx,*cpu,o);
#ifndef TEST_CUDA
    if(ctx && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*ctx);
        PxSetVulkanComputeStatisticsEnabled(*ctx,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                   (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
