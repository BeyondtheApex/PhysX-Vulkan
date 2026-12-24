// SPDX-License-Identifier: Apache-2.0
// Reference frames from public APIs in the pinned CUDA SDK.
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <PxPhysicsAPI.h>
#include <cstdio>

using namespace physx;
constexpr PxU32 count=1;
struct Particles
{
    PxVec4 position[count],velocity[count];
    PxU32 phase[count];
};

using Context=PxCudaContextManager;
static bool transfer(Context& ctx,PxParticleBuffer& user,Particles& data,bool upload)
{
    ctx.acquireContext();
    auto copy=[&](void* dst,void* src,size_t size) {
        auto* driver=ctx.getCudaContext();
        const CUdeviceptr address=reinterpret_cast<CUdeviceptr>(dst);
        return !(upload?driver->memcpyHtoD(address,src,size):driver->memcpyDtoH(src,address,size));
    };
    const bool ok=copy(user.getPositionInvMasses(),data.position,sizeof(data.position)) &&
                  copy(user.getVelocities(),data.velocity,sizeof(data.velocity)) &&
                  copy(user.getPhases(),data.phase,sizeof(data.phase));
    ctx.releaseContext();
    return ok;
}

// The first eight cases are axial. The remaining six exercise rotation,
// gravity and both TGS force schedules, with speculative CCD off and on.
enum class Motion { axial,spin,spinFrameForces };
static bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool dynamic,bool spec,FILE* trace,Motion mode=Motion::axial)
{
    const bool spin=mode!=Motion::axial;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=spin?PxVec3(0,-1.f,.25f):PxVec3(0);
    if(tgs && mode!=Motion::spinFrameForces) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigidMaterial=sdk.createMaterial(.5f,.5f,0.f);
    auto* wall=dynamic?static_cast<PxRigidActor*>(sdk.createRigidDynamic(PxTransform(PxIdentity))):
        static_cast<PxRigidActor*>(sdk.createRigidStatic(PxTransform(PxIdentity)));
    if(!rigidMaterial || !wall) return false;
    auto* shape=sdk.createShape(PxBoxGeometry(.5f,2.f,2.f),*rigidMaterial,true);
    if(!shape || !wall->attachShape(*shape)) return false;
    shape->release();
    if(dynamic)
    {
        auto* d=wall->is<PxRigidDynamic>();
        d->setMass(1.f);
        d->setLinearDamping(0.f);
        d->setAngularDamping(0.f);
        if(spin)
        {
            d->setMassSpaceInertiaTensor(PxVec3(4.f,1.f,.25f));
            d->setLinearVelocity(PxVec3(.125f,.0625f,-.25f));
            d->setAngularVelocity(PxVec3(.0625f,-.125f,.1875f));
        }
    }
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !scene->addActor(*wall) || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,spec);
        Particles data={};
        data.phase[0]=system->createPhase(material,{});
        data.position[0]=PxVec4(.53125f,0,0,1);
        data.velocity[0]=PxVec4(-.25f,0,0,0);
        if(spin)
        {
            data.position[0]=PxVec4(.53125f,.25f,-.125f,1);
            data.velocity[0]=PxVec4(-.5f,.25f,-.375f,0);
        }
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(1);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        for(PxU32 frame=0;frame<8;++frame)
        {
            PxU32 err=0;
            if(!scene->simulate(.0625f) || !scene->fetchResults(true,&err) || err) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
            if(spin)
            {
                const auto& p=data.position[0];
                const auto& v=data.velocity[0];
                const auto pose=wall->getGlobalPose();
                const auto l=wall->is<PxRigidDynamic>()->getLinearVelocity();
                const auto a=wall->is<PxRigidDynamic>()->getAngularVelocity();
                const float full[]={p.x,p.y,p.z,v.x,v.y,v.z,pose.p.x,pose.p.y,pose.p.z,
                    pose.q.x,pose.q.y,pose.q.z,pose.q.w,l.x,l.y,l.z,a.x,a.y,a.z};
                for(float value:full) if(!PxIsFinite(value)) return false;
                if(std::fwrite(full,sizeof(full),1,trace)!=1) return false;
                continue;
            }
            float sample[]={data.position[0].x,data.velocity[0].x,wall->getGlobalPose().p.x,
                dynamic?wall->is<PxRigidDynamic>()->getLinearVelocity().x:0.f};
            for(float value:sample) if(!PxIsFinite(value)) return false;
            if(std::fwrite(sample,sizeof(sample),1,trace)!=1) return false;
            if(!data.position[0].isFinite() || !data.velocity[0].isFinite()) return false;
        }
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(wall) wall->release();
    if(rigidMaterial) rigidMaterial->release();
    if(scene) scene->release();
    return ok;
}

int main(int argc,char** argv)
{
    if(argc!=2) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } module;
    PxSetPhysXGpuLoadHook(&module);
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    bool ok=physics && context && cpu;
    FILE* trace=nullptr;
    if(fopen_s(&trace,argv[1],"wb")!=0) ok=false;
    constexpr char tag[]="PhysX-4f5f4773/Box/2";
    if(ok && std::fwrite(tag,1,sizeof(tag),trace)!=sizeof(tag)) ok=false;
    if(ok)
    {
        for(int i=0;i<8;++i)
            ok&=run(*physics,*context,*cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace);
        for(int i=0;i<6;++i)
            ok&=run(*physics,*context,*cpu,i%3!=0,true,i>=3,trace,i%3==2?Motion::spinFrameForces:Motion::spin);
    }
    if(trace && std::fclose(trace)!=0) ok=false;
    if(ok) std::puts("Particle box CUDA: 112 public scene frames");
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
