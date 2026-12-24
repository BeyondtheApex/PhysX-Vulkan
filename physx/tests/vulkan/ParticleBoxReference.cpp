// SPDX-License-Identifier: Apache-2.0
// Compile once against the pinned CUDA SDK and once against the Vulkan client API.
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDirectGPUAPI.h>
#include <string>
#endif
#include <PxPhysicsAPI.h>
#include <cstdio>

using namespace physx;
namespace {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"

enum class Filter : PxU32
{
    normal,detect,solve,empty,kill,triggerFlags,suppress,disableBeforeAdd,
    toggle,disableAfterAdd,disableAfterStep,enableAfterStep,none
};

static PxFilterFlags filterPairs(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,
                                 PxFilterData,PxPairFlags& flags,const void* data,PxU32)
{
    switch(*static_cast<const Filter*>(data))
    {
        case Filter::detect: flags=PxPairFlag::eDETECT_DISCRETE_CONTACT; break;
        case Filter::solve: flags=PxPairFlag::eSOLVE_CONTACT; break;
        case Filter::empty: flags=PxPairFlags(); break;
        case Filter::kill: return PxFilterFlag::eKILL;
        case Filter::triggerFlags: flags=PxPairFlag::eTRIGGER_DEFAULT; break;
        default: flags=PxPairFlag::eCONTACT_DEFAULT; break;
    }
    return PxFilterFlag::eCALLBACK;
}

struct Monitor final : PxSimulationFilterCallback
{
    Filter mode;
    const PxActor *wall=nullptr,*system=nullptr;
    const PxShape* shape=nullptr;
    PxU64 pair=0;
    PxU32 frame=0,found=0,lost=0;
    bool valid=true;
    explicit Monitor(Filter f):mode(f){}
    PxFilterFlags pairFound(PxU64 id,PxFilterObjectAttributes,PxFilterData d,const PxActor* a,const PxShape* s,
                            PxFilterObjectAttributes attr,PxFilterData e,const PxActor* b,const PxShape* t,PxPairFlags&) override
    {
        valid &= found==lost && a==wall && s==shape && b==system && !t && d.word0==111 && e.word0==222 &&
                 PxGetFilterObjectType(attr)==PxFilterObjectType::ePARTICLESYSTEM &&
                 frame==(found?4u:mode==Filter::enableAfterStep?2u:0u);
        pair=id;
        ++found;
        return mode==Filter::suppress?PxFilterFlags(PxFilterFlag::eNOTIFY|PxFilterFlag::eSUPPRESS):
            PxFilterFlags(PxFilterFlag::eNOTIFY);
    }
    void pairLost(PxU64 id,PxFilterObjectAttributes,PxFilterData d,PxFilterObjectAttributes,PxFilterData e,bool removed) override
    {
        valid &= id==pair && found==lost+1 && ((d.word0==111 && e.word0==222) || (d.word0==222 && e.word0==111));
        if(mode==Filter::toggle && !lost) valid &= frame==2 && removed;
        if(mode==Filter::disableAfterStep) valid &= frame==1 && removed;
        ++lost;
    }
    bool statusChange(PxU64&,PxPairFlags&,PxFilterFlags&) override {return false;}
    bool check() const
    {
        bool absent=mode==Filter::none || mode==Filter::kill || mode==Filter::disableAfterAdd;
#ifndef TEST_CUDA
        absent |= mode==Filter::disableBeforeAdd;
#endif
        return valid && lost==found && found==(absent?0u:mode==Filter::toggle?2u:1u);
    }
};

struct Trace
{
    FILE* file;
    float peak=0;
    template<size_t N> bool sample(const float (&values)[N],PxU32 frame)
    {
        for(float v:values) if(!PxIsFinite(v)) return false;
#ifdef TEST_CUDA
        PX_UNUSED(frame);
        return std::fwrite(values,sizeof(values),1,file)==1;
#else
        float ref[N];
        if(std::fread(ref,sizeof(ref),1,file)!=1) return false;
        for(PxU32 k=0;k<N;++k)
        {
            const float error=PxAbs(ref[k]-values[k]);
            if(!PxIsFinite(error) || error>1.e-5f)
            {
                std::printf("Particle scene frame %u channel %u got %.9g expected %.9g\n",frame,k,values[k],ref[k]);
                return false;
            }
            peak=PxMax(peak,error);
        }
        return true;
#endif
    }
};

// The first eight cases are axial. The remaining six exercise rotation,
// gravity and both TGS force schedules, with speculative CCD off and on.
enum class Lifecycle { regular, prescribed, reinsert };
enum class Motion { axial,spin,spinFrameForces };
static bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool dynamic,bool spec,Trace& trace,
                Motion mode=Motion::axial,Filter filter=Filter::none,Lifecycle life=Lifecycle::regular,
                PxGeometryType::Enum type=PxGeometryType::eBOX)
{
    const bool spin=mode!=Motion::axial;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    Monitor monitor(filter);
    desc.filterShader=PxDefaultSimulationFilterShader;
    if(filter!=Filter::none)
    {
        desc.filterShader=filterPairs;
        desc.filterShaderData=&filter;
        desc.filterShaderDataSize=sizeof(filter);
        desc.filterCallback=&monitor;
    }
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=spin?PxVec3(0,-1.f,.25f):PxVec3(0);
    if(tgs && mode!=Motion::spinFrameForces) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigidMaterial=sdk.createMaterial(.5f,.5f,0.f);
    auto* wall=dynamic?static_cast<PxRigidActor*>(sdk.createRigidDynamic(PxTransform(PxIdentity))):
        static_cast<PxRigidActor*>(sdk.createRigidStatic(PxTransform(PxIdentity)));
    auto create=[&]()->PxShape* {
        if(!rigidMaterial) return nullptr;
        switch(type)
        {
            case PxGeometryType::eSPHERE: return sdk.createShape(PxSphereGeometry(.5f),*rigidMaterial,true);
            case PxGeometryType::eCAPSULE: return sdk.createShape(PxCapsuleGeometry(.25f,.25f),*rigidMaterial,true);
            case PxGeometryType::ePLANE: return sdk.createShape(PxPlaneGeometry(),*rigidMaterial,true);
            case PxGeometryType::eBOX: return sdk.createShape(PxBoxGeometry(.5f,2.f,2.f),*rigidMaterial,true);
            default: return nullptr;
        }
    };
    auto* shape=create();
    if(shape && type==PxGeometryType::ePLANE) shape->setLocalPose(PxTransform(PxVec3(.5f,0,0)));
    const bool prescribed=life!=Lifecycle::regular;
    // Keep a second solver slot active while removing and reinserting the system.
    auto* other=life==Lifecycle::reinsert?sdk.createRigidDynamic(PxTransform(PxVec3(50,20,0))):nullptr;
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !wall || !shape || !wall->attachShape(*shape)) return false;
        if(life==Lifecycle::reinsert && (!other || !scene->addActor(*other))) return false;
        if(filter!=Filter::none)
        {
            monitor.shape=shape;
            monitor.wall=wall;
            monitor.system=system;
            shape->setSimulationFilterData(PxFilterData(111,0,0,0));
            system->setSimulationFilterData(PxFilterData(222,0,0,0));
        }
        if(dynamic)
        {
            auto* d=wall->is<PxRigidDynamic>();
            d->setMass(1.f);
            if(prescribed && spec) d->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
            d->setLinearDamping(0.f);
            d->setAngularDamping(0.f);
            if(spin)
            {
                d->setMassSpaceInertiaTensor(PxVec3(4.f,1.f,.25f));
                d->setLinearVelocity(PxVec3(.125f,.0625f,-.25f));
                d->setAngularVelocity(PxVec3(.0625f,-.125f,.1875f));
            }
        }
        constexpr auto disabled=PxParticleFlag::eDISABLE_RIGID_COLLISION;
        if(filter==Filter::disableBeforeAdd) system->setParticleFlag(disabled,true);
        if(!scene->addActor(*wall) || !scene->addActor(*system)) return false;
        if(filter==Filter::disableAfterAdd) system->setParticleFlag(disabled,true);
        if(prescribed && dynamic && !spec) wall->is<PxRigidDynamic>()->putToSleep();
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
            if(prescribed && dynamic && spec && frame>=2)
                wall->is<PxRigidDynamic>()->setKinematicTarget(PxTransform(PxVec3(.015625f*(frame-1),0,0)));
            if(life==Lifecycle::reinsert && (frame==3 || frame==5))
            {
                scene->removeActor(*system);
                if(!scene->addActor(*system)) return false;
            }
            monitor.frame=frame;
            if(filter==Filter::toggle && (frame==2 || frame==4)) system->setParticleFlag(disabled,frame==2);
            if(filter==Filter::disableAfterStep && frame==1) system->setParticleFlag(disabled,true);
            if(filter==Filter::enableAfterStep && (frame==0 || frame==2)) system->setParticleFlag(disabled,frame==0);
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
                if(!trace.sample(full,frame)) return false;
                continue;
            }
            float sample[]={data.position[0].x,data.velocity[0].x,wall->getGlobalPose().p.x,
                dynamic?wall->is<PxRigidDynamic>()->getLinearVelocity().x:0.f};
            if(!trace.sample(sample,frame)) return false;
            if(!data.position[0].isFinite() || !data.velocity[0].isFinite()) return false;
        }
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(shape) shape->release();
    if(wall) wall->release();
    if(other) other->release();
    if(rigidMaterial) rigidMaterial->release();
    if(scene) scene->release();
    return ok && monitor.check();
}

static bool primitive(PxPhysics& physics,Context& context,PxCpuDispatcher& cpu,Trace& trace,PxGeometryType::Enum type)
{
    for(int i=0;i<8;++i)
    {
        if(type==PxGeometryType::ePLANE && (i&2)) continue;
        if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                Filter::none,Lifecycle::regular,type)) return false;
    }
    if(type==PxGeometryType::ePLANE) return true;
    for(int i=0;i<6;++i)
        if(!run(physics,context,cpu,i%3!=0,true,i>=3,trace,i%3==2?Motion::spinFrameForces:Motion::spin,
                Filter::none,Lifecycle::regular,type)) return false;
    return true;
}

static bool suite(PxPhysics& physics,Context& context,PxCpuDispatcher& cpu,Trace& trace,bool filters)
{
    constexpr char box[]="PhysX-4f5f4773/Box/2",pairs[]="PhysX-4f5f4773/PairFlags/4";
    const char* tag=filters?pairs:box;
    const size_t bytes=filters?sizeof(pairs):sizeof(box);
#ifdef TEST_CUDA
    if(std::fwrite(tag,bytes,1,trace.file)!=1) return false;
#else
    char header[sizeof(pairs)];
    if(std::fread(header,bytes,1,trace.file)!=1 || std::memcmp(header,tag,bytes)) return false;
#endif
    if(filters)
    {
        for(PxU32 mode=0;mode<PxU32(Filter::none);++mode)
        {
#ifndef TEST_CUDA
            // CUDA 5.9.1 still collides when disabled before insertion. Verify
            // its recorded behavior, then require both orders to disable on Vulkan.
            if(Filter(mode)==Filter::disableBeforeAdd)
            {
                float before[4*8*4],normal[4*8*4];
                if(std::fread(before,sizeof(before),1,trace.file)!=1 ||
                   std::fseek(trace.file,long(bytes),SEEK_SET) ||
                   std::fread(normal,sizeof(normal),1,trace.file)!=1 ||
                   std::memcmp(before,normal,sizeof(normal)) ||
                   std::fseek(trace.file,long(bytes+PxU32(Filter::disableAfterAdd)*sizeof(before)),SEEK_SET)) return false;
            }
#endif
            for(int i=0;i<4;++i)
                if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,false,trace,Motion::axial,Filter(mode)))
                {
                    std::printf("Particle filter mode %u config %d failed\n",mode,i);
                    return false;
                }
#ifndef TEST_CUDA
            if(Filter(mode)==Filter::disableBeforeAdd &&
               std::fseek(trace.file,long(bytes+(mode+1)*4*8*4*sizeof(float)),SEEK_SET)) return false;
#endif
        }
#ifndef TEST_CUDA
        const long start=std::ftell(trace.file);
        if(start<0) return false;
#endif
        for(int i=0;i<8;++i)
            if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                    Filter::none,Lifecycle::prescribed)) return false;
#ifndef TEST_CUDA
        // Lifecycle invariant against uninterrupted trajectories. Upstream
        // returns CUDA error 700 on this device when reinserting mid-run.
        if(std::fseek(trace.file,start,SEEK_SET)) return false;
        for(int i=0;i<8;++i)
            if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                    Filter::none,Lifecycle::reinsert)) return false;
        std::puts("Particle lifecycle: 64 CUDA frames, 64 reinsert continuity checks");
        std::printf("Particle filters: 352 CUDA frames, 32 disable-before-add checks, max %.9g\n",trace.peak);
        trace.peak=0;
#endif
        if(!primitive(physics,context,cpu,trace,PxGeometryType::eSPHERE) ||
           !primitive(physics,context,cpu,trace,PxGeometryType::eCAPSULE) ||
           !primitive(physics,context,cpu,trace,PxGeometryType::ePLANE)) return false;
    }
    else if(!primitive(physics,context,cpu,trace,PxGeometryType::eBOX)) return false;
#ifndef TEST_CUDA
    if(std::fgetc(trace.file)!=EOF || std::ferror(trace.file)) return false;
    if(filters) std::printf("Particle public primitives: 256 CUDA frames, max %.9g\n",trace.peak);
    else std::printf("Particle public scene: 112 CUDA frames, max %.9g\n",trace.peak);
#endif
    return true;
}

bool compareScenes(PxPhysics& physics,Context& context,const char* box,const char* pairs)
{
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    if(!cpu) return false;
#ifdef TEST_CUDA
    constexpr auto mode="wb";
#else
    constexpr auto mode="rb";
#endif
    bool ok=true;
    for(int i=0;i<2 && ok;++i)
    {
        Trace trace={};
        if(fopen_s(&trace.file,i?pairs:box,mode)!=0) {ok=false; break;}
        ok=suite(physics,context,*cpu,trace,i!=0);
        if(std::fclose(trace.file)!=0) ok=false;
    }
    cpu->release();
    return ok;
}
}

#ifdef TEST_CUDA
int main(int argc,char** argv)
{
    if(argc!=3) return 1;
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
    const bool ok=physics && context && compareScenes(*physics,*context,argv[1],argv[2]);
    if(ok) std::puts("Particle box CUDA: 112 public scene frames and 704 filter/lifecycle/primitive frames");
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}

#else
bool particlePublicScenes(PxPhysics& physics,PxVulkanContext& context,const char* path)
{
    const std::string file(path),folder=file.substr(0,file.find_last_of("/\\")+1);
    return compareScenes(physics,context,(folder+"particle-box-v2.ref").c_str(),
                         (folder+"particle-pair-modes-v4.ref").c_str());
}
#endif
