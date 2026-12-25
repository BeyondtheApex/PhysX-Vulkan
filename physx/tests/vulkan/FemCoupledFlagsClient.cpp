// SPDX-License-Identifier: Apache-2.0
#include "FemPairFlagsCases.h"
#ifndef TEST_CUDA
#include "PxVulkanParticleBuffer.h"
#endif

namespace {
namespace single {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"
}

struct Body
{
    World w;
    Snapshot s;
    PxDeformableSurface* cloth=nullptr;
    ~Body() { PX_RELEASE(cloth); }
    bool init(PxPhysics& sdk,Context& gpu,PxScene& scene,bool fabric,PxVec3 d)
    {
        if(fabric)
        {
#ifdef TEST_CUDA
            cloth=sdk.createDeformableSurface(gpu);
#else
            cloth=PxCreateVulkanDeformableSurface(sdk,gpu);
#endif
            if(!cloth || !setupPinnedSurface(sdk,*cloth,scene,0,s.volume,6)) return false;
            for(PxU32 i=0;i<3;i++) s.volume[i]+=PxVec4(d,0);
        }
        else
        {
#ifdef TEST_CUDA
            w.volume=sdk.createDeformableVolume(gpu);
#else
            w.volume=PxCreateVulkanDeformableVolume(sdk,gpu);
#endif
            // The scene outlives both bodies. Lend it to makeVolume only.
            w.scene=&scene;
            const bool ok=w.volume && makeVolume(sdk,w,s,.25f);
            w.scene=nullptr;
            if(!ok) return false;
            w.shape->setContactOffset(.0625f);
            w.shape->setRestOffset(.015625f);
            for(PxU32 i=0;i<4;i++) s.volume[i]=s.volume[i+8]=s.volume[i]+PxVec4(d,0);
        }
        return transferFem(gpu,w,cloth,s,true);
    }
    bool sample(Context& gpu,PxU32 frame,Trace& trace)
    {
        return transferFem(gpu,w,cloth,s,false) &&
               trace.compare(s.volume,cloth?9:16,frame,cloth?"surface":"volume");
    }
};
struct Point
{
    PxPBDParticleSystem* system=nullptr;
    PxPBDMaterial* material=nullptr;
#ifdef TEST_CUDA
    PxParticleBuffer* buffer=nullptr;
#else
    PxVulkanParticleBuffer* buffer=nullptr;
#endif
    single::Particles data={};
    ~Point() { PX_RELEASE(system); PX_RELEASE(buffer); PX_RELEASE(material); }
    bool init(PxPhysics& sdk,Context& gpu,PxScene& scene,bool fabric)
    {
#ifdef TEST_CUDA
        system=sdk.createPBDParticleSystem(gpu);
        buffer=sdk.createParticleBuffer(2,&gpu);
#else
        system=PxCreateVulkanPBDParticleSystem(sdk,gpu);
        buffer=PxCreateVulkanParticleBuffer(sdk,2,gpu);
#endif
        material=sdk.createPBDMaterial(.125f,0,0,0,0,0,0,0,0);
        if(!system || !buffer || !material || !scene.addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        data.phase[0]=system->createPhase(material,{});
        data.position[0]=PxVec4(.25f,.25f,fabric?-.08203125f:-.015625f,1);
        data.velocity[0]=PxVec4(0,0,.25f,0);
        if(!single::transfer(gpu,*buffer,data,true)) return false;
        buffer->setNbActiveParticles(1);
        buffer->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(buffer);
        return true;
    }
    bool sample(Context& gpu,PxU32 frame,Trace& trace)
    {
#ifdef TEST_CUDA
        // fetchResults may return before the particle stream is complete.
        // The Vulkan download below already waits for its submission.
        system->getScene()->fetchResultsParticleSystem();
#endif
        return single::transfer(gpu,*buffer,data,false) &&
               trace.compare(data.position,1,frame,"particle position") &&
               trace.compare(data.velocity,1,frame,"particle velocity");
    }
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    // Volume-volume, surface-surface, volume-surface, volume-particle,
    // surface-particle. Each has a single penetrating vertex or particle.
    const PxU32 kind=mode%5,rule=mode/5%12;
    const bool fabric=kind==1 || kind==4;
    Events events;
    World owner;
    PxSceneDesc desc(sdk.getTolerancesScale());
    setupPinnedSurfaceScene(desc,mode/60,6);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=shader;
    desc.filterShaderData=&rule;
    desc.filterShaderDataSize=sizeof(rule);
    desc.simulationEventCallback=&events;
    desc.contactModifyCallback=&events;
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    owner.scene=sdk.createScene(desc);
#else
    owner.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    Body a,b;
    Point point;
    if(!owner.scene || !a.init(sdk,gpu,*owner.scene,fabric,PxVec3(0))) return false;
    if(kind<3)
    {
        const float z=kind==0?.49609375f:-.03125f;
        if(!b.init(sdk,gpu,*owner.scene,kind!=0,PxVec3(.25f,.25f,z))) return false;
    }
    else if(!point.init(sdk,gpu,*owner.scene,fabric)) return false;
    for(PxU32 frame=0;frame<3;frame++)
    {
        PxU32 status=0;
        if(!owner.scene->simulate(1.f/64.f) || !owner.scene->fetchResults(true,&status) || status ||
           !a.sample(gpu,frame,trace) || !(kind<3?b.sample(gpu,frame,trace):point.sample(gpu,frame,trace)))
            return false;
        const PxVec4 counts(float(events.reports.load()),float(events.touches.load()),
                            float(events.points.load()),float(events.changes.load()));
        if(!trace.compare(&counts,1,frame,"events")) return false;
        if(!frame)
        {
            const float dz=a.s.volume[0].z-a.s.volume[1].z;
            std::printf("Rule=%u kind=%u dz=%.9g\n",rule,kind,dz);
            if((dz!=0)!=(rule==0 || (rule>=3 && rule<=7))) return false;
        }
    }
    return true;
}
}
int main(int argc,char** argv)
{
    PxU32 modes[120];
    for(PxU32 i=0;i<120;i++) modes[i]=i;
    return sceneTraceMain(argc,argv,"FEM coupled flags",modes,run);
}
