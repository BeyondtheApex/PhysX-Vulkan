// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif

namespace {
constexpr PxU32 count=4;
#include "InstalledClient/ParticleIO.h"

enum Option : PxU32
{
    Temporal=1,Fluid=2,Mix=4,SharedPhase=8,TwoSystems=16,Resize=32,ChangePhase=64,
    EditMaterial=128,ResizeOnly=256,Rebind=512,Separate=1024,Interleave=2048,
    Sparse=4096,DistinctGroups=8192,Mass=16384,Dense=32768,Adhesive=65536,
    Adjust=131072,Toggle=262144,Limit=524288,Off=1048576,NoCurl=2097152
};
struct Bank
{
#ifdef TEST_CUDA
    PxParticleBuffer* user=nullptr;
#else
    PxVulkanParticleBuffer* user=nullptr;
#endif
    Particles data;
};

struct Cloud
{
    PxPBDParticleSystem* actor=nullptr;
    Bank bank[3];
    PxU32 phase[3];
    bool init(PxPhysics& sdk,PxScene& scene,Context& ctx,PxPBDMaterial** materials,PxU32 id,PxU32 mode)
    {
#ifdef TEST_CUDA
        actor=sdk.createPBDParticleSystem(ctx);
#else
        actor=PxCreateVulkanPBDParticleSystem(sdk,ctx);
#endif
        if(!actor || !scene.addActor(*actor)) return false;
        actor->setSolverIterationCounts(id?6:4,id?2:1);
        actor->setContactOffset(.125f);
        actor->setRestOffset(.0625f);
        if(mode&Adjust)
        {
            actor->setParticleContactOffset(.134f);
            actor->setFluidRestOffset(.051f);
            actor->setSolidRestOffset(.089f);
        }
        if(mode&Off) actor->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        if(mode&Limit) actor->setMaxLinearVelocity(.25f);
        // Map the same phase groups to different SDK materials per system.
        for(PxU32 j=0;j<3;++j)
        {
            PxParticlePhaseFlags flags={};
            if(!(mode&DistinctGroups)) flags|=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
            if((mode&Fluid) || ((mode&Mix) && j!=1)) flags|=PxParticlePhaseFlag::eParticlePhaseFluid;
            phase[j]=actor->createPhase(materials[(j+id)%3],flags);
        }
        for(PxU32 j=0;j<3;++j)
        {
            Bank& b=bank[j];
#ifdef TEST_CUDA
            b.user=sdk.createParticleBuffer(count+1,&ctx);
#else
            b.user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
            if(!b.user) return false;
            for(PxU32 k=0;k<count;++k)
            {
                const PxU32 m=(mode&Interleave)?(k+j)%3:j;
                const float spacing=mode&Dense?.068f:.109375f;
                const float x=(mode&Separate)?j+float(k)*.25f:float(k)*spacing;
                const float z=(mode&Separate)?0:j*spacing;
                b.data.position[k]=PxVec4(x+id*.015625f,.015625f*((k+j)%2),z,(mode&Mass)?float(k)*.5f:1.f);
                b.data.velocity[k]=PxVec4((float(j)-1)*.125f,k*.03125f,-float(j)*.0625f,0);
                b.data.phase[k]=phase[mode&SharedPhase?0:m];
            }
            if(!transfer(ctx,*b.user,b.data,true)) return false;
            b.user->setNbActiveParticles((mode&Sparse) && j==1?0:count);
            b.user->raiseFlags(PxParticleBufferFlag::eALL);
            actor->addParticleBuffer(b.user);
        }
        return true;
    }
    bool change(Context& ctx,PxU32 mode,PxU32 f)
    {
        if((mode&Toggle) && (f==2 || f==4)) actor->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,f==2);
        if((mode&ChangePhase) && (f==1 || f==4))
        {
            auto& b=bank[1];
            for(PxU32 i=0;i<count;++i) b.data.phase[i]=phase[(i+f/2)%3];
            if(!transfer(ctx,*b.user,b.data,true)) return false;
            b.user->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
        }
        if((mode&Resize) && (f==2 || f==3 || f==5))
        {
            bank[0].user->setNbActiveParticles(f==2?2:f==3?0:count);
            // Compare explicit refresh of shifted slices with a change
            // of active count on just the first buffer in the diagnostic.
            if(!(mode&ResizeOnly))
                for(auto& b:bank) b.user->raiseFlags(PxParticleBufferFlag::eALL);
        }
        if(mode&Rebind)
        {
            if(f==2) actor->removeParticleBuffer(bank[0].user);
            if(f==3) actor->addParticleBuffer(bank[0].user);
        }
        return true;
    }
    bool traceFrame(Context& ctx,Trace& trace,PxU32 f)
    {
        const char* names[]={"first","middle","last"};
        for(PxU32 j=0;j<3;++j)
        {
            Bank& b=bank[j];
            if(!transfer(ctx,*b.user,b.data,false)) return false;
            // Include inactive tails and the public flattened offset.
            PxVec4 row[count*2+1];
            for(PxU32 i=0;i<count;++i)
            {
                row[2*i]=b.data.position[i];
                row[2*i+1]=b.data.velocity[i];
            }
            row[2*count]=PxVec4(float(b.user->getNbActiveParticles()),float(b.user->getFlatListStartIndex()),0,0);
            if(!trace.compare(row,count*2+1,f,names[j])) return false;
        }
        return true;
    }
    void release()
    {
        actor->release();
        for(auto& b:bank) b.user->release();
    }
};
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&Temporal?PxSolverType::eTGS:PxSolverType::ePGS;
    if(mode&Temporal) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0,-2,0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    PxPBDMaterial* materials[]={
        sdk.createPBDMaterial(.25f,.125f,0,.25f,.125f,.25f,.0625f,0,0,1,1),
        sdk.createPBDMaterial(.375f,.25f,0,.5f,0,0,.125f,0,0,.75f,.5f),
        sdk.createPBDMaterial(.125f,0,0,.125f,.25f,.125f,.25f,0,0,.875f,1.5f)
    };
    if(!scene || !materials[0] || !materials[1] || !materials[2]) return false;
    if(mode&Adhesive)
    {
        materials[0]->setAdhesion(.8f);
        materials[0]->setAdhesionRadiusScale(1.5f);
        materials[0]->setParticleAdhesionScale(.875f);
        materials[1]->setParticleFrictionScale(.625f);
        materials[2]->setParticleFrictionScale(.5f);
    }
    if(mode&NoCurl) for(auto* mat:materials) mat->setVorticityConfinement(0);
    Cloud systems[2];
    const PxU32 n=mode&TwoSystems?2:1;
    for(PxU32 i=0;i<n;++i) if(!systems[i].init(sdk,*scene,ctx,materials,i,mode)) return false;
    for(PxU32 f=0;f<8;++f)
    {
        if((mode&EditMaterial) && f==3)
        {
            materials[0]->setDamping(.5f);
            materials[1]->setGravityScale(.25f);
            materials[2]->setViscosity(.75f);
        }
        for(PxU32 i=0;i<n;++i) if(!systems[i].change(ctx,mode,f)) return false;
        PxU32 error=0;
        if(!scene->simulate(.015625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        for(PxU32 i=0;i<n;++i) if(!systems[i].traceFrame(ctx,trace,f)) return false;
    }
    for(PxU32 i=0;i<n;++i) systems[i].release();
    for(auto* m:materials) m->release();
    scene->release();
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={
#ifdef TEST_PARTICLE_PHASE_DIAGNOSTIC
        Separate|Resize,Separate|Resize|Temporal,
        Separate|Resize|ResizeOnly,Separate|Resize|ResizeOnly|Temporal,
        Fluid|Toggle,Fluid|Toggle|Temporal,Mix|Toggle,Mix|Toggle|Temporal
#else
        0,Temporal,Fluid,Fluid|Temporal,Mix,Mix|Temporal,SharedPhase|Fluid,SharedPhase|Temporal,
        DistinctGroups,DistinctGroups|Fluid,Interleave|Mix,Interleave|Fluid|Temporal,
        TwoSystems|Mix,TwoSystems|Mix|Temporal,TwoSystems|Fluid|Temporal|EditMaterial,
        TwoSystems|Mix|ChangePhase|EditMaterial,TwoSystems|Fluid|ChangePhase|Temporal,
        Resize,Resize|Mix|Temporal,Rebind,Rebind|Fluid|Temporal,Sparse|Mix,Sparse|Fluid|Temporal,
        Mass,Mass|Temporal,Mass|Mix,Mass|Mix|Temporal,Mass|Dense|Mix|Temporal,
        Mass|Adjust|Temporal,Adhesive,Adhesive|Mix|Temporal,Limit|Temporal,
        Off|Fluid,Off|Fluid|Temporal,Off|Mix,Off|Mix|Temporal,
        Off|Toggle|Mix,Off|Toggle|Fluid|Temporal,Toggle|Mix|NoCurl,Toggle|Fluid|NoCurl|Temporal
#endif
    };
    return sceneTraceMain(argc,argv,"Particle phases",modes,run);
}
