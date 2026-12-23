// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstring>
static bool runDiffuse(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,FILE* trace,int mode)
{
    const bool dense=mode!=0;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleAndDiffuseBuffer(count+1,128,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleAndDiffuseBuffer(sdk,count+1,128,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);

    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setParticleFlag(PxParticleFlag::eFULL_DIFFUSE_ADVECTION,mode==2);
        PxParticlePhaseFlags flags=PxParticlePhaseFlag::eParticlePhaseFluid;
        if(!dense) flags|=PxParticlePhaseFlag::eParticlePhaseSelfCollide;
        const PxU32 phase=system->createPhase(material,flags);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            // Two groups of four and three groups of eight exercise the
            // foam and bubble thresholds. No self constraints in this mode.
            const PxU32 id=i<8?i/4:2+(i-8)/8;
            data.position[i]=dense?PxVec4(float(id)+.08f+.005f*(i%4),.08f,.08f+.01f*((i/4)%2),1)
                                  :PxVec4(.5f*(i%32),0,.5f*(i/32),1);
            data.velocity[i]=PxVec4(2,0,0,0);
            data.phase[i]=phase;
        }
        if(material->getFriction()!=.2f || sdk.getNbPBDMaterials()!=1 || !transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(32);
        PxDiffuseParticleParams params;
        params.threshold=.001f;
        params.pressureWeight=dense?1.f:0.f;
        if(dense)
        {
            params.airDrag=.4f;
            params.buoyancy=.75f;
            params.bubbleDrag=.375f;
        }
        params.divergenceWeight=0.f;
        params.kineticEnergyWeight=dense?0.f:.01f;
        params.lifetime=2.f;
        user->setDiffuseParticleParams(params);
        user->setMaxActiveDiffuseParticles(128);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        for(PxU32 frame=1;frame<=14;++frame)
        {
            if(frame==4)
            {
                params.threshold=1e6f;
                user->setDiffuseParticleParams(params);
                user->raiseFlags(PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM);
            }
            PxU32 error=0;
            if(!scene->simulate(dense?.03125f:.125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            const PxU32 live=user->getNbActiveDiffuseParticles();
            const PxU32 expected[]={32,64,96,96,96,96,96,96,96,89,76,59,47,37};
            const PxU32 target=dense?PxMin(96u,32*frame):expected[frame-1];
            if(live!=target)
            {
                std::printf("Diffuse frame %u count %u expected %u\n",frame,live,target);
                return false;
            }
            PxVec4 pos[128]={},vel[128]={};
#ifdef TEST_CUDA
            if(!transfer(ctx,*user,data,false)) return false;
            ctx.acquireContext();
            auto* driver=ctx.getCudaContext();
            const bool ok=!live || (!driver->memcpyDtoH(pos,reinterpret_cast<CUdeviceptr>(user->getDiffusePositionLifeTime()),16ull*live) &&
                             !driver->memcpyDtoH(vel,reinterpret_cast<CUdeviceptr>(user->getDiffuseVelocities()),16ull*live));
            ctx.releaseContext();
            if(!ok) return false;
#else
            if(!transfer(ctx,*user,data,false,live,pos,vel)) return false;
#endif
            for(PxU32 i=0;i<live;++i) if(!pos[i].isFinite() || !vel[i].isFinite()) return false;
            // Atomic GPU append gives no order guarantee. Keep position,
            // lifetime and velocity together, including duplicate records.
            struct Record { PxVec4 position,velocity; };
            static_assert(sizeof(Record)==32,"Diffuse trace layout");
            Record records[128];
            for(PxU32 i=0;i<live;++i) records[i]={pos[i],vel[i]};
            std::sort(records,records+live,[](const Record& a,const Record& b) {
                return std::memcmp(&a,&b,sizeof(a))<0;
            });
            if(trace && (std::fwrite(&live,4,1,trace)!=1 || std::fwrite(records,32,live,trace)!=live ||
               std::fwrite(data.position,16,32,trace)!=32 || std::fwrite(data.velocity,16,32,trace)!=32)) return false;
        }
        const char* name=dense?(mode==2?"full advection":"local advection"):"spray";
        std::printf("Diffuse %s %s: 14 frames, %u active records passed\n",name,tgs?"TGS":"PGS",dense?1248u:1076u);
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(scene) scene->release();
    return ok;
}
