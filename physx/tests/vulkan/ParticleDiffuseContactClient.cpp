// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#include <cstdlib>
#endif

namespace {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"

#ifndef TEST_CUDA
struct Warning : PxErrorCallback
{
    PxU32 count=0,ignored=0;
    void reportError(PxErrorCode::Enum code,const char* message,const char*,int) override
    {
        constexpr char prefix[]="Vulkan diffuse particle projection ignored ";
        if(code==PxErrorCode::eDEBUG_WARNING && !std::strncmp(message,prefix,sizeof(prefix)-1))
        {
            ignored+=PxU32(std::strtoul(message+sizeof(prefix)-1,nullptr,10));
            ++count;
        }
    }
};
#endif

bool addMesh(PxPhysics& sdk,PxRigidActor& floor,PxMaterial& solid,bool triangle)
{
    PxCookingParams cooking(sdk.getTolerancesScale());
    cooking.buildGPUData=true;
    if(triangle)
    {
        PxVec3 points[]={{-1,.265625f,-1},{-1,.265625f,2},{2,.265625f,-1}};
        PxU32 indices[]={0,1,2};
        PxTriangleMeshDesc mesh;
        mesh.points.data=points; mesh.points.count=3; mesh.points.stride=sizeof(PxVec3);
        mesh.triangles.data=indices; mesh.triangles.count=1; mesh.triangles.stride=3*sizeof(PxU32);
        auto* tri=PxCreateTriangleMesh(cooking,mesh,sdk.getPhysicsInsertionCallback());
        if(!tri) return false;
        auto* shape=PxRigidActorExt::createExclusiveShape(floor,PxTriangleMeshGeometry(tri),solid);
        tri->release();
        return shape!=nullptr;
    }
    else
    {
        PxVec3 points[8];
        for(PxU32 k=0;k<8;++k) points[k]=PxVec3((k&1)?1.f:-1.f,(k&2)?.265625f:-.265625f,(k&4)?1.f:-1.f);
        PxConvexMeshDesc hull;
        hull.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        hull.points.data=points; hull.points.count=8; hull.points.stride=sizeof(PxVec3);
        auto* mesh=PxCreateConvexMesh(cooking,hull,sdk.getPhysicsInsertionCallback());
        if(!mesh) return false;
        auto* shape=PxRigidActorExt::createExclusiveShape(floor,PxConvexMeshGeometry(mesh),solid);
        mesh->release();
        return shape!=nullptr;
    }
}

bool addField(PxPhysics& sdk,PxRigidActor& floor,PxMaterial& solid)
{
    PxHeightFieldSample samples[16]={};
    PxHeightFieldDesc desc;
    desc.nbRows=desc.nbColumns=4;
    desc.samples.data=samples;
    desc.samples.stride=sizeof(PxHeightFieldSample);
    auto* field=PxCreateHeightField(desc,sdk.getPhysicsInsertionCallback());
    if(!field) return false;
    const PxHeightFieldGeometry geometry(field,PxMeshGeometryFlags(),1,1,1);
    auto* shape=PxRigidActorExt::createExclusiveShape(floor,geometry,solid);
    field->release();
    if(shape) shape->setLocalPose(PxTransform(PxVec3(-1.25f,.265625f,-1.25f)));
    return shape!=nullptr;
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool tgs=mode>=100;
    const PxU32 variant=mode%100;
    // 20/21 put the hull first/last among twelve boxes. Its higher top
    // gives a different correction, so selecting twelve boxes will fail.
    // 30/31 use eleven boxes and a triangle at the exact contact limit.
    // In 40/41, twelve existing boxes precede a new hull for one frame.
    // On the following frame all pairs are old, so the hull comes first.
    // 50/51 compare static and kinematic heightfields. A static
    // triangle and static/kinematic boxes are the controls.
    // Dual contacts straddle y=4 where the binary32 step changes. The
    // source below the shapes keeps the aggregate AABB open
    // while the spray crosses the boundary of a single grid cell.
    const bool dual=variant>=60;
    const PxU32 pair=variant%10;
    const bool cell=variant>=70;
    const bool prior=variant==40 || variant==41;
    const bool single=variant>=50 && !dual;
    const bool field=variant==50 || variant==51;
    const bool triangle=variant==30 || variant==31 || variant==52 || (dual && pair>=2);
    const bool hull=variant==20 || variant==21 || variant==41 || (dual && pair<2);
    const PxU32 contacts=dual?2:single?1:prior?variant-40:triangle?12:hull?13:variant;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleAndDiffuseBuffer(count+1,8,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleAndDiffuseBuffer(sdk,count+1,8,ctx);
#endif
    auto* fluid=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* solid=sdk.createMaterial(0,0,0);
    const bool dynamic=single && (variant&1);
    PxRigidActor* floor=dynamic?static_cast<PxRigidActor*>(sdk.createRigidDynamic(PxTransform(PxIdentity))):
                                  sdk.createRigidStatic(PxTransform(PxIdentity));
    if(floor && dynamic) floor->is<PxRigidDynamic>()->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
    auto* old=prior?sdk.createRigidStatic(PxTransform(PxVec3(0,-.3125f,0))):nullptr;
    auto simulate=[&]() {
        if(!scene || !system || !user || !fluid || !solid || !floor || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        if(cell)
        {
            system->setSolidRestOffset(.03125f);
            system->setFluidRestOffset(.03125f);
            system->setParticleContactOffset(variant>=80?.0512f:.0507f);
            if(variant>=80) system->setGridSizeY(96);
        }
        Particles data;
        data.position[0]=PxVec4(0,dual?3.96f:0.f,0,1);
        data.velocity[0]=PxVec4(2,0,0,0);
        data.phase[0]=system->createPhase(fluid,PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseFluid)|PxParticlePhaseFlag::eParticlePhaseSelfCollide);
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        PxDiffuseParticleParams params;
        params.threshold=.001f;
        params.pressureWeight=0;
        params.divergenceWeight=0;
        params.kineticEnergyWeight=.01f;
        params.lifetime=dual?1.f:2.f;
        if(dual) params.collisionDecay=float(variant&1);
        user->setDiffuseParticleParams(params);
        user->setMaxActiveDiffuseParticles(8);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        if(prior)
        {
            if(!old) return false;
            for(PxU32 k=0;k<12;++k)
                if(!PxRigidActorExt::createExclusiveShape(*old,PxBoxGeometry(1,.25f,1),*solid)) return false;
            if(!scene->addActor(*old)) return false;
        }
        PxVec4 pos(PxZero),vel(PxZero);
        for(PxU32 frame=0;frame<(dual?10u:3u);++frame)
        {
            if(frame==1)
            {
                // Stop emission and move the source away. Only the spray
                // particle touches the shapes introduced on this frame.
                params.threshold=1e6f;
                user->setDiffuseParticleParams(params);
                user->raiseFlags(PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM);
                data.position[0].y=cell?2.5f:dual?5.f:1.f;
                if(!transfer(ctx,*user,data,true)) return false;
                user->raiseFlags(PxParticleBufferFlag::eUPDATE_POSITION);
                floor->setGlobalPose(PxTransform(pos.getXYZ()-PxVec3(0,.28125f,0)));
                for(PxU32 j=0;j<contacts;++j)
                {
                    if(field)
                    {
                        if(!addField(sdk,*floor,*solid)) return false;
                    }
                    else if((triangle || hull) && j==((variant&1)?contacts-1:0u))
                    {
                        if(!addMesh(sdk,*floor,*solid,triangle)) return false;
                    }
                    else if(!PxRigidActorExt::createExclusiveShape(*floor,PxBoxGeometry(1,dual?.2502f:.25f,1),*solid)) return false;
                }
                if(contacts && !scene->addActor(*floor)) return false;
            }
            PxU32 error=0;
            if(!scene->simulate(.125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            const PxU32 active=user->getNbActiveDiffuseParticles();
            if(active!=PxU32(!dual || frame<8)) return false;
            if(!active)
            {
                if(!transfer(ctx,*user,data,false)) return false;
                const PxVec4 records[]={data.position[0],data.velocity[0]};
                if(!trace.compare(records,2,frame,"expired")) return false;
                continue;
            }
#ifdef TEST_CUDA
            if(!transfer(ctx,*user,data,false)) return false;
            ctx.acquireContext();
            auto* driver=ctx.getCudaContext();
            const bool ok=!driver->memcpyDtoH(&pos,reinterpret_cast<CUdeviceptr>(user->getDiffusePositionLifeTime()),16) &&
                          !driver->memcpyDtoH(&vel,reinterpret_cast<CUdeviceptr>(user->getDiffuseVelocities()),16);
            ctx.releaseContext();
            if(!ok) return false;
#else
            if(!transfer(ctx,*user,data,false,1,&pos,&vel)) return false;
#endif
            if(prior && frame==1 && vel.y>=0.f) return false;
            if(dual && (pos.w!=1.f-.125f*frame || (frame==1 && vel.y<.6f))) return false;
            if(frame==1 && !prior && !dual)
            {
                const float expected=field?(dynamic?0.f:.375f):variant==52?.375f:
                                     (hull || triangle)?3.125f:.25f*float(PxMin(contacts,12u));
                if(std::abs(vel.y-expected)>1e-6f) return false;
            }
            const PxVec4 record[]={data.position[0],data.velocity[0],pos,vel};
            if(!trace.compare(record,4,frame,"diffuse")) return false;
        }
        return true;
    };
#ifdef TEST_CUDA
    const bool ok=simulate();
#else
    Warning warning;
    PxGetFoundation().registerErrorCallback(warning);
    bool ok=simulate();
    PxGetFoundation().deregisterErrorCallback(warning);
    const PxU32 excess=prior?contacts:contacts>12?contacts-12:0u;
    const PxU32 frames=excess?(prior?2u:1u):0u;
    if(warning.count!=frames || warning.ignored!=frames*excess) ok=false;
#endif
    if(system) system->release();
    if(user) user->release();
    if(floor) floor->release();
    if(old) old->release();
    if(fluid) fluid->release();
    if(solid) solid->release();
    if(scene) scene->release();
    return ok;
}
}
int main(int argc,char** argv)
{
#if defined(TEST_DIFFUSE_ORDER)
    const PxU32 modes[]={60,61,62,63,70,71,72,73,80,82,
                         160,161,162,163,170,171,172,173,180,182};
#elif defined(TEST_DIFFUSE_TERRAIN)
    const PxU32 modes[]={50,51,52,54,55,150,151,152,154,155};
#elif defined(TEST_DIFFUSE_PRIOR)
    const PxU32 modes[]={0,1,12,13,16,20,21,30,31,40,41,100,101,112,113,116,120,121,130,131,140,141};
#else
    const PxU32 modes[]={0,1,12,13,16,20,21,30,31,100,101,112,113,116,120,121,130,131};
#endif
    return sceneTraceMain(argc,argv,"Diffuse contacts",modes,run);
}
