// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif
#include "SDFCook.h"

namespace {
#ifdef TEST_TERRAIN_STRESS
constexpr PxU32 count=4097;
#else
constexpr PxU32 count=97;
#endif
#include "InstalledClient/ParticleIO.h"
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return (a.word0|b.word0)&1u ? PxFilterFlags(PxFilterFlag::eSUPPRESS) : PxFilterFlags();
}
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool tgs=(mode&1)!=0,fast=(mode&2)!=0,rotated=(mode&4)!=0,toggle=(mode&8)!=0;
    // Bits 0..3 choose TGS, fast entry, rotation and filter transitions.
    // Bit 4 selects sparse SDF or heightfield. Bit 5 selects a prescribed body.
    const bool sparse=(mode&16)!=0,kinematic=(mode&32)!=0;
    const bool land=kinematic && sparse;
    // Cross a logical 32-lane boundary for each larger cloud.
    const PxU32 live=kinematic?2u:33u+32u*(mode>>6);
    if(live>count) return false;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0);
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
    auto* rigid=sdk.createMaterial(.5f,.5f,0);
    const PxQuat q=rotated?PxQuat(.31f,PxVec3(0,1,0)):PxQuat(PxIdentity);
    const PxTransform start(kinematic?PxVec3(0):PxVec3(.03125f,-.015625f,.0625f),q);
    const PxMeshScale scale(PxVec3(1.25f,.875f,.75f),PxQuat(.31f,PxVec3(0,1,0)));
    auto* body=sdk.createRigidDynamic(start);
    if(!rigid || !scene || !material || !body || !system || !user) return false;
    PxShape* shape=nullptr;
    PxHeightField* hf=nullptr;
    PxTriangleMesh* mesh=nullptr;
    if(kinematic)
    {
        body->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        if(land)
        {
            PxHeightFieldSample samples[25]={};
            PxHeightFieldDesc grid;
            grid.nbRows=grid.nbColumns=5;
            grid.samples.data=samples;
            grid.samples.stride=sizeof(samples[0]);
            for(unsigned i=0;i<25;i++) samples[i].height=PxI16(int(i%3)-1);
            hf=PxCreateHeightField(grid,sdk.getPhysicsInsertionCallback());
            if(!hf) return false;
            shape=sdk.createShape(PxHeightFieldGeometry(hf,{},.0625f,.5f,.5f),*rigid,true);
        }
        else
        {
            mesh=scenesdf::cook(0,false,sdk.getPhysicsInsertionCallback(),false);
            if(!mesh) return false;
            shape=sdk.createShape(PxTriangleMeshGeometry(mesh),*rigid,true);
        }
        if(!shape) return false;
        shape->setLocalPose(PxTransform(land?PxVec3(-1,0,-1):PxVec3(0,-.75f,0)));
    }
    else
    {
        // Only meshes cooked with an SDF support non-kinematic rigid dynamics.
        mesh=scenesdf::cook(sparse?1:0,true,sdk.getPhysicsInsertionCallback());
        if(!mesh) return false;
        body->setMass(1.f);
        body->setMassSpaceInertiaTensor(PxVec3(1.f));
        body->setLinearDamping(0.f);
        body->setAngularDamping(0.f);
        shape=sdk.createShape(PxTriangleMeshGeometry(mesh,scale),*rigid,true);
    }
    if(!shape || !body->attachShape(*shape) || !scene->addActor(*body) || !scene->addActor(*system)) return false;
    system->setSolverIterationCounts(4,1);
    system->setContactOffset(.125f);
    system->setRestOffset(.0625f);
    system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,true);
    const PxU32 phase=system->createPhase(material,{});
    Particles data={};
    for(PxU32 f=0;f<8;++f)
    {
        const bool blocked=toggle && (f&2)!=0;
        if(kinematic)
            body->setKinematicTarget(PxTransform(PxVec3(0,.015625f*f,0),PxQuat(.0625f*f,PxVec3(0,1,0))*q));
        if(!f || toggle)
        {
            if(toggle) shape->setSimulationFilterData(PxFilterData(blocked?1u:0u,0,0,0));
            if(toggle && !kinematic)
            {
                body->setGlobalPose(start);
                body->setLinearVelocity(PxVec3(0));
                body->setAngularVelocity(PxVec3(0));
            }
            for(PxU32 i=0;i<live;++i)
            {
                if(kinematic)
                {
                    const PxVec3 point(i?.3125f:-.1875f,(fast?.1875f:.03125f)+.015625f*f,i?-.125f:.25f);
                    data.position[i]=PxVec4(q.rotate(point),1);
                    data.velocity[i]=PxVec4(q.rotate(PxVec3(i?.125f:-.25f,fast?-9.f:-.25f,.03125f)),0);
                }
                else
                {
                    const PxVec3 v(fast?1.15625f:1.03125f,-.6875f+(i%11)*.1328125f,-.40625f+((i/11)%3)*.40625f);
                    const PxVec3 point(v.x+.23f*v.y-.125f*v.z+.097f,v.y+.16f*v.z-.043f,v.z+.133f);
                    data.position[i]=PxVec4(start.transform(scale.transform(point)),1);
                    data.velocity[i]=PxVec4(q.rotate(PxVec3(fast?-8.f:-.25f,i%2?.5f:-.75f,.25f)),0);
                }
                data.phase[i]=phase;
            }
            if(!transfer(ctx,*user,data,true)) return false;
            user->setNbActiveParticles(live);
            user->raiseFlags(PxParticleBufferFlag::eALL);
            if(!f) system->addParticleBuffer(user);
        }
        PxU32 error=0;
        if(!scene->simulate(.0625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        if(!transfer(ctx,*user,data,false)) return false;
        for(PxU32 i=0;i<live;++i)
        {
            const PxVec4 part[]={data.position[i],data.velocity[i]};
            if(!trace.compare(part,2,f*live+i,"particle")) return false;
        }
        if(!kinematic && (!f || toggle))
        {
            // A suppressed pair cannot impart angular velocity to a reset body.
            const bool impulse=body->getAngularVelocity().magnitudeSquared()>0.f;
            if(impulse==blocked) return false;
        }
        const auto pose=body->getGlobalPose();
        const PxVec4 row[]={PxVec4(pose.p,0),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                            PxVec4(body->getLinearVelocity(),0),PxVec4(body->getAngularVelocity(),0)};
        if(!trace.compare(row,4,f,"coupled")) return false;
    }
    system->release(); user->release(); material->release(); shape->release();
    body->release();
    if(mesh) mesh->release();
    if(hf) hf->release();
    rigid->release(); scene->release();
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_TERRAIN_STRESS
    // 129, 257 and 513 particles straddle workgroup and block boundaries.
    // Exercise the second level of rigid velocity reduction up to 4097.
    const PxU32 stress[]={
        192,193,194,195,196,197,198,199,448,449,450,451,452,453,454,455,
        960,961,962,963,964,965,966,967,1987,1990,4035,4038,8131,8134
    };
    return sceneTraceMain(argc,argv,"Particle terrain load",stress,run);
#else
    // Dynamic SDF, kinematic BV32 and heightfield, larger dynamic clouds.
    const PxU32 modes[]={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
        32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
        48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,
        64,65,66,67,68,69,70,71,128,129,130,131,132,133,134,135
    };
    return sceneTraceMain(argc,argv,"Particle terrain motion",modes,run);
#endif
}
