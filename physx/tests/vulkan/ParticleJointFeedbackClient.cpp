// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifdef TEST_PARTICLE_MODIFY
#include <atomic>
#endif
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif

namespace {
constexpr PxU32 count=2;
#include "InstalledClient/ParticleIO.h"
enum Option : PxU32
{
    Temporal=1,Child=2,FixedBase=4,TwoSystems=8,Reverse=16,
    Prism=32,Hinge=64,Ball=96,Direct=128,BothLinks=256,ThirdSystem=512,
    SixSteps=1024,TwoVel=2048,ThreeVel=4096,ContactLast=8192,Counter=16384,Isolated=32768
};

#ifdef TEST_PARTICLE_MODIFY
// Only particle pairs carry these flags. Keep the ordinary contact
// between the sphere and the root active in every control.
enum Policy : PxU32 { Normal,ModifyAll,SuppressAll,ModifyLinks,ModifySphere,NoCallback };
struct Monitor final : PxContactModifyCallback
{
    std::atomic<PxU32> changes{0};
    void onContactModify(PxContactModifyPair*,PxU32 n) override { changes+=n; }
};
PxFilterFlags selectPairs(PxFilterObjectAttributes a,PxFilterData,PxFilterObjectAttributes b,PxFilterData,
                          PxPairFlags& flags,const void* input,PxU32 bytes)
{
    using Type=PxFilterObjectType;
    const auto left=PxGetFilterObjectType(a),right=PxGetFilterObjectType(b);
    flags=PxPairFlag::eCONTACT_DEFAULT;
    if(bytes!=sizeof(PxU32)) return PxFilterFlag::eKILL;
    if(left!=Type::ePARTICLESYSTEM && right!=Type::ePARTICLESYSTEM) return PxFilterFlag::eDEFAULT;
    const auto target=left==Type::ePARTICLESYSTEM?right:left;
    const PxU32 policy=*static_cast<const PxU32*>(input);
    if(policy==SuppressAll) return PxFilterFlag::eSUPPRESS;
    if(policy==ModifyAll || policy==NoCallback || (policy==ModifyLinks && target==Type::eARTICULATION) ||
       (policy==ModifySphere && target==Type::eRIGID_DYNAMIC)) flags|=PxPairFlag::eMODIFY_CONTACTS;
    return PxFilterFlag::eDEFAULT;
}
#endif
struct Group
{
    PxPBDParticleSystem* system;
#ifdef TEST_CUDA
    PxParticleBuffer* user;
#else
    PxVulkanParticleBuffer* user;
#endif
    Particles data;
};
bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool tgs=mode&Temporal,child=mode&Child,fixed=mode&FixedBase;
    const bool dual=mode&TwoSystems,flip=mode&Reverse;
    const PxU32 motion=(mode>>5)&3;
    const bool impact=mode&Direct,swap=mode&BothLinks,more=mode&ThirdSystem;
    const float at=child?1.f:0.f;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
#ifdef TEST_PARTICLE_MODIFY
    const PxU32 policy=mode>>16;
    Monitor callbacks;
    desc.filterShader=selectPairs;
    desc.filterShaderData=&policy;
    desc.filterShaderDataSize=sizeof(policy);
    if(policy!=NoCallback) desc.contactModifyCallback=&callbacks;
#else
    desc.filterShader=PxDefaultSimulationFilterShader;
#endif
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    if(mode&ContactLast) desc.flags|=PxSceneFlag::eSOLVE_ARTICULATION_CONTACT_LAST;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigid=sdk.createMaterial(.5f,.5f,0);
    auto* tree=sdk.createArticulationReducedCoordinate();
    if(!tree || !rigid || !scene || !material) return false;
    auto sphere=[&](const PxVec3& center) -> PxRigidDynamic* {
        auto* body=sdk.createRigidDynamic(PxTransform(center));
        auto* shape=sdk.createShape(PxSphereGeometry(.25f),*rigid,true);
        if(!body || !shape || !body->attachShape(*shape) || !scene->addActor(*body)) return nullptr;
        body->setWakeCounter(5.f);
        body->setLinearDamping(0);
        body->setAngularDamping(0);
        shape->release();
        return body;
    };
    // The second rigid actor adds a contact with the other link of
    // the same tree. Particle feedback must reach that partition too.
    auto* extra=sphere(PxVec3(at,impact?.484375f:.5625f,0));
    auto* counter=mode&Counter?sphere(PxVec3(1.f-at,-.484375f,0)):nullptr;
    if(!extra || ((mode&Counter) && !counter)) return false;
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
    tree->setSolverIterationCounts(4,1);
    auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=tree->createLink(root,PxTransform(PxVec3(1,0,0)));
    if(!root || !tip) return false;
    for(auto* link:{root,tip})
    {
        link->setMass(1.f);
        link->setMassSpaceInertiaTensor(PxVec3(1.f));
        link->setLinearDamping(0.f);
        link->setAngularDamping(0.f);
        auto* shape=sdk.createShape(PxBoxGeometry(.25f,.25f,.25f),*rigid,true);
        if(!shape || !link->attachShape(*shape)) return false;
        shape->release();
    }
    auto* joint=tip->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.5f,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.5f,0,0)));
    using Type=PxArticulationJointType;
    joint->setJointType(!motion?Type::eFIX:motion==1?Type::ePRISMATIC:motion==2?Type::eREVOLUTE:Type::eSPHERICAL);
    if(motion) joint->setMotion(motion==1?PxArticulationAxis::eY:PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
    if(motion==3)
    {
        joint->setMotion(PxArticulationAxis::eSWING1,PxArticulationMotion::eFREE);
        joint->setMotion(PxArticulationAxis::eTWIST,PxArticulationMotion::eFREE);
    }
    if(!scene->addArticulation(*tree)) return false;
    auto* cache=tree->createCache();
    if(!cache) return false;
    Group groups[3]={};
    const PxU32 active=more?3u:dual?2u:1u;
    for(PxU32 k=0;k<active;++k)
    {
        const PxU32 i=flip?active-k-1:k;
        auto& g=groups[i];
#ifdef TEST_CUDA
        g.system=sdk.createPBDParticleSystem(ctx);
        g.user=sdk.createParticleBuffer(count+1,&ctx);
#else
        g.system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
        g.user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
        if(!g.system || !g.user || !scene->addActor(*g.system)) return false;
        // The distant system can still determine the iteration count for the island.
        const bool hold=i==(more?2u:0u);
        const PxU32 pos=(mode&SixSteps)&&hold?6:4;
        const PxU32 vel=(mode&TwoVel)&&hold?2:(mode&ThreeVel)&&hold?3:1;
        g.system->setSolverIterationCounts(pos,vel);
        g.system->setContactOffset(.125f);
        g.system->setRestOffset(.0625f);
        g.system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        g.system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,true);
        const PxU32 phase=g.system->createPhase(material,{});
        g.data.position[0]=PxVec4((swap && i==1?1.f-at:at)+(i?-.0625f:.0625f),.28125f,.03125f,1);
        g.data.velocity[0]=PxVec4(0,i?.25f:-.25f,0,0);
        g.data.position[1]=PxVec4(at+(i?.25f:-.25f),.546875f,0,1);
        g.data.velocity[1]=PxVec4(i?-.125f:.125f,0,0,0);
        g.data.phase[0]=g.data.phase[1]=phase;
        if(i==2 || (mode&Isolated)) g.data.position[0].z=g.data.position[1].z=9.f;
        if(!transfer(ctx,*g.user,g.data,true)) return false;
        g.user->setNbActiveParticles(count);
        g.user->raiseFlags(PxParticleBufferFlag::eALL);
        g.system->addParticleBuffer(g.user);
    }
    for(PxU32 f=0;f<8;++f)
    {
        PxU32 error=0;
        if(!scene->simulate(.0625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        for(PxU32 i=0;i<active;++i)
        {
            auto& g=groups[i];
            if(!transfer(ctx,*g.user,g.data,false)) return false;
            const PxVec4 row[]={g.data.position[0],g.data.velocity[0],g.data.position[1],g.data.velocity[1]};
            if(!trace.compare(row,4,f,"particles")) return false;
        }
        auto snapshot=[&](PxRigidBody& body,const char* label) {
            const auto pose=body.getGlobalPose();
            const auto q=pose.q;
            const PxVec4 row[]={PxVec4(pose.p,0),PxVec4(q.x,q.y,q.z,q.w),
                                PxVec4(body.getLinearVelocity(),0),PxVec4(body.getAngularVelocity(),0)};
            return trace.compare(row,4,f,label);
        };
        if(!snapshot(*extra,"dynamic") || !snapshot(*root,"root") || !snapshot(*tip,"child")) return false;
        if(counter && !snapshot(*counter,"counter")) return false;
#ifdef TEST_PARTICLE_MODIFY
        if(callbacks.changes.load()) return false;
#endif
        tree->copyInternalStateToCache(*cache,PxArticulationCacheFlag::eLINK_INCOMING_JOINT_FORCE);
        for(PxU32 i=0;i<2;++i)
        {
            const auto& w=cache->linkIncomingJointForce[i];
            const PxVec4 wrench[]={PxVec4(w.force,0),PxVec4(w.torque,0)};
            if(!trace.compare(wrench,2,f,"joint")) return false;
        }
    }
    for(PxU32 i=0;i<active;++i) { groups[i].system->release(); groups[i].user->release(); }
    if(counter) counter->release();
    cache->release(); tree->release(); extra->release(); material->release(); rigid->release(); scene->release();
    return true;
}
}
int main(int argc,char** argv)
{
    constexpr PxU32 both=TwoSystems|Direct;
    constexpr PxU32 tgs=both|Temporal;
    const PxU32 modes[]={
#ifdef TEST_PARTICLE_MODIFY
        both,tgs,both|(ModifyAll<<16),tgs|(ModifyAll<<16),both|(SuppressAll<<16),tgs|(SuppressAll<<16),
        both|(ModifyLinks<<16),tgs|(ModifyLinks<<16),both|(ModifySphere<<16),tgs|(ModifySphere<<16),
        both|(NoCallback<<16),tgs|(NoCallback<<16)
#elif defined(TEST_PARTICLE_JOINT_CHILD)
        // Isolate the CUDA 5.9.1 child impulse propagation issue.
        both|Child,both|Child|TwoVel,tgs|Child,tgs|Child|TwoVel,
        tgs|BothLinks|TwoVel,both|BothLinks|TwoVel,
        both|Child|ThreeVel|Counter,tgs|Child|ThreeVel|Counter,
        tgs|BothLinks|Counter|TwoVel,both|BothLinks|Counter|TwoVel
#else
        Temporal|Direct,Temporal|Direct|TwoVel,Temporal|Direct|SixSteps|TwoVel,
        tgs,tgs|TwoVel,tgs|SixSteps|TwoVel,tgs|ThreeVel,
        tgs|ThirdSystem|SixSteps|TwoVel,tgs|ThirdSystem|ThreeVel|Reverse,
        tgs|TwoVel|Reverse,tgs|TwoVel|Prism,tgs|TwoVel|Hinge,tgs|TwoVel|Ball,
        tgs|FixedBase|TwoVel,tgs|Isolated|TwoVel,Temporal|TwoSystems|TwoVel,
        tgs|ContactLast|TwoVel,tgs|ContactLast|ThreeVel|Counter,
        tgs|Counter|TwoVel,tgs|Counter|SixSteps|TwoVel,tgs|Counter|ThreeVel,
        both|TwoVel,both|SixSteps|TwoVel,both|ThreeVel,
        both|Counter|TwoVel,both|Counter|SixSteps|TwoVel,both|Counter|ThreeVel
#endif
    };
    return sceneTraceMain(argc,argv,"Joint particle response",modes,run);
}
