// SPDX-License-Identifier: Apache-2.0
#include "DirectRigidTrace.h"

namespace {
#ifndef TEST_CUDA
PxVec4 observed[668][3][2];
#endif

// Bit 0 selects TGS, bit 1 speculative CCD and bit 2 body sweep CCD.
// Scene sweep CCD is illegal with Direct (bit 3). Bit 4 seeds velocity
// before the first step, bit 5 tests angular inflation and bit 6 adds
// five extra shapes plus an independently moving prismatic link.
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    Actors a;
    const bool direct=(mode&8)!=0,seeded=(mode&16)!=0;
    const bool spin=(mode&32)!=0,tree=(mode&64)!=0;
    const bool edit=(mode&128)!=0,sleep=(mode&256)!=0,substeps=(mode&512)!=0;
    const bool transition=edit && !seeded && !tree;
    const float speedX=substeps?256.f:128.f;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    if(sleep) desc.flags.clear(PxSceneFlag::eDISABLE_SLEEPING);
    if(direct) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=observe;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
#endif
    if(direct)
    {
        desc.flags|=PxSceneFlag::eENABLE_CCD;
        if(desc.isValid()) return false;
        desc.flags.clear(PxSceneFlag::eENABLE_CCD);
    }
    if(!desc.isValid()) return false;
#ifdef TEST_CUDA
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    a.mat=sdk.createMaterial(0,0,0);
    a.rigid=sdk.createRigidDynamic(PxTransform(spin?-.5f:(seeded?-3.f:-1.f),0,0));
    auto* wall=a.obstacles[0]=sdk.createRigidStatic(PxTransform(PxIdentity));
    if(!w.scene || !a.mat || !a.rigid || !wall) return false;
    auto sphere=[&](PxRigidActor& obj){return PxRigidActorExt::createExclusiveShape(obj,PxSphereGeometry(.125f),*a.mat);};
    auto* shot=sphere(*a.rigid);
    if(!shot || !PxRigidActorExt::createExclusiveShape(*wall,PxBoxGeometry(.125f,12.f,3.f),*a.mat)) return false;
    if(spin)
    {
        a.rigid->setAngularDamping(0);
        a.rigid->setMaxAngularVelocity(256.f);
        shot->setLocalPose(PxTransform(0,.5f,0));
    }
    PxArticulationLink* tip=nullptr;
    if(tree)
    {
        // Fill one distance batch with both owner types and an uneven
        // number of elements. Only the shot and tip approach the wall.
        for(PxU32 i=0;i<5;++i)
        {
            auto* extra=sphere(*a.rigid);
            if(!extra) return false;
            extra->setLocalPose(PxTransform(0,-20.f-float(i),0));
        }
        w.tree=sdk.createArticulationReducedCoordinate();
        if(!w.tree) return false;
        w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
        auto* root=w.tree->createLink(nullptr,PxTransform(-1,8,-1));
        tip=root?w.tree->createLink(root,PxTransform(-1,8,0)):nullptr;
        if(!tip || !sphere(*tip)) return false;
        auto* joint=tip->getInboundJoint();
        joint->setJointType(PxArticulationJointType::ePRISMATIC);
        joint->setMotion(PxArticulationAxis::eX,PxArticulationMotion::eFREE);
        joint->setParentPose(PxTransform(0,0,1));
        if(mode&2) tip->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,true);
        if(!w.scene->addArticulation(*w.tree)) return false;
    }
    if(transition) a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
    if((mode&2) || (seeded && edit)) a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,true);
    if(mode&4) a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true);
    if(substeps) a.rigid->setSolverIterationCounts(8,2);
    if(seeded) a.rigid->setLinearVelocity(PxVec3(speedX,0,0));
    auto step=[&](){return w.scene->simulate(substeps?1.f/128.f:1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addActor(*a.rigid) || !step()) return false;
    if(transition)
    {
        // The first dynamic step receives just one velocity channel.
        // Exercise both linear-only and angular-only device ownership.
        a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,false);
        a.rigid->wakeUp();
    }
    if(sleep)
    {
        a.rigid->putToSleep();
        if(!step() || !a.rigid->isSleeping()) return false;
    }
    if(seeded && edit)
    {
        // Disable after the previous step inflated the contact distance.
        a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,false);
        if(mode&2) a.rigid->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,true);
    }
    if(tree && edit)
    {
        // The tip stays enabled while a different link changes its flag.
        auto& root=tip->getInboundJoint()->getParentArticulationLink();
        root.setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,true);
        root.setRigidBodyFlag(PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD,false);
    }
    if(sleep)
    {
        a.rigid->wakeUp();
        a.rigid->setLinearVelocity(PxVec3(speedX,0,0));
        if(a.rigid->isSleeping()) return false;
    }
    if(!w.scene->addActor(*wall)) return false;
    Direct rigid(*w.scene,gpu),link(*w.scene,gpu);
    if(direct && !rigid.init(a.rigid->getGPUIndex())) return false;
    if(!seeded)
    {
        if(direct)
        {
            Payload speed={{128,0,0}};
            if(spin) { speed.data[0]=0; speed.data[2]=-128; }
            if(!body(rigid,speed,spin?2:1,true)) return false;
            if(tree)
            {
                Payload q={{128}},out={};
                if(!link.init(w.tree->getGPUIndex()) || !link.invoke(q,Write::eJOINT_VELOCITY) ||
                   !link.invoke(out,Op::eUPDATE_KINEMATIC)) return false;
            }
        }
        else
        {
            if(spin) a.rigid->setAngularVelocity(PxVec3(0,0,-128));
            else a.rigid->setLinearVelocity(PxVec3(128,0,0));
            if(tree)
            {
                tip->getInboundJoint()->setJointVelocity(PxArticulationAxis::eX,128);
                w.tree->updateKinematic(PxArticulationKinematicFlag::eVELOCITY);
            }
        }
    }
    visits=0;
    for(PxU32 frame=0;frame<3;++frame)
    {
        if(frame && !step()) return false;
        PxVec4 sample(PxZero);
        if(direct)
        {
            Payload p={},v={};
            if(!body(rigid,p,0,false) || !body(rigid,v,1,false)) return false;
            sample=PxVec4(p.data[4],p.data[5],v.data[0],v.data[1]);
        }
        else
        {
            const auto p=a.rigid->getGlobalPose().p,v=a.rigid->getLinearVelocity();
            sample=PxVec4(p.x,p.y,v.x,v.y);
        }
        if(frame==1) std::printf("mode=%u x=%.9g vx=%.9g visits=%u\n",mode,sample.x,sample.z,visits.load());
        if(!trace.compare(&sample,1,frame,"motion")) return false;
#ifndef TEST_CUDA
        observed[mode][frame][0]=sample;
#endif
        if(tree)
        {
            if(direct)
            {
                Payload p={},v={};
                if(!link.invoke(p,Read::eLINK_GLOBAL_POSE) || !link.invoke(v,Read::eLINK_LINEAR_VELOCITY)) return false;
                sample=PxVec4(p.data[11],p.data[12],v.data[3],v.data[4]);
            }
            else
            {
                const auto p=tip->getGlobalPose().p,v=tip->getLinearVelocity();
                sample=PxVec4(p.x,p.y,v.x,v.y);
            }
            if(frame==1) std::printf("mode=%u link x=%.9g vx=%.9g\n",mode,sample.x,sample.z);
            if(!trace.compare(&sample,1,frame,"link")) return false;
#ifndef TEST_CUDA
            observed[mode][frame][1]=sample;
#endif
        }
    }
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_SPECULATIVE_LIFETIME
    // Bit 7 changes flags, bit 8 sleeps and wakes a non-Direct actor,
    // bit 9 halves the time step and raises the solver iteration count.
    const PxU32 modes[]={2,3,10,11,34,35,42,43,130,131,138,139,162,163,170,171,
                         16,17,18,19,24,25,26,27,66,67,74,75,
                         144,145,146,147,152,153,154,155,194,195,202,203,
                         272,273,274,275,400,401,402,403,
                         528,529,530,531,536,537,538,539,656,657,658,659,664,665,666,667};
    const int result=sceneTraceMain(argc,argv,"Speculative lifetime",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
                         32,33,34,35,38,39,40,41,42,43,46,47,64,65,66,67,72,73,74,75};
    const int result=sceneTraceMain(argc,argv,"Direct speculative CCD",modes,run);
#endif
#ifndef TEST_CUDA
    if(result==1) return result;
    for(PxU32 mode:modes)
        if((mode&8) && std::memcmp(observed[mode],observed[mode-8],sizeof(observed[mode])))
        {
            std::fprintf(stderr,"Speculative CCD controls differ between modes %u and %u\n",mode,mode-8);
            return 1;
        }
#ifdef TEST_SPECULATIVE_LIFETIME
    for(PxU32 mode:modes)
        if((mode&128) && std::memcmp(observed[mode],observed[mode-128],sizeof(observed[mode])))
        {
            std::fprintf(stderr,"Speculative lifecycle differs between modes %u and %u\n",mode,mode-128);
            return 1;
        }
    std::puts("Speculative CCD matched all 32 lifecycle controls");
#else
    std::puts("Speculative CCD matched all 26 ordinary GPU controls");
#endif
#endif
    return result;
}
