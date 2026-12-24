// SPDX-License-Identifier: Apache-2.0
#include "DirectRigidTrace.h"

namespace {
#ifndef TEST_CUDA
PxVec4 observed[28][4];
#endif

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    Actors a;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=observe;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    a.mat=sdk.createMaterial(0,0,0);
    // Modes 20..27 preload the same final local pose at creation. Keep
    // those controls independent of the unmodified runtime-edit traces.
    const PxU32 test=mode/2;
    const bool close=(test>=4 && test<=7) || test>=11;
    const bool away=test==6 || test==12;
    const float x=close?5.f:1.f,y=close?.25f:0.f;
    a.rigid=sdk.createRigidDynamic(PxTransform(x,y,-2));
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!a.mat || !a.rigid || !w.scene || !w.tree) return false;
    auto sphere=[&](PxRigidActor& actor){return PxRigidActorExt::createExclusiveShape(actor,PxSphereGeometry(.125f),*a.mat);};
    for(PxU32 i=0;i<2;++i)
    {
        auto* o=a.obstacles[i]=sdk.createRigidStatic(PxTransform(5,.75f,i?2.f:-2.f));
        if(!o || !sphere(*o) || (!close && !w.scene->addActor(*o))) return false;
    }
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
    auto* root=w.tree->createLink(nullptr,PxTransform(x-1,y,2));
    auto* tip=root?w.tree->createLink(root,PxTransform(x,y,2)):nullptr;
    if(!tip) return false;
    auto* j=tip->getInboundJoint();
    j->setJointType(PxArticulationJointType::ePRISMATIC);
    j->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    j->setParentPose(PxTransform(1,0,0));
    auto* left=sphere(*a.rigid);
    auto* right=sphere(*tip);
    if(!left || !right) return false;
    auto edit=[&](float offset) {
        left->setLocalPose(PxTransform(0,offset,0));
        right->setLocalPose(PxTransform(0,offset,0));
    };
    if((test>=4 && test<=7) || test==10) edit(.28125f);
    if(test==11 || test==12) edit(.3125f);
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addActor(*a.rigid) || !w.scene->addArticulation(*w.tree) || !step()) return false;
    if(close) for(auto* obstacle:a.obstacles) if(!w.scene->addActor(*obstacle)) return false;
    Direct link(*w.scene,gpu),rigid(*w.scene,gpu);
    if(!link.init(w.tree->getGPUIndex()) || !rigid.init(a.rigid->getGPUIndex())) return false;
    visits=0;
    auto move=[&]() {
        Payload p={{0,0,0,1,away?1.f:5.f,.25f,-2}},q={{0,0,0,1,away?0.f:4.f,.25f,2}},out={};
        return body(rigid,p,0,true) && link.invoke(q,Write::eROOT_GLOBAL_POSE) && link.invoke(out,Op::eUPDATE_KINEMATIC);
    };
    if(test==0) edit(.28125f);
    if(test==4) edit(.3125f);
    if(!move()) return false;
    if(test==1 || test==2 || test==8) edit(.28125f);
    if(test==2 && !move()) return false;
    if(test==5 || test==6 || test==7) edit(.3125f);
    if(test==7) edit(0);
    if(test==8)
    {
        if(!w.scene->resetFiltering(*a.rigid) || !w.scene->resetFiltering(*tip)) return false;
    }
    if(test==9)
    {
        // Retire dirty IDs and attach new, already offset shapes to
        // existing bodies. No local-pose setter runs on the new actors.
        edit(.625f);
        auto replace=[&](PxRigidActor& actor,PxShape& old) {
            actor.detachShape(old);
            auto* fresh=sdk.createShape(PxSphereGeometry(.125f),*a.mat,true);
            if(!fresh) return false;
            fresh->setLocalPose(PxTransform(0,.28125f,0));
            const bool ok=actor.attachShape(*fresh);
            fresh->release();
            return ok;
        };
        if(!replace(*a.rigid,*left) || !replace(*tip,*right)) return false;
    }
    for(PxU32 frame=0;frame<4;++frame)
    {
        Payload p={},q={},v={},u={};
        if((frame && !step()) || !body(rigid,p,0,false) || !body(rigid,v,1,false) ||
           !link.invoke(q,Read::eLINK_GLOBAL_POSE) || !link.invoke(u,Read::eLINK_LINEAR_VELOCITY)) return false;
        const PxVec4 sample(p.data[5],v.data[1],q.data[12],u.data[4]);
        std::printf("mode=%u frame=%u rigid %.9g %.9g link %.9g %.9g\n",mode,frame,sample.x,sample.y,sample.z,sample.w);
        if(frame==1) std::printf("BPmode=%u visits=%u\n",mode,visits.load());
#ifndef TEST_CUDA
        observed[mode][frame]=sample;
#endif
        if(!trace.compare(&sample,1,frame,"motion")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27};
    const int result=sceneTraceMain(argc,argv,"Direct shape",modes,run);
#ifndef TEST_CUDA
    if(result==1) return result;
    // A runtime edit and the corresponding preloaded local transform
    // represent the same geometry. Check this independently of stock
    // compatibility. Keep the original exit status on success.
    const PxU32 controls[]={20,20,20,6,22,22,24,26,20,20};
    for(PxU32 i=0;i<20;++i)
    {
        const PxU32 j=controls[i/2]+i%2;
        if(std::memcmp(observed[i],observed[j],sizeof(observed[i])))
        {
            std::fprintf(stderr,"Local shape control mismatch modes %u and %u\n",i,j);
            return 1;
        }
    }
    std::puts("Direct shape preloaded controls matched all 20 edit and motion cases");
#endif
    return result;
}
