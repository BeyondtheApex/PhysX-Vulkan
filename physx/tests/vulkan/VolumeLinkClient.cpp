// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkShared.h"

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eSUPPRESS;
}

bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    if(!makeVolume(sdk,w,s,0.f)) return false;
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.tree) return false;
    w.tree->setSolverIterationCounts(4,1);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,(mode&32)!=0);
    const PxVec3 center(-.125f,-.125f,-.125f);
    w.root=w.tree->createLink(nullptr,PxTransform(center));
    w.child=w.root?w.tree->createLink(w.root,PxTransform(center+PxVec3(.5f,0,0))):nullptr;
    if(!w.child) return false;
    w.root->setMass(2.f);
    w.root->setMassSpaceInertiaTensor(PxVec3(.5f,.75f,1.f));
    w.child->setMass(1.f);
    w.child->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
    auto* joint=w.child->getInboundJoint();
    joint->setParentPose(PxTransform(PxVec3(.25f,0,0)));
    joint->setChildPose(PxTransform(PxVec3(-.25f,0,0)));
    joint->setJointType(PxArticulationJointType::eREVOLUTE);
    joint->setMotion(PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
    joint->setJointVelocity(PxArticulationAxis::eSWING2,.125f);
    if(!w.scene->addArticulation(*w.tree)) return false;
    if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3(0,.25f,0));
    if(mode&16)
    {
        w.rigid=sdk.createRigidDynamic(PxTransform(PxVec3(1,0,0)));
        if(!w.rigid) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.375f,.5f));
        w.rigid->setLinearVelocity(PxVec3(0,0,.125f));
        if(!w.scene->addActor(*w.rigid)) return false;
    }
    return true;
}

PxDeformableAttachment* attach(PxPhysics& sdk,World& w,PxRigidActor* actor,bool tetra,bool reverse,PxU32 vertex)
{
    const PxU32 a=reverse?1u:0u,b=1-a;
    const PxVec4 weights(.25f,.25f,.25f,.25f);
    const PxVec3 point=tetra?weights.getXYZ():vertex?PxVec3(1,0,0):PxVec3(PxZero);
    const PxVec4 local(actor->getGlobalPose().transformInv(point),0);
    PxDeformableAttachmentData d;
    d.actor[a]=w.volume;
    d.actor[b]=actor;
    d.type[a]=tetra?PxDeformableAttachmentTargetType::eTETRAHEDRON:PxDeformableAttachmentTargetType::eVERTEX;
    d.type[b]=PxDeformableAttachmentTargetType::eRIGID;
    d.indices[a]={&vertex,4,1};
    if(tetra) d.coords[a]={&weights,16,1};
    d.coords[b]={&local,16,1};
    return sdk.createDeformableAttachment(d);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.volume || !setup(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    auto* target=mode&4?w.child:w.root;
    if(mode&2)
    {
        w.anchor=attach(sdk,w,target,(mode&8)!=0,(mode&4)!=0,0);
        if(!w.anchor) return false;
        PxActor *x=nullptr,*y=nullptr;
        w.anchor->getActors(x,y);
        if((mode&4?y:x)!=w.volume || (mode&4?x:y)!=target) return false;
#ifdef TEST_VULKAN_REBIND
        // The live anchor must bind to the new island node and link ID.
        w.scene->removeArticulation(*w.tree);
        if(!w.scene->addArticulation(*w.tree)) return false;
        if(!(mode&32)) w.tree->setRootLinearVelocity(PxVec3(0,.25f,0));
#endif
    }
    if(w.rigid)
    {
        w.second=attach(sdk,w,w.rigid,false,false,1);
        if(!w.second) return false;
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==4 && w.anchor) w.anchor->updatePose(PxTransform(PxVec3(.0078125f,0,0)));
        if(frame==12) PX_RELEASE(w.anchor);
        if(!simulate(w,ctx,s,trace,frame,mode)) return false;
    }
#ifdef TEST_VULKAN_REBIND
    if(mode&2)
    {
        w.anchor=attach(sdk,w,target,(mode&8)!=0,(mode&4)!=0,0);
        if(!w.anchor) return false;
        PX_RELEASE(w.tree);
        PxActor *x=nullptr,*y=nullptr;
        w.anchor->getActors(x,y);
        if((mode&4?y:x)!=w.volume || (mode&4?x:y)!=nullptr) return false;
    }
#endif
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,30,31,46,47};
    return linkMain(argc,argv,"VolumeLink",modes,run);
}
