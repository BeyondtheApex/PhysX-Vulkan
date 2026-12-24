// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"
#include <PxArticulationTendonData.h>

namespace {
struct Extra
{
    PxArticulationReducedCoordinate* tree=nullptr;
    PxRigidStatic* obstacle=nullptr;
    PxMaterial* material=nullptr;
    ~Extra() { PX_RELEASE(obstacle); PX_RELEASE(tree); PX_RELEASE(material); }
};

bool insert(PxPhysics& sdk,PxScene& scene,PxArticulationReducedCoordinate*& tree,
            PxMaterial& material,float x,PxU32 count,bool fixed,bool cable)
{
    tree=sdk.createArticulationReducedCoordinate();
    if(!tree) return false;
    tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
    PxArticulationLink* root=nullptr;
    PxArticulationLink* parent=nullptr;
    for(PxU32 i=0;i<count;++i)
    {
        auto* l=tree->createLink(parent,PxTransform(PxVec3(x,float(i),0)));
        if(!l || !PxRigidActorExt::createExclusiveShape(*l,PxSphereGeometry(.125f),material)) return false;
        l->setMass(2);
        l->setMassSpaceInertiaTensor(PxVec3(1));
        l->setLinearDamping(0);
        l->setAngularDamping(0);
        if(i)
        {
            auto* j=l->getInboundJoint();
            j->setJointType(PxArticulationJointType::ePRISMATIC);
            j->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
            j->setParentPose(PxTransform(PxVec3(0,1,0)));
        }
        else root=l;
        parent=l;
    }
    if(cable)
    {
        auto* s=tree->createSpatialTendon();
        if(!s) return false;
        auto* a=s->createAttachment(nullptr,1,PxVec3(0),root);
        auto* b=a?s->createAttachment(a,1,PxVec3(0),parent):nullptr;
        if(!b) return false;
        b->setRestLength(1);
        b->setLimitParameters({.5f,1.5f});
    }
    return scene.addArticulation(*tree);
}

#ifndef TEST_CUDA
bool rejectPair(Direct& api,PxU32 subject,PxU32 bad,PxU32 expected)
{
    RegressionAllocation ids;
    PxU32 pair[]={subject,bad};
    if(!ids.init(PxGetVulkanDevice(api.ctx),sizeof(pair),true)) return false;
    std::memcpy(ids.mapped,pair,sizeof(pair));
    Payload input={{8,9,10,11}};
    std::memcpy(api.buf.mapped,&input,sizeof(input));
    PxU32 status=0;
    PxVulkanArticulationWrite r;
    r.indices=ids.buffer;
    r.indexBytes=sizeof(pair);
    r.data=api.buf.buffer;
    r.dataBytes=sizeof(input);
    r.type=Write::eJOINT_POSITION;
    r.count=2;
    r.completionStatus=&status;
    r.statusOffset=sizeof(input)-4;
    return !PxSetVulkanArticulationData(api.scene,api.ctx,r) && status==expected &&
           static_cast<PxU32*>(api.buf.mapped)[63]==expected;
}
#endif

bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    Extra e;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.gravity=PxVec3(0,-2,0);
#if defined(TEST_CUDA) || defined(TEST_DEVICE_MOTION)
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#endif
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
#ifdef TEST_DEVICE_MOTION
    PxArticulationGPUAPIMaxCounts limits;
    if(!w.scene || PxGetVulkanArticulationGPUAPIMaxCounts(*w.scene,limits)) return false;
#endif
    const bool fixed=bool(mode&2);
    e.material=sdk.createMaterial(.5f,.5f,0);
#ifdef TEST_ARTICULATION_RESIDENT_CONTACT
    // The tip starts clear of the obstacle. A Direct pose write moves it
    // into contact before the next broad phase, even without an explicit
    // update. A second write moves the tip past the obstacle.
    const bool cable=false,update=(mode&4)==0;
    e.obstacle=sdk.createRigidStatic(PxTransform(5,1.84375f,0));
    if(!e.obstacle || !e.material || !PxRigidActorExt::createExclusiveShape(*e.obstacle,PxSphereGeometry(.125f),*e.material) ||
       !w.scene || !w.scene->addActor(*e.obstacle)) return false;
#else
    const bool cable=bool(mode&4),update=true;
#endif
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene || !e.material ||
       !insert(sdk,*w.scene,e.tree,*e.material,-5,2,!fixed,cable) ||
       !insert(sdk,*w.scene,w.tree,*e.material,5,2,fixed,cable) || !step()) return false;
#ifdef TEST_DEVICE_MOTION
    if(!PxGetVulkanArticulationGPUAPIMaxCounts(*w.scene,limits)) return false;
    const auto counts=w.scene->getDirectGPUAPI().getArticulationGPUAPIMaxCounts();
    if(!limits.maxDofs || !limits.maxLinks || counts.maxDofs!=limits.maxDofs || counts.maxLinks!=limits.maxLinks ||
       counts.maxFixedTendons!=limits.maxFixedTendons || counts.maxFixedTendonJoints!=limits.maxFixedTendonJoints ||
       counts.maxSpatialTendons!=limits.maxSpatialTendons ||
       counts.maxSpatialTendonAttachments!=limits.maxSpatialTendonAttachments) return false;
#endif
    Direct api(*w.scene,gpu);
    const PxU32 id=w.tree->getGPUIndex();
    if(!api.init(id)) return false;
    for(PxU32 frame=0;frame<8;++frame)
    {
        if(frame==1 || frame==5)
        {
            Payload pos={{.125f}},vel={{.5f}},force={{.25f}},u={},v={{0,.125f,0}};
            PxTransform t(PxVec3(5,frame==1?.5f:1.f,0));
            Payload pose={};
            std::memcpy(&pose,&t,sizeof(t));
            if(!api.invoke(pos,Write::eJOINT_POSITION) || !api.invoke(vel,Write::eJOINT_VELOCITY) ||
               !api.invoke(force,Write::eJOINT_FORCE) || !api.invoke(pos,Write::eJOINT_TARGET_POSITION) ||
               !api.invoke(vel,Write::eJOINT_TARGET_VELOCITY) || !api.invoke(pose,Write::eROOT_GLOBAL_POSE) ||
               (!fixed && !api.invoke(v,Write::eROOT_LINEAR_VELOCITY)) ||
               (update && !api.invoke(u,Op::eUPDATE_KINEMATIC))) return false;
            if(cable)
            {
                PxGpuSpatialTendonData s={0,0,0,frame==1?.125f:.0625f};
                Payload p={};
                std::memcpy(&p,&s,sizeof(s));
                if(!api.invoke(p,Write::eSPATIAL_TENDON)) return false;
            }
        }
        // Removing a preceding articulation shifts the packed simulation records.
        // The surviving tree keeps its index while another owner reuses the slot.
#ifndef TEST_CUDA
        PxU32 removed=PX_MAX_U32;
#endif
        if(frame==2 || frame==5)
        {
#ifndef TEST_CUDA
            removed=e.tree->getGPUIndex();
#endif
            w.scene->removeArticulation(*e.tree);
            PX_RELEASE(e.tree);
        }
        if((frame==3 || frame==6) &&
           !insert(sdk,*w.scene,e.tree,*e.material,-7,frame==3?3:2,fixed,cable)) return false;
        if((frame>=2 && !step()) || id!=w.tree->getGPUIndex()) return false;
#ifndef TEST_CUDA
        if(!rejectPair(api,id,removed,1u<<24) || !rejectPair(api,id,id,1u<<25)) return false;
#endif
        auto read=[&](Read::Enum type,PxU32 floats,const char* label)
        {
            Payload p={};
            if(!api.invoke(p,type)) return false;
            PxVec4 a[4]={};
            std::memset(a,0,sizeof(a));
            std::memcpy(a,p.data,4*floats);
            return trace.compare(a,(floats+3)/4,frame,label);
        };
        if(!read(Read::eROOT_GLOBAL_POSE,7,"root") || !read(Read::eLINK_GLOBAL_POSE,14,"links") ||
           !read(Read::eJOINT_POSITION,1,"joint") || !read(Read::eJOINT_VELOCITY,1,"speed") ||
           !read(Read::eJOINT_FORCE,1,"force") || !read(Read::eJOINT_TARGET_POSITION,1,"target") ||
           !read(Read::eJOINT_TARGET_VELOCITY,1,"drive") || !read(Read::eLINK_LINEAR_VELOCITY,6,"linear") ||
           !read(Read::eLINK_LINEAR_ACCELERATION,6,"accel") || !read(Read::eLINK_INCOMING_JOINT_FORCE,12,"incoming") ||
           (cable && !read(Read::eSPATIAL_TENDON,4,"tendon"))) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7};
    return sceneTraceMain(argc,argv,"Articulation residence",modes,run);
}
