// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"

namespace {
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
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
    w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.scene || !w.tree) return false;
    const bool fixed=bool(mode&2);
    w.tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,fixed);
    auto* root=w.tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=root?w.tree->createLink(root,PxTransform(PxVec3(1,0,0))):nullptr;
    if(!tip) return false;
    for(auto* link:{root,tip})
    {
        link->setMass(2);
        link->setMassSpaceInertiaTensor(PxVec3(1,2,4));
        link->setLinearDamping(0);
        link->setAngularDamping(0);
    }
    auto* joint=tip->getInboundJoint();
    joint->setJointType(mode&8?PxArticulationJointType::eREVOLUTE:PxArticulationJointType::ePRISMATIC);
#ifdef TEST_ARTICULATION_JOINT_LIMIT
    constexpr auto rotation=PxArticulationAxis::eTWIST;
#else
    constexpr auto rotation=PxArticulationAxis::eSWING2;
#endif
    joint->setMotion(mode&8?rotation:PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(PxVec3(1,0,0)));
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addArticulation(*w.tree) || !step()) return false;
    Direct api(*w.scene,gpu);
    if(!api.init(w.tree->getGPUIndex())) return false;
    for(PxU32 frame=0;frame<5;++frame)
    {
#ifdef TEST_ARTICULATION_GRAVITY
        if(frame==1)
        {
            w.scene->setGravity(PxVec3(.25f,-3,1));
            if(mode&4) tip->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
        }
        if(frame==2) w.scene->setGravity(PxVec3(.5f,-4,2));
        if(frame==4)
        {
            w.scene->setGravity(PxVec3(0,-2,0));
            if(mode&4) tip->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,false);
        }
#elif defined(TEST_ARTICULATION_JOINT_LIMIT)
        // Test the active axis and the other axis in both directions.
        // Compensation also publishes link velocities on the device.
        if(frame==1)
        {
            const auto axis=mode&4?PxArticulationAxis::eTWIST:PxArticulationAxis::eY;
            joint->setMaxJointVelocity(axis,.25f);
            joint->setMaxJointVelocity(axis,.5f);
            Payload omega={{0,0,.25f}},v={{mode&16?-2.f:2.f}},update={};
            if((!fixed && !api.invoke(omega,Write::eROOT_ANGULAR_VELOCITY)) ||
               !api.invoke(v,Write::eJOINT_VELOCITY) || !api.invoke(update,Op::eUPDATE_KINEMATIC)) return false;
        }
#elif defined(TEST_ARTICULATION_JOINT_FRAME)
        // CPU frame edits become visible to Direct operations on upload.
        if(frame==1)
        {
            if(mode&4) joint->setParentPose(PxTransform(PxVec3(1,0,.25f),PxQuat(.5f,.5f,.5f,.5f)));
            else joint->setChildPose(PxTransform(PxVec3(0,.125f,0),PxQuat(.5f,.5f,.5f,.5f)));
        }
#elif defined(TEST_ARTICULATION_MASS_FRAME)
        // Bits 2 and 3 select the edited link and the joint type. The
        // final group changes both ends of a joint and edits one twice.
        if(frame==1)
        {
            auto* body=mode&4?root:tip;
            if((mode&48)==48)
            {
                body->setCMassLocalPose(PxTransform(0,.25f,0));
                (body==root?tip:root)->setCMassLocalPose(PxTransform(0,0,-.125f));
            }
            body->setCMassLocalPose(PxTransform(PxVec3(.125f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
        }
#else
        if(frame==1 && (mode&8))
        {
            tip->setMass(4);
            tip->setMassSpaceInertiaTensor(PxVec3(2));
            root->setMass(4);
            root->setMassSpaceInertiaTensor(PxVec3(2,8,1));
        }
        if(frame==1 && (mode&4))
        {
            tip->setMass(8);
            tip->setMassSpaceInertiaTensor(PxVec3(2,4,8));
        }
#endif
#if !defined(TEST_ARTICULATION_JOINT_LIMIT) && !defined(TEST_ARTICULATION_GRAVITY)
        if(frame==2)
        {
#if defined(TEST_ARTICULATION_MASS_FRAME) || defined(TEST_ARTICULATION_JOINT_FRAME)
            if(mode&16)
            {
                Payload pose={{.5f,.5f,.5f,.5f,1,0,0}};
                if(!api.invoke(pose,Write::eROOT_GLOBAL_POSE)) return false;
            }
            if(mode&32)
            {
                Payload dof={{.125f}};
                if(!api.invoke(dof,Write::eJOINT_POSITION)) return false;
            }
            Payload update={};
            if((mode&48) && !api.invoke(update,Op::eUPDATE_KINEMATIC)) return false;
#endif
            Payload f={{0,0,0,0,4,0}},t={{0,0,0,0,0,2}};
            if(!api.invoke(f,Write::eLINK_FORCE) || !api.invoke(t,Write::eLINK_TORQUE)) return false;
        }
#endif
        if(frame>=3 && !step()) return false;
        auto read=[&](auto type,PxU32 floats,const char* label)
        {
            Payload p={};
            if(!api.invoke(p,type)) return false;
            PxVec4 v[16];
            std::memcpy(v,p.data,sizeof(v));
            return trace.compare(v,(floats+3)/4,frame,label);
        };
#ifdef TEST_ARTICULATION_JOINT_LIMIT
        if(!read(Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION,fixed?1:7,"initial bias")) return false;
#endif
#if defined(TEST_ARTICULATION_MASS_FRAME) || defined(TEST_ARTICULATION_JOINT_FRAME) || defined(TEST_ARTICULATION_JOINT_LIMIT) || defined(TEST_ARTICULATION_GRAVITY)
        if(!read(Read::eROOT_GLOBAL_POSE,7,"root") || !read(Read::eLINK_GLOBAL_POSE,14,"links") ||
           !read(Read::eJOINT_ACCELERATION,1,"ja") || !read(Read::eLINK_LINEAR_ACCELERATION,6,"la")) return false;
#endif
        if(!read(Op::eMASS_MATRICES,fixed?1:49,"M") ||
           !read(Op::eGRAVITY_COMPENSATION,fixed?1:7,"g") ||
           !read(Op::eARTICULATION_COMS_WORLD_FRAME,3,"com") ||
           !read(Read::eJOINT_VELOCITY,1,"jv") ||
           !read(Read::eLINK_LINEAR_VELOCITY,6,"lin") ||
           !read(Read::eLINK_ANGULAR_VELOCITY,6,"ang") ||
           !read(Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION,fixed?1:7,"bias")) return false;
    }
#ifndef TEST_CUDA
    // Remove a tree with uncommitted mass edits. Before its first step
    // after reinsertion the same links must use their new SDK values.
    if(mode==4 || mode==5)
    {
        tip->setMass(16);
#ifdef TEST_ARTICULATION_MASS_FRAME
        tip->setCMassLocalPose(PxTransform(0,.25f,0));
#endif
        w.scene->removeArticulation(*w.tree);
        if(!w.scene->addArticulation(*w.tree)) return false;
        api.refresh(w.tree->getGPUIndex());
        tip->setMass(2);
        Payload p={};
#ifdef TEST_ARTICULATION_MASS_FRAME
        Payload before={};
        if(!api.invoke(before,Op::eARTICULATION_COMS_WORLD_FRAME)) return false;
        tip->setCMassLocalPose(PxTransform(0,1,0));
        if(!api.invoke(p,Op::eARTICULATION_COMS_WORLD_FRAME) || p.data[1]-before.data[1]<.35f) return false;
#endif
        if(!api.invoke(p,Op::eMASS_MATRICES) || p.data[0]!=4.f || !step()) return false;
        tip->setMass(8);
        if(!api.invoke(p,Op::eMASS_MATRICES) || p.data[0]!=4.f || !step() ||
           !api.invoke(p,Op::eMASS_MATRICES) || p.data[0]!=10.f) return false;
    }
#endif
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_ARTICULATION_GRAVITY
    const PxU32 modes[]={0,1,2,3,4,5,6,7};
    return sceneTraceMain(argc,argv,"Articulation gravity",modes,run);
#elif defined(TEST_ARTICULATION_JOINT_LIMIT)
    const PxU32 modes[]={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    return sceneTraceMain(argc,argv,"Articulation joint limits",modes,run);
#elif defined(TEST_ARTICULATION_JOINT_FRAME)
    const PxU32 modes[]={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47};
    return sceneTraceMain(argc,argv,"Articulation joint frames",modes,run);
#elif defined(TEST_ARTICULATION_MASS_FRAME)
    const PxU32 modes[]={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
        32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,
        48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63};
    return sceneTraceMain(argc,argv,"Articulation mass frames",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,12,13,14,15};
    return sceneTraceMain(argc,argv,"Articulation properties",modes,run);
#endif
}
