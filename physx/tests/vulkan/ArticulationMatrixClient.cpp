// SPDX-License-Identifier: Apache-2.0
#include "ArticulationDirect.h"

namespace {
bool commands(Direct& api,PxScene& scene,PxU32 mode,Trace& trace)
{
    for(PxU32 frame=0;frame<7;++frame)
    {
        if(frame==1)
        {
            Payload force={{2}},position={{.25f}},velocity={{.5f}};
            if(!api.invoke(force,Write::eJOINT_FORCE) || !api.invoke(position,Write::eJOINT_TARGET_POSITION) ||
               !api.invoke(velocity,Write::eJOINT_TARGET_VELOCITY)) return false;
        }
        if(frame==2 || frame==5 || frame==6)
        {
            if(!scene.simulate(1.f/64.f) || !scene.fetchResults(true)) return false;
        }
        if(frame==3)
        {
            Payload value={{.125f}};
            if(!api.invoke(value,mode&4?Write::eJOINT_POSITION:Write::eJOINT_VELOCITY)) return false;
        }
        if(frame==4)
        {
            Payload u={};
            if(!api.invoke(u,Op::eUPDATE_KINEMATIC)) return false;
        }
        auto read=[&](auto type,PxU32 floats,const char* label)
        {
            Payload p={};
            if(!api.invoke(p,type)) return false;
            PxVec4 v[16];
            std::memcpy(v,p.data,sizeof(v));
            return trace.compare(v,(floats+3)/4,frame,label);
        };
        if(!read(Read::eJOINT_TARGET_POSITION,1,"tp") || !read(Read::eJOINT_TARGET_VELOCITY,1,"tv") ||
           !read(Read::eJOINT_FORCE,1,"force") || !read(Read::eJOINT_POSITION,1,"pos") ||
           !read(Read::eLINK_INCOMING_JOINT_FORCE,12,"incoming") ||
           !read(Read::eROOT_GLOBAL_POSE,7,"root") || !read(Read::eLINK_GLOBAL_POSE,14,"links") ||
           !read(Read::eJOINT_VELOCITY,1,"jv") || !read(Read::eJOINT_ACCELERATION,1,"ja") ||
           !read(Read::eLINK_LINEAR_ACCELERATION,6,"la") ||
           !read(Read::eLINK_LINEAR_VELOCITY,6,"lin") ||
           !read(Read::eLINK_ANGULAR_VELOCITY,6,"ang")) return false;
    }
    return true;
}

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
    const bool drives=mode>=16;
    const bool sphere=!drives && (mode&8);
    joint->setJointType(mode&8?(drives?PxArticulationJointType::eREVOLUTE:PxArticulationJointType::eSPHERICAL):PxArticulationJointType::ePRISMATIC);
    joint->setMotion(mode&8?PxArticulationAxis::eSWING2:PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    if(sphere)
    {
        joint->setMotion(PxArticulationAxis::eTWIST,PxArticulationMotion::eFREE);
        joint->setMotion(PxArticulationAxis::eSWING1,PxArticulationMotion::eFREE);
    }
    joint->setParentPose(PxTransform(PxVec3(drives?1.f:.75f,0,0)));
    if(!drives) joint->setChildPose(PxTransform(PxVec3(-.25f,0,0)));
    if(drives)
    {
        const auto axis=mode&8?PxArticulationAxis::eSWING2:PxArticulationAxis::eY;
        joint->setDriveParams(axis,PxArticulationDrive(8,1,10));
    }
    else if(mode&4)
    {
        root->setCMassLocalPose(PxTransform(PxVec3(.125f,0,0),PxQuat(.5f,.5f,.5f,.5f)));
        tip->setCMassLocalPose(PxTransform(PxVec3(0,0,.25f),PxQuat(.5f,-.5f,.5f,.5f)));
    }
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!w.scene->addArticulation(*w.tree) || !step()) return false;
    if(drives)
    {
        Direct drive(*w.scene,gpu);
        return drive.init(w.tree->getGPUIndex()) && commands(drive,*w.scene,mode,trace);
    }
    DirectAPI<160> api(*w.scene,gpu);
    if(!api.init(w.tree->getGPUIndex())) return false;
    const PxU32 dofs=sphere?3:1, stride=dofs+6, cols=fixed?dofs:stride;
    for(PxU32 frame=0;frame<4;++frame)
    {
        if(frame==1)
        {
            DirectAPI<160>::Block pose={{.5f,.5f,.5f,.5f,.5f,.25f,-.125f}},q={{.25f,.125f,-.125f}},v={{1,.5f,.25f}},u={};
            if(!api.invoke(pose,Write::eROOT_GLOBAL_POSE) || !api.invoke(q,Write::eJOINT_POSITION) ||
                !api.invoke(v,Write::eJOINT_VELOCITY) || !api.invoke(u,Op::eUPDATE_KINEMATIC)) return false;
        }
        if(frame>=2 && !step()) return false;
        DirectAPI<160>::Block mass={},bias={},input={},jac={},com={},links={};
        auto check=[&](const float* data,PxU32 n,const char* label)
        {
            for(PxU32 i=0;i<n;i+=64)
            {
                const PxU32 count=PxMin(n-i,64u);
                PxVec4 v[16];
                std::memset(v,0,sizeof(v));
                std::memcpy(v,data+i,count*4);
                if(!trace.compare(v,(count+3)/4,frame,label)) return false;
            }
            return true;
        };
        if(!api.invoke(links,Read::eLINK_GLOBAL_POSE) || !check(links.data,14,"pose") ||
           !api.invoke(com,Op::eARTICULATION_COMS_ROOT_FRAME) || !check(com.data,3,"com") ||
           !api.invoke(jac,Op::eDENSE_JACOBIANS) || !check(jac.data,cols*(fixed?6u:12u),"jacobian") ||
           !api.invoke(mass,Op::eMASS_MATRICES) || !check(mass.data,cols*cols,"mass") ||
           !api.invoke(bias,Op::eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION) || !check(bias.data,cols,"bias")) return false;
        if(!fixed)
        {
            std::memcpy(input.data,mass.data,stride*stride*4);
            std::memcpy(input.data+stride*stride,bias.data,stride*4);
            if(!api.invoke(input,Op::eCENTROIDAL_MOMENTUM_MATRICES) ||
               !check(input.data+stride*stride+stride,6*stride+6,"centroidal")) return false;
        }
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31};
    return sceneTraceMain(argc,argv,"Articulation matrices and drives",modes,run);
}
