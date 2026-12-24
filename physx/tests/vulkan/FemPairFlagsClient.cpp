// SPDX-License-Identifier: Apache-2.0
#include "FemPairFlagsCases.h"

namespace {
struct Other
{
    PxDeformableSurface* cloth=nullptr;
    PxRigidStatic* fixed=nullptr;
    ~Other() { PX_RELEASE(cloth); PX_RELEASE(fixed); }
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool fabric=(mode&1)!=0,dynamic=(mode&2)!=0;
    const PxU32 rule=(mode%48)>>2;
    Events events;
    World w;
    Other other;
    PxSceneDesc desc(sdk.getTolerancesScale());
    setupPinnedSurfaceScene(desc,mode/48,6);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=shader;
    desc.filterShaderData=&rule;
    desc.filterShaderDataSize=sizeof(rule);
    desc.simulationEventCallback=&events;
    desc.contactModifyCallback=&events;
#ifdef TEST_CUDA
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
    if(fabric) other.cloth=sdk.createDeformableSurface(gpu);
    else w.volume=sdk.createDeformableVolume(gpu);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
    if(fabric) other.cloth=PxCreateVulkanDeformableSurface(sdk,gpu);
    else w.volume=PxCreateVulkanDeformableVolume(sdk,gpu);
#endif
    Snapshot s;
    auto* cloth=other.cloth;
    if(!w.scene) return false;
    if(fabric)
    {
        if(!cloth || !setupPinnedSurface(sdk,*cloth,*w.scene,10,s.volume,6)) return false;
    }
    else if(!w.volume || !makeVolume(sdk,w,s,.25f)) return false;
    if(!transferFem(gpu,w,cloth,s,true)) return false;
    w.contact=sdk.createMaterial(.375f,.25f,0);
    const PxTransform pose(.25f,.25f,fabric?-.26953125f:-.2421875f);
    if(dynamic)
    {
        w.rigid=sdk.createRigidDynamic(pose);
        if(!w.rigid) return false;
        w.rigid->setMass(1.5f);
        w.rigid->setMassSpaceInertiaTensor(PxVec3(.25f,.3125f,.375f));
        w.rigid->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
    }
    else other.fixed=sdk.createRigidStatic(pose);
    PxRigidActor* rigid=dynamic?static_cast<PxRigidActor*>(w.rigid):other.fixed;
    if(!rigid || !w.contact || !PxRigidActorExt::createExclusiveShape(*rigid,PxSphereGeometry(.25f),*w.contact) ||
       !w.scene->addActor(*rigid)) return false;
    for(PxU32 frame=0;frame<3;frame++)
    {
        if(frame==2) rigid->setGlobalPose(PxTransform(0,0,-5));
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status || !transferFem(gpu,w,cloth,s,false)) return false;
        const auto poseNow=rigid->getGlobalPose();
        const PxVec4 values[]={
            PxVec4(poseNow.p,0),PxVec4(poseNow.q.x,poseNow.q.y,poseNow.q.z,poseNow.q.w),
            PxVec4(dynamic?w.rigid->getLinearVelocity():PxVec3(0),0),
            PxVec4(dynamic?w.rigid->getAngularVelocity():PxVec3(0),0),
            PxVec4(float(events.reports.load()),float(events.touches.load()),
                   float(events.points.load()),float(events.changes.load()))};
        if(!frame)
        {
            // Detection without eSOLVE_CONTACT still writes a FEM constraint.
            // Modification and sweep-only requests do not use that writer.
            const bool active=rule==0 || (rule>=3 && rule<=7);
            const float z=s.volume[fabric?3:4].z;
            std::printf("Rule=%u fabric=%d dynamic=%d vz=%.9g rigid=%.9g\n",
                        rule,int(fabric),int(dynamic),z,values[2].z);
            const bool moved=s.volume[0].z!=s.volume[1].z || s.volume[0].z!=s.volume[2].z;
            if(moved!=active || (dynamic && (poseNow.p.z<pose.p.z)!=active)) return false;
        }
        if(!trace.compare(s.volume,fabric?9:16,frame,"deformable") ||
           !trace.compare(values,5,frame,"rigid and events")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    PxU32 modes[96];
    for(PxU32 i=0;i<96;i++) modes[i]=i;
    return sceneTraceMain(argc,argv,"FEM pair flags",modes,run);
}
