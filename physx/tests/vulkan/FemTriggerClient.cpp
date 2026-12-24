// SPDX-License-Identifier: Apache-2.0
#include "FemPairFlagsCases.h"

namespace {
// Keep a trigger and a separate rigid probe alive while the deformable
// actor moves. Only the surface has a supported Gu triangle overlap test.
struct Sensor final : PxSimulationEventCallback
{
    PxActor* trigger=nullptr;
    PxActor* target=nullptr;
    PxActor* deformable=nullptr;
    PxU32 found[2]={},lost[2]={};
    bool valid=true;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair*,PxU32) override { valid=false; }
    void onTrigger(PxTriggerPair* pairs,PxU32 count) override
    {
        for(PxU32 i=0;i<count;i++)
        {
            const auto& r=pairs[i];
            if(r.triggerActor!=trigger || !r.triggerShape || !r.otherShape || r.flags ||
               (r.otherActor!=target && r.otherActor!=deformable)) { valid=false; continue; }
            const PxU32 k=r.otherActor==target ? 0u : 1u;
            if(r.status==PxPairFlag::eNOTIFY_TOUCH_FOUND) ++found[k];
            else if(r.status==PxPairFlag::eNOTIFY_TOUCH_LOST) ++lost[k];
            else valid=false;
        }
    }
};
PxFilterFlags sense(PxFilterObjectAttributes a,PxFilterData,PxFilterObjectAttributes b,PxFilterData,
                    PxPairFlags& flags,const void* input,PxU32 bytes)
{
    if(bytes!=sizeof(PxU32) || !input || !(PxFilterObjectIsTrigger(a)||PxFilterObjectIsTrigger(b)))
        return PxFilterFlag::eKILL;
    const auto other=PxGetFilterObjectType(PxFilterObjectIsTrigger(a)?b:a);
    if((other==PxFilterObjectType::eDEFORMABLE_VOLUME || other==PxFilterObjectType::eDEFORMABLE_SURFACE) &&
       *static_cast<const PxU32*>(input)==1) return PxFilterFlag::eSUPPRESS;
    flags=PxPairFlag::eTRIGGER_DEFAULT;
    return PxFilterFlag::eDEFAULT;
}
struct Other
{
    PxDeformableSurface* cloth=nullptr;
    PxRigidStatic* fixed=nullptr;
    PxRigidDynamic* probe=nullptr;
    ~Other() { PX_RELEASE(probe); PX_RELEASE(cloth); PX_RELEASE(fixed); }
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const bool fabric=(mode&1)!=0,dynamic=(mode&2)!=0;
    const PxU32 rule=(mode>>2)%3;
    Sensor events;
    World w;
    Other other;
    PxSceneDesc desc(sdk.getTolerancesScale());
    setupPinnedSurfaceScene(desc,mode/12,6);
    desc.cpuDispatcher=&cpu;
    desc.filterShader=sense;
    desc.filterShaderData=&rule;
    desc.filterShaderDataSize=sizeof(rule);
    desc.simulationEventCallback=&events;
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
    const PxTransform pose(-3,0,0);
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
    other.probe=sdk.createRigidDynamic(pose);
    if(!rigid || !other.probe || !w.contact) return false;
    other.probe->setActorFlag(PxActorFlag::eDISABLE_GRAVITY,true);
    events.trigger=rigid;
    events.target=other.probe;
    events.deformable=fabric?static_cast<PxActor*>(cloth):w.volume;
    const PxShapeFlags flags=PxShapeFlag::eTRIGGER_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    if(!PxRigidActorExt::createExclusiveShape(*rigid,PxSphereGeometry(.25f),*w.contact,flags) ||
       !PxRigidActorExt::createExclusiveShape(*other.probe,PxSphereGeometry(.125f),*w.contact) ||
       !w.scene->addActor(*rigid) || !w.scene->addActor(*other.probe)) return false;
    for(PxU32 frame=0;frame<6;frame++)
    {
        if(frame==2) rigid->setGlobalPose(rule?PxTransform(.25f,.25f,0):PxTransform(-5,0,0));
        if(frame==4) rigid->setGlobalPose(pose);
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !transferFem(gpu,w,cloth,s,false) || !events.valid) return false;
        const PxVec4 values[]={
            PxVec4(rigid->getGlobalPose().p,0),PxVec4(other.probe->getGlobalPose().p,0),
            PxVec4(float(events.found[0]),float(events.lost[0]),float(events.found[1]),float(events.lost[1]))};
        std::printf("Sensor %u frame %u rigid %u/%u fem %u/%u\n",mode,frame,
                    events.found[0],events.lost[0],events.found[1],events.lost[1]);
        const bool receives=fabric && rule==2;
        if(events.found[0]!=1u+PxU32(frame>=4) || events.lost[0]!=PxU32(frame>=2) ||
           events.found[1]!=PxU32(receives && frame>=2) || events.lost[1]!=PxU32(receives && frame>=4) ||
           !other.probe->getLinearVelocity().isZero() || (dynamic && !w.rigid->getLinearVelocity().isZero())) return false;
        if(!trace.compare(s.volume,fabric?9:16,frame,"deformable") ||
           !trace.compare(values,3,frame,"poses and trigger events")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23};
    return sceneTraceMain(argc,argv,"FEM trigger",modes,run);
}
