// SPDX-License-Identifier: Apache-2.0
#include "Check.h"
#include <vector>

using namespace physx;
namespace {
constexpr PxU32 count=8209;
constexpr float dt=1.f/64.f;
constexpr PxU32 frames=96;
struct World
{
    PxScene* scene=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidDynamic* body[count]={};
    ~World()
    {
        for(auto*& b:body) PX_RELEASE(b);
        PX_RELEASE(scene);
        PX_RELEASE(mat);
    }
};
struct Expected
{
    PxVec3 v{PxZero},omega{PxZero},a{PxZero},alpha{PxZero};
};
bool run(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs,bool every)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.gravity=PxVec3(PxZero);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
    desc.flags|=PxSceneFlag::eDISABLE_SLEEPING|PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    if(every) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.mat=sdk.createMaterial(.5f,.5f,0.f);
    if(!w.scene || !w.mat) return false;
    std::vector<Expected> expected(count);
    for(PxU32 i=0;i<count;++i)
    {
        auto* b=w.body[i]=sdk.createRigidDynamic(PxTransform(float(i%128)*4.f,0.f,float(i/128)*4.f));
        if(!b || !PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*w.mat)) return false;
        b->setLinearDamping(0);
        b->setAngularDamping(0);
        b->setWakeCounter(10.f);
        if(!w.scene->addActor(*b)) return false;
    }
    for(PxU32 frame=0;frame<frames;++frame)
    {
        const PxU32 phase=frame%16,round=frame/16;
        for(PxU32 i=0;i<count;++i)
        {
            auto& b=*w.body[i];
            auto& e=expected[i];
            const PxU32 n=i*37u+round*13u;
            const float scale=(n&1?1.f:-1.f)*float(1+(n/2)%8);
            const PxVec3 force(scale*8.f,float(int(n%31)-15),0.f);
            const PxVec3 torque(0.f,0.f,float(int(n%29)-14));
            if(phase==6) b.setRigidBodyFlag(PxRigidBodyFlag::eRETAIN_ACCELERATIONS,true);
            if(phase==8)
            {
                b.clearForce(PxForceMode::eACCELERATION);
                b.clearTorque(PxForceMode::eACCELERATION);
                b.setRigidBodyFlag(PxRigidBodyFlag::eRETAIN_ACCELERATIONS,false);
            }
            // Dense, sparse, empty, retained twice, cleared, two inverse
            // impulses in acceleration units, empty again, tail rows only.
            float k=0;
            if(phase<2 || (phase<4 && n%3==0) || (phase>=14 && i>=count-259))
                k=(phase&1)?-1.f:1.f;
            if(phase==6 || phase==7) k=1.f;
            if(phase==9 || phase==10) k=-1.f;
            e.a=force*k;
            e.alpha=torque*k;
            if(k!=0.f && phase!=7)
            {
                b.addForce(e.a,PxForceMode::eACCELERATION,false);
                b.addTorque(e.alpha,PxForceMode::eACCELERATION,false);
            }
            e.v+=e.a*dt;
            e.omega+=e.alpha*dt;
        }
        PxU32 error=0;
        if(!w.scene->simulate(dt) || !w.scene->fetchResults(true,&error) || error) return false;
        for(PxU32 i=0;i<count;++i)
        {
            auto& b=*w.body[i];
            const auto& e=expected[i];
            const auto v=b.getLinearVelocity(),om=b.getAngularVelocity();
            const auto a=b.getLinearAcceleration(),alpha=b.getAngularAcceleration();
            if(v!=e.v || om!=e.omega || a!=e.a || alpha!=e.alpha || !b.getGlobalPose().isValid())
            {
                std::fprintf(stderr,"Mismatch frame=%u id=%u v=(%g,%g)/(%g,%g) w=%g/%g a=(%g,%g)/(%g,%g) alpha=%g/%g\n",
                    frame,i,v.x,v.y,e.v.x,e.v.y,om.z,e.omega.z,a.x,a.y,e.a.x,e.a.y,alpha.z,e.alpha.z);
                return false;
            }
        }
    }
    return true;
}
}

int main(int argc,char** argv)
{
    if(!options(argc,argv,3) ||
       (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs") && std::strcmp(argv[1],"every")) ||
       (std::strcmp(argv[2],"0") && std::strcmp(argv[2],"4") && std::strcmp(argv[2],"8")))
    {
        std::fprintf(stderr,"Usage: Accel pgs|tgs|every 0|4|8 [--device index] [--validation]\n");
        return 2;
    }
    const bool tgs=std::strcmp(argv[1],"pgs")!=0;
    const bool every=!std::strcmp(argv[1],"every");
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(PxU32(argv[2][0]-'0'));
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool ok=sdk && cpu && ctx && run(*sdk,*ctx,*cpu,tgs,every);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s workers=%s bodies=%u frames=%u accel=%d sdkErrors=%d\n",
                argv[1],argv[2],count,frames,int(ok),int(errors.failed.load()));
    return ok && !errors.failed?0:1;
}
