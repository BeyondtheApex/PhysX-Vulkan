// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#endif

// Compare the ordinary GPU host view at each split simulation boundary.
namespace Motion {
struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    ~World(){PX_RELEASE(tree); PX_RELEASE(scene);}
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.cpuDispatcher=&cpu;
    d.filterShader=PxDefaultSimulationFilterShader;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_BODY_ACCELERATIONS;
    d.gravity=PxVec3(0);
    d.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    d.cudaContextManager=&gpu;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,gpu);
#endif
    auto* tree=w.tree=sdk.createArticulationReducedCoordinate();
    if(!w.scene || !tree) return false;
    auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
    if(!root) return false;
    auto* tip=tree->createLink(root,PxTransform(1,0,0));
    if(!tip) return false;
    for(auto* actor:{root,tip})
    {
        actor->setMass(2);
        actor->setMassSpaceInertiaTensor(PxVec3(1,2,4));
        actor->setLinearDamping(0);
        actor->setAngularDamping(0);
    }
    auto* joint=tip->getInboundJoint();
    joint->setJointType(PxArticulationJointType::ePRISMATIC);
    joint->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(1,0,0));
    if(!w.scene->addArticulation(*tree)) return false;
    auto read=[&](PxU32 step){
        for(auto* actor:{root,tip})
        {
            auto p=actor->getGlobalPose();
            PxVec4 sample[]={PxVec4(p.p,tree->getWakeCounter()),PxVec4(p.q.x,p.q.y,p.q.z,p.q.w),
                PxVec4(actor->getLinearVelocity(),float(tree->isSleeping())),PxVec4(actor->getAngularVelocity(),0)};
            if(!trace.compare(sample,4,step,"link")) return false;
        }
        return true;
    };
    auto step=[&](){return w.scene->simulate(1.f/64.f) && w.scene->fetchResults(true);};
    if(!step()) return false;
    if(mode&2) tree->putToSleep();
    if(!read(0)) return false;
    auto edit=[&]() {
        tree->setRootLinearVelocity(PxVec3(1,0,0));
        if(mode&4) tree->setRootAngularVelocity(PxVec3(2,0,0));
    };
    if(mode&8) edit();
    if(!w.scene->collide(1.f/64.f) || !w.scene->fetchCollision(true) || !read(1)) return false;
    if(!(mode&8)) edit();
    if(!read(2) || !w.scene->advance() || !w.scene->fetchResults(true) || !read(3) || !step() || !read(4)) return false;
    return true;
}
}

// Both scenes use index zero. Rebind a live joint locally, then move it
// between scenes and back while the other scene keeps its original joint.
namespace Transfer {
struct World
{
    PxScene* scene[2]={};
    PxRigidDynamic* body[4]={};
    PxD6Joint* joint[2]={};
    PxMaterial* mat=nullptr;
    ~World()
    {
        for(auto*& j:joint) PX_RELEASE(j);
        for(auto*& b:body) PX_RELEASE(b);
        for(auto*& s:scene) PX_RELEASE(s);
        PX_RELEASE(mat);
    }
};
#ifndef TEST_CUDA
struct Reader
{
    Context* gpu=nullptr;
    RegressionAllocation indices,values;
    bool init(Context& ctx)
    {
        gpu=&ctx;
        auto d=PxGetVulkanDevice(ctx);
        return indices.init(d,4,true) && values.init(d,32,true);
    }
    bool read(PxScene& scene,PxD6JointGPUIndex id,PxVec3& f,PxVec3& t,bool valid=true)
    {
        *static_cast<PxD6JointGPUIndex*>(indices.mapped)=id;
        PxVulkanD6Read query;
        query.count=1;
        query.indices=indices.buffer;
        query.indexBytes=4;
        query.data=values.buffer;
        query.dataBytes=32;
        query.offsets[0]=0; query.offsets[1]=16;
        query.statusOffset=12;
        std::memset(values.mapped,0x19,32);
        if(PxGetVulkanD6JointData(scene,*gpu,query)!=valid) return false;
        auto status=static_cast<PxU32*>(values.mapped)[3];
        if(!valid) return status==1u<<24 && static_cast<PxU32*>(values.mapped)[0]==0x19191919;
        auto* v=static_cast<PxVec4*>(values.mapped);
        f=v[0].getXYZ(); t=v[1].getXYZ();
        return status==0;
    }
};
#endif
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
#ifndef TEST_CUDA
    Reader r;
    if(!r.init(gpu)) return false;
#endif
    w.mat=sdk.createMaterial(0,0,0);
    if(!w.mat) return false;
    const PxTransform arm(.25f,0,0);
    for(PxU32 i=0;i<2;i++)
    {
        PxSceneDesc d(sdk.getTolerancesScale());
        d.cpuDispatcher=&cpu;
        d.filterShader=PxDefaultSimulationFilterShader;
        d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
        d.gravity=PxVec3(0,0,-float(1+i));
        d.solverType=(mode&1)?PxSolverType::eTGS:PxSolverType::ePGS;
        d.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
        d.cudaContextManager=&gpu;
        w.scene[i]=sdk.createScene(d);
#else
        w.scene[i]=PxCreateVulkanScene(sdk,d,gpu);
#endif
        if(!w.scene[i]) return false;
        for(unsigned j=0;j<2;j++)
        {
            const auto k=i+2*j;
            auto* b=w.body[k]=sdk.createRigidDynamic(PxTransform(2.f*k,0,0));
            if(!b) return false;
            b->setMass(float(k+1)); b->setLinearDamping(0); b->setAngularDamping(0);
            if(!PxRigidActorExt::createExclusiveShape(*b,PxSphereGeometry(.125f),*w.mat)||!w.scene[i]->addActor(*b)) return false;
        }
        auto* b=w.body[i];
        w.joint[i]=PxD6JointCreate(sdk,nullptr,PxTransform(2.f*i+.25f,0,0),b,arm);
        if(!w.joint[i]) return false;
    }
    auto advance=[&](PxU32 s){return w.scene[s]->simulate(1.f/64.f) && w.scene[s]->fetchResults(true);};
    auto record=[&](PxU32 f)
    {
        for(PxU32 i=0;i<2;i++)
        {
            auto* j=w.joint[i];
            auto* scene=j->getScene();
            if(!scene) return false;
            PxVec3 force,torque;
            j->getConstraint()->getForce(force,torque);
#ifndef TEST_CUDA
            PxVec3 linear,angular;
            if(!r.read(*scene,j->getGPUIndex(),linear,angular)) return false;
            if(f==1 && !i)
            {
                // Vulkan invalidates the previous binding immediately.
                if(!linear.isZero() || !angular.isZero()) return false;
            }
            else if(linear!=force || angular!=torque) return false;
#endif
            const PxVec4 v[]={PxVec4(force,0),PxVec4(torque,0)};
            if(!trace.compare(v,2,f,"D6")) return false;
        }
        return true;
    };
    if(!advance(0) || !advance(1) || !record(0)) return false;
    auto rebind=[&](PxU32 k)
    {
        w.joint[0]->setActors(nullptr,w.body[k]);
        w.joint[0]->setLocalPose(PxJointActorIndex::eACTOR0,PxTransform(2.f*k+.25f,0,0));
    };
    auto id=w.joint[0]->getGPUIndex();
    rebind(2);
    if(w.joint[0]->getGPUIndex()!=id || !record(1) || !advance(0) || !record(2)) return false;
    rebind(3);
#ifndef TEST_CUDA
    PxVec3 f,t;
    if(!r.read(*w.scene[0],id,f,t,false) || !r.read(*w.scene[1],w.joint[0]->getGPUIndex(),f,t) || !f.isZero() || !t.isZero()) return false;
#endif
    if(!advance(1) || !advance(0) || !record(3)) return false;
#ifndef TEST_CUDA
    const auto migrated=w.joint[0]->getGPUIndex();
#endif
    rebind(0);
#ifndef TEST_CUDA
    if(!r.read(*w.scene[1],migrated,f,t,false) || !r.read(*w.scene[0],w.joint[0]->getGPUIndex(),f,t) ||
       !f.isZero() || !t.isZero()) return false;
#endif
    return advance(0) && advance(1) && record(4);
}
}

static bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    return mode<16?Motion::run(sdk,gpu,cpu,mode,trace):Transfer::run(sdk,gpu,cpu,mode,trace);
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17};
    return sceneTraceMain(argc,argv,"Scene lifecycle",modes,run);
}
