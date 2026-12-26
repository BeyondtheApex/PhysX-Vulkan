// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#else
#include "RegressionDevice.h"
#endif
#include "Bench.h"
#include "SDFCook.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
#include "CookPrism.h"

namespace {
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
struct Hook final : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#else
using Context=PxVulkanContext;
#endif

struct Errors final : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* message,const char* path,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,message,path,line);
    }
};

// Enable contact extraction only for validation. Count reported pairs rather
// than treating an empty SDK statistics field as proof of missing contacts.
struct Events final : PxSimulationEventCallback
{
    PxU64 pairs=0;
    void onConstraintBreak(PxConstraintInfo*,PxU32) override {}
    void onWake(PxActor**,PxU32) override {}
    void onSleep(PxActor**,PxU32) override {}
    void onTrigger(PxTriggerPair*,PxU32) override {}
    void onAdvance(const PxRigidBody*const*,const PxTransform*,const PxU32) override {}
    void onContact(const PxContactPairHeader&,const PxContactPair*,PxU32 count) override { pairs+=count; }
    static PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                PxPairFlags& flags,const void*,PxU32)
    {
        flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eNOTIFY_TOUCH_FOUND|PxPairFlag::eNOTIFY_TOUCH_PERSISTS;
        return PxFilterFlag::eDEFAULT;
    }
    static PxFilterFlags sweep(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                               PxPairFlags& flags,const void* data,PxU32)
    {
        flags=PxPairFlag::eCONTACT_DEFAULT|PxPairFlag::eDETECT_CCD_CONTACT;
        if(data) flags|=PxPairFlag::eNOTIFY_TOUCH_CCD|PxPairFlag::eNOTIFY_TOUCH_FOUND;
        return PxFilterFlag::eDEFAULT;
    }
};

struct World
{
    PxScene* scene=nullptr;
    PxMaterial* material=nullptr;
    PxRigidStatic* floor=nullptr;
    PxTriangleMesh* base=nullptr;
    PxTriangleMesh* top=nullptr;
    PxConvexMesh* hull=nullptr;
    PxHeightField* field=nullptr;
    std::vector<PxRigidStatic*> supports;
    std::vector<PxTransform> launches;
    std::vector<PxRigidDynamic*> rigid;
    std::vector<PxArticulationReducedCoordinate*> trees;
    std::vector<PxRigidBody*> moving;
    ~World()
    {
        PX_RELEASE(scene);
        for(auto* tree:trees) tree->release();
        for(auto* actor:rigid) actor->release();
        for(auto* actor:supports) actor->release();
        PX_RELEASE(floor);
        PX_RELEASE(hull);
        PX_RELEASE(base);
        PX_RELEASE(top);
        PX_RELEASE(field);
        PX_RELEASE(material);
    }

    bool ground(PxPhysics& sdk,PxU32 width,bool heightfield)
    {
        // 0.5 m samples. Keep a border around the 2.5 m actor lattice.
        const PxU32 side=5*width+6;
        std::vector<PxHeightFieldSample> heights(side*side);
        std::vector<PxVec3> points;
        std::vector<PxU32> indices;
        for(PxU32 i=0;i<side;++i)
            for(PxU32 j=0;j<side;++j)
            {
                const PxU32 k=i*side+j;
                auto& h=heights[k];
                h.height=PxI16(int((i*7+j*3)%5)-2);
                h.materialIndex0=0;
                h.materialIndex1=0;
                if(heightfield) continue;
                points.emplace_back(.5f*i,float(h.height)/256.f,.5f*j);
                if(i && j)
                    indices.insert(indices.end(),{k-side-1,k-side,k-1,k-1,k-side,k});
            }
        floor=sdk.createRigidStatic(PxTransform(PxIdentity));
        if(!floor) return false;
        auto& cb=sdk.getPhysicsInsertionCallback();
        if(heightfield)
        {
            PxHeightFieldDesc desc;
            desc.nbColumns=desc.nbRows=side;
            desc.samples.data=heights.data();
            desc.samples.stride=sizeof(PxHeightFieldSample);
            field=PxCreateHeightField(desc,cb);
            if(!field || !PxRigidActorExt::createExclusiveShape(*floor,
                    PxHeightFieldGeometry(field,PxMeshGeometryFlags(),1.f/256.f,.5f,.5f),*material)) return false;
        }
        else
        {
            PxTriangleMeshDesc desc;
            desc.points.data=points.data();
            desc.points.count=PxU32(points.size());
            desc.points.stride=sizeof(PxVec3);
            desc.triangles.data=indices.data();
            desc.triangles.count=PxU32(indices.size()/3);
            desc.triangles.stride=3*sizeof(PxU32);
            PxCookingParams params(sdk.getTolerancesScale());
            params.buildGPUData=true;
            base=PxCreateTriangleMesh(params,desc,cb);
            if(!base || !PxRigidActorExt::createExclusiveShape(*floor,PxTriangleMeshGeometry(base),*material)) return false;
        }
        PxVec3 vertices[64];
        for(PxU32 i=0;i<32;++i)
        {
            const float a=PxTwoPi*float(i)/32.f;
            vertices[i]=PxVec3(PxCos(a),-.5f,PxSin(a));
            vertices[i+32]=PxVec3(vertices[i].x,.5f,vertices[i].z);
        }
        hull=cookMaxPrism(sdk,vertices);
        return hull && scene->addActor(*floor);
    }

    bool geometry(PxPhysics& sdk,PxU32 count,bool terrain,bool sdf,bool dual,bool ccd)
    {
        if(count>1000000) return false;
        const PxU32 width=PxU32(std::ceil(std::sqrt(double(count))));
        if(sdf)
        {
            auto& cb=sdk.getPhysicsInsertionCallback();
            base=scenesdf::cook(0,false,cb,dual);
            top=scenesdf::cook(2,true,cb);
            if(!base || !top) return false;
        }
        else if(ccd)
        {
            const float size=float(width)*2.5f+4.f;
            floor=sdk.createRigidStatic(PxTransform(0,-.5f,0));
            if(!floor || !PxRigidActorExt::createExclusiveShape(*floor,PxBoxGeometry(size,.5f,size),*material)
               || !scene->addActor(*floor)) return false;
        }
        else if(!ground(sdk,width,terrain)) return false;
        for(PxU32 i=0;i<count;++i)
        {
            const float x=float(i%width)*2.5f+2.f,z=float(i/width)*2.5f+2.f;
            if(sdf)
            {
                auto* support=sdk.createRigidStatic(PxTransform(x,0,z));
                if(!support) return false;
                supports.push_back(support);
                if(!PxRigidActorExt::createExclusiveShape(*support,PxTriangleMeshGeometry(base),*material)
                   || !scene->addActor(*support)) return false;
            }
            const PxTransform pose(x,ccd?2.f:sdf?1.622f:.5f,z);
            auto* actor=sdk.createRigidDynamic(pose);
            if(!actor) return false;
            rigid.push_back(actor);
            moving.push_back(actor);
            const auto shape=[&](const PxGeometry& g){
                return PxRigidActorExt::createExclusiveShape(*actor,g,*material);
            };
            if(ccd)
            {
                if(!shape(PxSphereGeometry(.125f))) return false;
                actor->setRigidBodyFlag(PxRigidBodyFlag::eENABLE_CCD,true);
                launches.push_back(pose);
            }
            else if(sdf)
            {
                if(!shape(PxTriangleMeshGeometry(top))) return false;
            }
            else
            {
                switch(i%4)
                {
                case 0: if(!shape(PxSphereGeometry(.5f))) return false; break;
                case 1: if(!shape(PxCapsuleGeometry(.5f,.25f))) return false; break;
                case 2: if(!shape(PxBoxGeometry(.5f,.5f,.5f))) return false; break;
                default: if(!shape(PxConvexMeshGeometry(hull))) return false; break;
                }
            }
            if(!scene->addActor(*actor)) return false;
        }
        return true;
    }

    bool boxes(PxPhysics& sdk,PxU32 count,bool stack)
    {
        const PxU32 layers=stack?10u:1u;
        const PxU32 width=PxU32(std::ceil(std::sqrt(double(count)/layers)));
        if(stack)
        {
            floor=sdk.createRigidStatic(PxTransform(0,-.5f,0));
            const float span=1.25f*float(width)+4.f;
            if(!floor || !PxRigidActorExt::createExclusiveShape(*floor,PxBoxGeometry(span,.5f,span),*material)
               || !scene->addActor(*floor)) return false;
        }
        for(PxU32 i=0;i<count;++i)
        {
            const PxU32 column=i/layers;
            const float x=float(column%width)*1.25f;
            const float z=float(column/width)*1.25f;
            auto* actor=sdk.createRigidDynamic(PxTransform(x,.5f+float(i%layers),z));
            if(!actor) return false;
            rigid.push_back(actor);
            moving.push_back(actor);
            if(!PxRigidActorExt::createExclusiveShape(*actor,PxBoxGeometry(.5f,.5f,.5f),*material)) return false;
            actor->setMass(1.f);
            actor->setMassSpaceInertiaTensor(PxVec3(1.f/6.f));
            if(!stack) actor->setLinearVelocity(PxVec3(0,(i&1)?1.f:-1.f,0));
            if(!scene->addActor(*actor)) return false;
        }
        return true;
    }

    bool chains(PxPhysics& sdk,PxU32 count)
    {
        for(PxU32 i=0;i<count;++i)
        {
            auto* tree=sdk.createArticulationReducedCoordinate();
            if(!tree) return false;
            trees.push_back(tree);
            tree->setArticulationFlag(PxArticulationFlag::eFIX_BASE,true);
            PxArticulationLink* parent=nullptr;
            for(PxU32 j=0;j<5;++j)
            {
                auto* link=tree->createLink(parent,PxTransform(float(j),0,float(i)*2.f));
                if(!link || !PxRigidActorExt::createExclusiveShape(*link,PxBoxGeometry(.45f,.1f,.1f),*material))
                    return false;
                link->setMass(1.f);
                link->setMassSpaceInertiaTensor(PxVec3(.02f,.12f,.12f));
                if(parent)
                {
                    auto* joint=link->getInboundJoint();
                    joint->setJointType(PxArticulationJointType::eREVOLUTE);
                    joint->setMotion(PxArticulationAxis::eSWING2,PxArticulationMotion::eFREE);
                    joint->setParentPose(PxTransform(.5f,0,0));
                    joint->setChildPose(PxTransform(-.5f,0,0));
                    moving.push_back(link);
                }
                parent=link;
            }
            if(!scene->addArticulation(*tree)) return false;
        }
        return true;
    }
};

bool run(PxPhysics& sdk,Context& context,PxCpuDispatcher& cpu,const bench::Options& o,Errors& errors)
{
    const bool stack=!std::strcmp(o.scene,"stack");
    const bool broad=!std::strcmp(o.scene,"broad");
    const bool trees=!std::strcmp(o.scene,"trees");
    const bool terrain=!std::strcmp(o.scene,"terrain");
    const bool dual=!std::strcmp(o.scene,"dual");
    const bool sdf=dual || !std::strcmp(o.scene,"sdf");
    const bool ccd=!std::strcmp(o.scene,"ccd");
    const bool geometry=terrain || sdf || ccd || !std::strcmp(o.scene,"mesh");
    if(!(stack || broad || trees || geometry) || !o.count) return false;
    Events events;
    World w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.gravity=PxVec3(0,broad?0.f:-9.81f,0);
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM|PxSceneFlag::eDISABLE_SLEEPING;
    d.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.cpuDispatcher=&cpu;
    d.filterShader=PxDefaultSimulationFilterShader;
    if(o.check && (stack || geometry))
    {
        d.simulationEventCallback=&events;
        d.filterShader=Events::filter;
    }
    if(ccd)
    {
        d.flags|=PxSceneFlag::eENABLE_CCD;
        d.filterShader=Events::sweep;
        if(o.check)
        {
            d.filterShaderData=&o.count;
            d.filterShaderDataSize=sizeof(o.count);
        }
    }
#ifdef TEST_CUDA
    d.cudaContextManager=&context;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,context);
#endif
    w.material=sdk.createMaterial(.6f,.5f,.1f);
    if(!w.scene || !w.material) return false;
    if(geometry)
    {
        if(!w.geometry(sdk,o.count,terrain,sdf,dual,ccd)) return false;
    }
    else if(!(trees?w.chains(sdk,o.count):w.boxes(sdk,o.count,stack))) return false;
    bench::Timer timer(o);
    float minY=PX_MAX_F32,maxY=-PX_MAX_F32,maxV2=0;
    double sumY=0,energy=0,peakEnergy=-1.e100;
    for(PxU32 i=0;i<o.warmup+o.frames;++i)
    {
        PxU32 status=0;
        for(size_t j=0;j<w.launches.size();++j)
        {
            w.rigid[j]->setGlobalPose(w.launches[j]);
            w.rigid[j]->setLinearVelocity(PxVec3(0,-240.f,0));
        }
        timer.begin(context);
        if(!w.scene->simulate(1.f/60.f) || !w.scene->fetchResults(true,&status) || status) return false;
        timer.end();
        if(errors.failed) return false;
        // Outside timed intervals. Full per-frame inspection belongs to check mode.
        if(!o.check && i+1!=o.warmup+o.frames) continue;
        sumY=energy=0;
        for(auto* b:w.moving)
        {
            const auto p=b->getGlobalPose();
            const auto v=b->getLinearVelocity();
            const auto spin=b->getAngularVelocity();
            if(!p.isFinite() || !v.isFinite() || !spin.isFinite()) return false;
            minY=PxMin(minY,p.p.y);
            maxY=PxMax(maxY,p.p.y);
            maxV2=PxMax(maxV2,v.magnitudeSquared());
            sumY+=p.p.y;
            const auto local=p.q.rotateInv(spin);
            energy+=.5*(v.magnitudeSquared()+local.dot(b->getMassSpaceInertiaTensor().multiply(local)))-d.gravity.y*p.p.y;
        }
        if(!std::isfinite(energy)) return false;
        peakEnergy=PxMax(energy,peakEnergy);
    }
    timer.report(context,o);
    std::printf("STATE moving=%zu minY=%.9g maxY=%.9g sumY=%.12g maxSpeed=%.9g energy=%.12g peakEnergy=%.12g reportedPairs=%llu\n",
                w.moving.size(),minY,maxY,sumY,std::sqrt(maxV2),energy,peakEnergy,(unsigned long long)events.pairs);
    return !(stack || geometry) || (minY>0.f && (!o.check || events.pairs!=0));
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv)) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid() && PxGetPhysicsGpu();
#else
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=context!=nullptr;
    if(ok)
    {
        regressionDevice::report(*context);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*context,true);
    }
#endif
    ok=ok && sdk && cpu && run(*sdk,*context,*cpu,o,errors);
#ifndef TEST_CUDA
    if(context && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*context);
        PxSetVulkanComputeStatisticsEnabled(*context,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                    (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(context);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
