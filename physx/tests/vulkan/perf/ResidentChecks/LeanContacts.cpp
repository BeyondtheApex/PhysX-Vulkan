// SPDX-License-Identifier: Apache-2.0
#include "Check.h"
#include <vector>
#include "RegressionAllocation.h"
#include <algorithm>
#include <utility>

using namespace physx;
namespace {
constexpr float dt=1.f/64.f;

struct World
{
    PxScene* direct=nullptr;
    PxScene* mirror=nullptr;
    PxMaterial* mat=nullptr;
    PxRigidStatic* slab=nullptr;
    std::vector<PxRigidDynamic*> bodies;
    ~World()
    {
        for(auto*& body:bodies) PX_RELEASE(body);
        PX_RELEASE(slab);
        PX_RELEASE(mat);
        PX_RELEASE(direct);
        PX_RELEASE(mirror);
    }
    bool init(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs,bool withMirror)
    {
        PxSceneDesc desc(sdk.getTolerancesScale());
        desc.gravity=PxVec3(0.f);
        desc.cpuDispatcher=&cpu;
        desc.filterShader=PxDefaultSimulationFilterShader;
        desc.broadPhaseType=PxBroadPhaseType::eGPU;
        desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
        desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eENABLE_PCM;
        if(withMirror) mirror=PxCreateVulkanScene(sdk,desc,ctx);
        desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API|PxSceneFlag::eDISABLE_SLEEPING;
        direct=PxCreateVulkanScene(sdk,desc,ctx);
        mat=sdk.createMaterial(.5f,.5f,0.f);
        return mat && direct && (!withMirror || mirror);
    }
};

bool step(PxScene& scene)
{
    PxU32 error=0;
    return scene.simulate(dt) && scene.fetchResults(true,&error) && !error;
}

PxVec3 start(unsigned i)
{
    return i?PxVec3(float(i%96)*4.f-190.f,0.f,float(i/96)*4.f-120.f):PxVec3(0.f,0.f,120.f);
}

// One row per independent rigid body. After sparse removal there are
// exactly 4097 sphere-box contacts, one above the candidate's cutover.
unsigned shapeCount(unsigned) { return 1; }

bool shapes(PxPhysics& sdk,PxVulkanContext& ctx,PxCpuDispatcher& cpu,bool tgs,const char* file)
{
    World w;
    if(!w.init(sdk,ctx,cpu,tgs,false)) return false;
    PxScene& scene=*w.direct;
    w.slab=sdk.createRigidStatic(PxTransform(0.f,1.09375f,0.f));
    if(!w.slab || !PxRigidActorExt::createExclusiveShape(*w.slab,PxBoxGeometry(300.f,.03125f,300.f),*w.mat)
       || !scene.addActor(*w.slab)) return false;
    constexpr unsigned total=5121;
    w.bodies.resize(total);
    for(unsigned i=0;i<total;i++)
    {
        auto* a=w.bodies[i]=sdk.createRigidDynamic(PxTransform(start(i)));
        if(!a) return false;
        for(unsigned j=0;j<shapeCount(i);j++)
        {
            auto* shape=PxRigidActorExt::createExclusiveShape(*a,PxSphereGeometry(.125f),*w.mat);
            if(!shape) return false;
            shape->setLocalPose(PxTransform(0.f,0.f,float(j)*.5f));
        }
        a->setLinearDamping(0.f);
        a->setLinearVelocity(PxVec3(0.f,16.f,0.f));
        if(!scene.addActor(*a)) return false;
    }
    if(!step(scene)) return false;
    for(unsigned i=4;i<total;i+=5) scene.removeActor(*w.bodies[i]);
    // Every free-flight step moves 1/4 m. On step 4 the collision pass
    // still sees y=.75, then step 5 sees y=1 under the slab at y=1.0625.
    for(unsigned i=0;i<3;i++) if(!step(scene)) return false;
    std::vector<PxU32> ids,live;
    std::vector<PxU64> expected,observed;
    unsigned empty=0,multi=0;
    for(unsigned i=0;i<total;i++)
    {
        if(i%5==4) continue;
        auto* a=w.bodies[i];
        live.push_back(i);
        ids.push_back(a->getGPUIndex());
        const unsigned count=shapeCount(i);
        empty+=count==0;
        multi+=count>1;
        expected.insert(expected.end(),count,PxU64(size_t(a)));
    }
    auto sortedIds=ids;
    std::sort(sortedIds.begin(),sortedIds.end());
    std::printf("NODES live=%u first=%u last=%u empty=%u multi=%u expected=%u\n",
                unsigned(ids.size()),sortedIds.front(),sortedIds.back(),empty,multi,unsigned(expected.size()));
    if(sortedIds.back()==PX_MAX_U32 || sortedIds.back()-sortedIds.front()<ids.size() ||
       std::adjacent_find(sortedIds.begin(),sortedIds.end())!=sortedIds.end()) return false;
    RegressionAllocation indices,poses,contacts;
    const auto device=PxGetVulkanDevice(ctx);
    PxVulkanRigidRead r;
    r.count=PxU32(ids.size());
    r.indexBytes=sizeof(PxU32)*ids.size();
    r.dataBytes=sizeof(PxTransform)*ids.size();
    r.offsets[PxRigidDynamicGPUAPIReadType::eGLOBAL_POSE]=0;
    PxVulkanContactRead c;
    c.dataBytes=16+256*expected.size();
    if(!indices.init(device,r.indexBytes,true) || !poses.init(device,r.dataBytes,true,true) ||
       !contacts.init(device,c.dataBytes,true,true)) return false;
    r.indices=indices.buffer;
    r.data=poses.buffer;
    c.data=contacts.buffer;
    std::memcpy(indices.mapped,ids.data(),size_t(r.indexBytes));
    if(!PxGetVulkanRigidDynamicData(scene,ctx,r)) return false;
    const auto* data=static_cast<const PxTransform*>(poses.mapped);
    for(unsigned j=0;j<live.size();j++)
    {
        const PxVec3 target=start(live[j])+PxVec3(0.f,1.f,0.f);
        if(!data[j].isValid() || data[j].p!=target)
        {
            std::printf("POSE index=%u actor=%u y=%.9g\n",ids[j],live[j],data[j].p.y);
            return false;
        }
    }
    const auto* h=static_cast<const PxVulkanContactHeader*>(contacts.mapped);
    if(!PxCopyVulkanContactData(scene,ctx,c) || h->status || h->pairCount) return false;
    if(!step(scene) || expected.size()!=4097) return false;
    c.maxPairs=PxU32(expected.size()-1);
    if(PxCopyVulkanContactData(scene,ctx,c) || h->status!=1 || h->pairCount!=expected.size()) return false;
    c.maxPairs=PxU32(expected.size());
    const PxU32 required=h->requiredBytes;
    if(required!=16+208*expected.size()) return false;
    c.dataBytes=required-1;
    if(PxCopyVulkanContactData(scene,ctx,c) || h->status!=2 || h->requiredBytes!=required) return false;
    c.dataBytes=required;
    RegressionAllocation async;
    if(!async.init(device,required,true,true)) return false;
    VkSemaphoreCreateInfo info={};
    info.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore signal=VK_NULL_HANDLE;
    if(vkCreateSemaphore(device.device,&info,nullptr,&signal)!=VK_SUCCESS) return false;
    std::memset(async.mapped,0xcd,required);
    std::memset(contacts.mapped,0xcd,required);
    auto first=c;
    first.data=async.buffer;
    first.signal=signal;
    c.wait=signal;
    c.includeModified=false;
    const bool done=PxCopyVulkanContactData(scene,ctx,first) && PxCopyVulkanContactData(scene,ctx,c);
    if(!done) vkDeviceWaitIdle(device.device);
    vkDestroySemaphore(device.device,signal,nullptr);
    if(!done || std::memcmp(async.mapped,contacts.mapped,required)) return false;
    std::printf("CONTACTS pairs=%u bytes=%u status=%u\n",h->pairCount,h->requiredBytes,h->status);
    if(h->status || h->pairCount!=expected.size() || h->requiredBytes!=16+208*expected.size()) return false;
    const auto* pairs=reinterpret_cast<const PxVulkanContactPair*>(h+1);
    std::vector<PxU32> refs;
    std::vector<std::pair<PxU32,PxU32>> order;
    const auto* raw=static_cast<const PxU8*>(contacts.mapped);
    unsigned positive=0,anchors=0;
    for(unsigned j=0;j<h->pairCount;j++)
    {
        const auto& p=pairs[j];
        if(p.nbContacts!=1 || p.nbPatches!=1 || p.actor1!=PxU64(size_t(w.slab))) return false;
        if(p.pointStride!=16 || p.contactPatches!=16+64*h->pairCount+144*j ||
           p.contactPoints!=p.contactPatches+64 || p.contactForces!=p.contactPoints+16 ||
           p.frictionPatches!=p.contactForces+4 || p.frictionPatches+52>required) return false;
        PxContact point;
        PxFrictionPatch friction;
        float force=0;
        std::memcpy(&point,raw+p.contactPoints,sizeof(point));
        std::memcpy(&force,raw+p.contactForces,sizeof(force));
        std::memcpy(&friction,raw+p.frictionPatches,sizeof(friction));
        if(!point.contact.isFinite() || !PxIsFinite(point.separation) ||
           !PxIsFinite(force) || force<0 || friction.anchorCount>2) return false;
        positive+=force>0;
        anchors+=friction.anchorCount;
        order.emplace_back(p.transformCacheRef0,p.contactPatches);
        observed.push_back(p.actor0);
        refs.push_back(p.transformCacheRef0);
    }
    std::sort(refs.begin(),refs.end());
    std::sort(observed.begin(),observed.end());
    std::sort(expected.begin(),expected.end());
    if(std::adjacent_find(refs.begin(),refs.end())!=refs.end() || observed!=expected || !positive) return false;
    std::sort(order.begin(),order.end());
    std::printf("PAYLOAD rows=%u positive=%u anchors=%u\n",unsigned(order.size()),positive,anchors);
    static_assert(sizeof(PxContactPatch)==64 && sizeof(PxContact)==16 &&
                  sizeof(PxFrictionPatch)==52, "Update the offline contact decoder");
    FILE* out=nullptr;
    if(fopen_s(&out,file,"wbx") || !out) return false;
    bool saved=true;
    for(const auto& entry:order)
        if(std::fwrite(&entry.first,4,1,out)!=1 || std::fwrite(raw+entry.second,136,1,out)!=1)
        { saved=false; break; }
    return std::fclose(out)==0 && saved;
}
}

int main(int argc,char** argv)
{
    if(!options(argc,argv,3) || (std::strcmp(argv[1],"pgs") && std::strcmp(argv[1],"tgs")))
    {
        std::fprintf(stderr,"Usage: LeanContacts pgs|tgs dump.bin [--device index] [--validation]\n");
        return 2;
    }
    const bool tgs=!std::strcmp(argv[1],"tgs");
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    const bool shapesOK=sdk && cpu && ctx && shapes(*sdk,*ctx,*cpu,tgs,argv[2]);
    PX_RELEASE(cpu);
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("RESULT solver=%s shapes=%d sdkErrors=%d\n",argv[1],int(shapesOK),int(errors.failed.load()));
    return shapesOK && !errors.failed?0:1;
}
