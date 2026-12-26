// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpRigidDynamic.h"
#include "ScBodySim.h"
#include "ScShapeSim.h"
#include "SceneWrite.h"
#include "SceneAccess.h"
#include "SceneBodies.h"
#include "SceneDynamics.h"
#include "SceneShapes.h"

namespace physx { namespace vk {
namespace {
constexpr VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
constexpr VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
void order(VkCommandBuffer cmd,VkPipelineStageFlags src,VkPipelineStageFlags dst)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
}

struct Result
{
    PxQuat rotation;
    PxVec3 position;
    PxU32 node;
    TgsVector localQ,localP;
    PxVec3 linear;
    PxU32 actor;
    PxVec3 angular;
    PxU32 pad0;
    PxVec3 force;
    PxU32 pad1;
    PxVec3 torque;
    PxU32 pad2;
};
static_assert(sizeof(Result)==128 && offsetof(Result,actor)==76,"write result layout");
struct Transaction
{
    SceneShapes& shapes;
    bool submitted=false;
    bool deferred=false;
    ~Transaction() { if(!deferred) shapes.finishWrite(submitted,false); }
};
}

// Keep the descriptor set, geometry snapshot and provisional shape
// results alive through the write fence. Never retain actor pointers.
struct SceneWrite::Poses : PxUserAllocated
{
    SceneShapeCache cache;
    SceneShapes shapes;
    NpScene* scene=nullptr;
    SceneShapes* destination=nullptr;
    explicit Poses(Context& ctx) : shapes(ctx,cache) {}
};

void SceneWrite::invalidate(PxU32 id)
{
    if(poses) poses->shapes.invalidate(id);
}

void SceneWrite::abandon()
{
    if(poses) poses->scene=nullptr;
}

bool SceneWrite::wait()
{
    if(!SceneRigidPass::wait()) return false;
    if(!poses || !poses->scene) return true;
    NpScene& scene=*poses->scene;
    poses->scene=nullptr;
    const auto* status=static_cast<const PxU32*>(packet.mapped);
    const bool success=!status[0] && !status[1];
    poses->shapes.finishWrite(true,success);
    if(!success || !poses->cache.published) return true;
    // Retired shapes and subsequent SDK edits invalidate individual IDs.
    // The next step will resolve those edits from the committed body pose.
    poses->destination->exchangeOutput(poses->cache);
    const SceneShapeCache& cache=poses->destination->output();
    for(auto* actor:scene.getVulkanDynamics())
    {
        auto* body=actor->getCore().getSim();
        if(!body) continue;
        for(PxU32 i=0;i<body->getNbElements();++i)
        {
            const auto& shape=*static_cast<const Sc::ShapeSim*>(body->getElements()[i]);
            const PxU32 index=cache.find(shape.getElementID());
            if(index!=PX_MAX_U32 && cache.result(index).updated)
                publishWrittenShape(scene.getScScene(),shape,cache.result(index));
        }
    }
    return true;
}

SceneWrite::~SceneWrite()
{
    abandon();
    wait();
    if(poses) poses->cache.destroy(device);
    PX_DELETE(poses);
    provisional.destroy(device);
    dummy.destroy(device);
}

bool SceneWrite::init()
{
    static_assert(sizeof(Params)==56,"write parameters");
    static const PxU32 code[]={
#include "SceneWrite.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4,&commitSet);
}

bool SceneWrite::prepare(NpScene& scene,SceneBodies& bodies,SceneShapes& shapes,const Params& p)
{
    const bool pose=p.offsets[0]!=PX_MAX_U32,torque=p.offsets[4]!=PX_MAX_U32;
    const bool velocity=p.offsets[1]!=PX_MAX_U32 || p.offsets[2]!=PX_MAX_U32;
    const bool singleLoad=!pose && !velocity && ((p.offsets[3]!=PX_MAX_U32)!=torque);
    if(singleLoad && !bodies.hasMassSnapshot()) return false;
    clearMasks.clear();
    PxU32 kinematic=0;
    if(pose) shapes.beginWrite();
    const auto& actors=scene.getVulkanDynamics();
    auto* words=static_cast<PxU32*>(packet.mapped);
    PxMemZero(words,size_t(p.base)*16);
    for(PxU32 i=0;i<actors.size();++i)
    {
        auto& core=actors[i]->getCore();
        Sc::BodySim* sim=core.getSim();
        if(!sim) continue;
        const PxU32 node=sim->getNodeIndex().index();
        if(node>=p.nodes) return false;
        if(p.deviceMotion==2 && !bodies.hasBody(node)) continue;
        if(bodies.needsReset(node) && !bodies.hasWriteMask(node))
        {
            if(clearMasks.size()==clearMasks.capacity() && !clearMasks.reserve(2*clearMasks.size()+8)) return false;
            clearMasks.pushBack(node);
        }
        auto* dst=words+4*(1+p.nodes+node*p.stride);
        if(dst[0]) return false;
        dst[0]=i+1;
        dst[1]=PxU32(bodies.hasBody(node)) | (core.getFlags() & PxRigidBodyFlag::eKINEMATIC ? 2u : 0u);
        if(bodies.needsReset(node)) dst[1]|=16u;
        if(velocity && (dst[1]&2) && !(bodies.deviceMotion() && (dst[1]&1))) ++kinematic;
        if(bodies.deviceMotion() && (dst[1]&1)!=0) dst[1]|=8;
        const auto* prior=singleLoad?bodies.priorMass(node):nullptr;
        const PxReal invMass=prior?prior->inverse:core.getInverseMass();
        PxMemCopy(dst+2,&invMass,4);
        if(pose)
        {
            const auto& local=core.getBody2Actor();
            PxMemCopy(dst+4,&local.q,16);
            PxMemCopy(dst+8,&local.p,12);
            if(const auto* q=bodies.priorFrame(node))
            {
                // Preserve packet capacity. The claim uses only x, and
                // the fourth word of the body header was unused.
                dst[1]|=4u;
                PxMemCopy(words+4*(1+node)+1,&q->local,12);
                PxMemCopy(dst+3,&q->local.w,4);
            }
            if(!shapes.collect(sim->getLowLevelBody(),node)) return false;
        }
        else if(torque)
        {
            const auto* q=singleLoad?bodies.priorFrame(node):nullptr;
            PxMemCopy(dst+4,q?&q->world:&core.getBody2World().q,16);
        }
        if(torque) PxMemCopy(dst+4*(p.stride-1),prior?&prior->inertia:&core.getInverseInertia(),12);
    }
    return bodies.reserveKinematics(PxMin(kinematic,p.count));
}

void SceneWrite::publish(NpScene& scene,SceneBodies& bodies,const Params& p)
{
    const auto* results=reinterpret_cast<const Result*>(static_cast<const PxU8*>(packet.mapped)+size_t(p.base)*16);
    const auto& actors=scene.getVulkanDynamics();
    const bool pose=p.offsets[0]!=PX_MAX_U32,lin=p.offsets[1]!=PX_MAX_U32,ang=p.offsets[2]!=PX_MAX_U32;
    const bool force=p.offsets[3]!=PX_MAX_U32,torque=p.offsets[4]!=PX_MAX_U32;
    for(PxU32 i=0;i<p.count;++i)
    {
        const Result& r=results[i];
        // Resident dynamics return only the owner of an edited pose.
        // The ordinary pose/velocity/load result remains device-local.
        if(bodies.deviceMotion())
        {
            const auto* owner=static_cast<const PxU32*>(packet.mapped)+4*(1+i);
            if(owner[0])
            {
                auto& sim=*actors[owner[0]-1]->getCore().getSim();
                if(pose) publishWrittenShapes(scene.getScScene(),sim);
                continue;
            }
        }
        auto& actor=*actors[r.actor];
        auto& core=actor.getCore();
        auto& sim=*core.getSim();
        auto* mirror=bodies.writtenBody(r.node);
        if(mirror)
        {
            if(pose)
            {
                PxMemCopy(&mirror->rotation,&r.rotation,16);
                PxMemCopy(&mirror->position,&r.position,12);
            }
            if(lin) PxMemCopy(&mirror->linearMass,&r.linear,12);
            if(ang) PxMemCopy(&mirror->angularClamp,&r.angular,12);
            if(force) PxMemCopy(&mirror->externalLinear,&r.force,12);
            if(torque) PxMemCopy(&mirror->externalAngular,&r.torque,12);
        }
        if(pose)
        {
            if(bodies.priorFrame(r.node))
            {
                PxQuat world,actorQ;
                PxMemCopy(&world,&r.localP,16);
                PxMemCopy(&actorQ,&r.localQ,16);
                bodies.publishFrame(r.node,actorQ,world);
            }
            core.setBody2World(PxTransform(r.position,r.rotation));
            auto& manager=actor.getShapeManager();
            manager.markActorForSQUpdate(scene.getSQAPI(),actor);
            if(manager.getPruningStructure()) manager.getPruningStructure()->invalidate(&actor);
            publishWrittenShapes(scene.getScScene(),sim);
        }
        if(core.getFlags()&PxRigidBodyFlag::eKINEMATIC)
        {
            if(lin || ang) bodies.writeKinematic(r.node,lin?&r.linear:nullptr,ang?&r.angular:nullptr);
            continue;
        }
        if(lin) core.setLinearVelocity(r.linear);
        if(ang) core.setAngularVelocity(r.angular);
        if(scene.getFlagsFast() & PxSceneFlag::eENABLE_BODY_ACCELERATIONS)
        {
            auto& accel=scene.getRigidDynamicsAccelerations()[r.actor];
            if(lin) accel.mPrevLinVel=r.linear;
            if(ang) accel.mPrevAngVel=r.angular;
        }
        if(force || torque)
        {
            core.setSpatialAcceleration(force ? &r.force : nullptr,torque ? &r.torque : nullptr);
            sim.raiseInternalFlag(Sc::ActorSim::BF_VULKAN_ACCELERATION);
        }
        actor.wakeUpInternal();
    }
}

bool SceneWrite::submit(NpScene& scene,SceneBodies& bodies,SceneShapes& shared,const PxVulkanRigidWrite& r,PxU32 nodes,bool asynchronous)
{
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    if(!validRequest(r,limit,true)) return false;
    const bool pose=r.offsets[0]!=VK_WHOLE_SIZE,torque=r.offsets[4]!=VK_WHOLE_SIZE;
    if(asynchronous && (!bodies.deviceMotion() || !r.signal || r.completionStatus)) return false;
    const PxU32 stride=pose ? (torque ? 4u : 3u) : (torque ? 3u : 1u);
    const VkDeviceSize base=8+VkDeviceSize(nodes)*(1+stride);
    const VkDeviceSize size=16*base+VkDeviceSize(r.count)*sizeof(Result);
    if(size>limit) return false;
    if(asynchronous && !pose && !torque && r.offsets[3]==VK_WHOLE_SIZE &&
       nodes==scene.getVulkanDynamics().size() && bodies.denseResident(nodes))
        return submitMotion(bodies.scene(),r,nodes,true);
    if(!pipeline && !init()) return false;
    // A queued write has no CPU result. Allocate only its metadata
    // on the host, keeping all 128 bytes per selected body device-local.
    const VkDeviceSize hostSize=asynchronous?base*16:size;
    if(packet.size<hostSize)
    {
        packet.destroy(device);
        // prepare() reads each claim and flags while building the table.
        if(!packet.create(ctx,PxMin(limit,hostSize+hostSize/2),true,false,true))
        {
            packet.destroy(device);
            return false;
        }
    }
    if(!bodies.scene().handle && !dummy.handle && !dummy.create(ctx,16,false))
    {
        dummy.destroy(device);
        return false;
    }
    if(bodies.deviceMotion() && provisional.size<size)
    {
        provisional.destroy(device);
        if(!provisional.create(ctx,PxMin(limit,size+size/2),false))
        {
            provisional.destroy(device);
            return false;
        }
    }
    const PxU32 groups=(r.count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    Params p={nodes,r.count,PxU32(r.indexOffset/4),PxU32(base),{},PX_MAX_U32,width*128,0,stride,asynchronous?2u:PxU32(bodies.deviceMotion())};
    for(PxU32 i=0;i<5;++i) p.offsets[i]=r.offsets[i]==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.offsets[i]/4);
    if(r.statusOffset!=VK_WHOLE_SIZE) p.status=PxU32(r.statusOffset/4);
    const bool snapshot=pose && asynchronous;
    if(snapshot)
    {
        if(!poses) poses=PX_NEW(Poses)(ctx);
        if(!poses) return false;
        poses->cache.published=false;
    }
    SceneShapes& shapes=snapshot?poses->shapes:shared;
    Transaction transaction{shapes};
    if(!prepare(scene,bodies,shapes,p) || !begin()) return false;
    Buffer indices,data;
    indices.handle=r.indices;
    indices.size=r.indexBytes;
    data.handle=r.data;
    data.size=r.dataBytes;
    const auto& scratch=bodies.deviceMotion()?provisional:packet;
    if(bodies.deviceMotion())
    {
        const VkBufferCopy inputs={0,0,base*16};
        order(cmd,all,VK_PIPELINE_STAGE_TRANSFER_BIT);
        vkCmdCopyBuffer(cmd,packet.handle,scratch.handle,1,&inputs);
        // Once per dynamic-to-kinematic transition. Submission order
        // fences earlier reads even if the producer has not yet run.
        for(PxU32 node:clearMasks)
            vkCmdFillBuffer(cmd,bodies.scene().handle,sizeof(TgsBodySim)*VkDeviceSize(node)+
                            offsetof(TgsBodySim,externalLinear)+12,4,0);
    }
    const Buffer* streams[]={bodies.scene().handle ? &bodies.scene() : &dummy,&indices,&data,&scratch};
    updateBindings(streams,4);
    if(bodies.deviceMotion())
    {
        // The commit dispatch no longer consumes user indices. Reuse the
        // binding for commit metadata within the four-buffer baseline.
        streams[1]=&packet;
        updateBindings(streams,4,commitSet);
    }
    order(cmd,all,compute);
    for(;p.stage<2;++p.stage)
    {
        if(p.stage && pose)
        {
            if(!shapes.record(cmd,scratch,nodes,0,p.base,scratch.handle)) return false;
            order(cmd,all,compute);
        }
        bind(cmd,p.stage && bodies.deviceMotion()?commitSet:set);
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        order(cmd,compute,all);
    }
    if(!submitRead(r.wait,r.signal)) return false;
    for(PxU32 node:clearMasks) bodies.beginWriteMask(node);
    if(snapshot)
    {
        poses->scene=&scene;
        poses->destination=&shared;
        transaction.deferred=true;
    }
    if(asynchronous) return true;
    if(!wait()) return false;
    transaction.submitted=true;
    const auto* status=static_cast<const PxU32*>(packet.mapped);
    if(r.completionStatus) *r.completionStatus=status[0] | (status[1] ? 1u<<27 : 0u);
    if(status[0] || status[1]) return false;
    shapes.finishWrite(true,true);
    publish(scene,bodies,p);
    return true;
}
} }

bool physx::PxSetVulkanRigidDynamicData(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidWrite& request)
{
    if(request.completionStatus) *request.completionStatus=PX_MAX_U32;
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       !np.vulkanAccessReady()) return false;
    return vk::writeDynamics(*sc.getDynamicsContext(),np,context,request);
}

bool physx::PxSubmitVulkanRigidDynamicWrite(PxScene& scene,PxVulkanContext& context,const PxVulkanRigidWrite& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() || !np.vulkanAccessReady()) return false;
    return vk::writeDynamics(*sc.getDynamicsContext(),np,context,request,true);
}
