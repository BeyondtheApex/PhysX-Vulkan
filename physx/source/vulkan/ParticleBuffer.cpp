// SPDX-License-Identifier: Apache-2.0
#include "Context.h"
#include "ParticleBindings.h"
#include "PxPhysics.h"
#include "NpFactory.h"
#include "NpPhysics.h"

namespace physx { namespace vk {
namespace {
volatile PxI32 nextId=0;

void pointerError()
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
        "Use getVulkanViews() for particle data on the Vulkan device.");
}

template<class Api>
class Storage : public BoundStorage<Api>, public PxUserAllocated
{
    Context& ctx;
    Buffer arrays[5];
    const PxU32 capacity;
    const PxU32 id;
    PxU32 active=0;
    const char* label=nullptr;
protected:
    using BoundStorage<Api>::link;
public:
    Storage(Context& context,PxU32 count,PxType type)
        : BoundStorage<Api>(type),ctx(context),capacity(count),id(PxU32(PxAtomicIncrement(&nextId))-1)
    {
        ctx.acquireReference();
    }
    ~Storage() override
    {
        for(auto& b:arrays) b.destroy(ctx.device);
        ctx.release();
    }
    bool init(PxU32 diffuse)
    {
        const VkDeviceSize n=capacity,d=diffuse;
        const VkDeviceSize sizes[]={16*n,16*n,4*n,16*d,16*d};
        for(PxU32 i=0;i<(d?5u:3u);++i)
            if(!arrays[i].create(ctx,sizes[i],false)) return false;
        return true;
    }
    PxVulkanParticleViews getVulkanViews() const override
    {
        return {&ctx,arrays[0].handle,arrays[1].handle,arrays[2].handle,arrays[3].handle,arrays[4].handle};
    }
    PxVec4* getPositionInvMasses() const override { pointerError(); return nullptr; }
    PxVec4* getVelocities() const override { pointerError(); return nullptr; }
    PxU32* getPhases() const override { pointerError(); return nullptr; }
    void setNbActiveParticles(PxU32 count) override
    {
        if(!link.writable()) return;
        if(count>capacity)
        {
            PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Active particles exceed buffer capacity.");
            return;
        }
        if(count!=active)
            link.flags|=PxParticleBufferFlag::eUPDATE_POSITION|PxParticleBufferFlag::eUPDATE_VELOCITY|PxParticleBufferFlag::eUPDATE_PHASE;
        active=count;
    }
    PxU32 getNbActiveParticles() const override { return active; }
    PxU32 getMaxParticles() const override { return capacity; }
    PxU32 getUniqueId() const override { return id; }
    void setName(const char* name) override { label=name; }
    const char* getName() const override { return label; }
    void release() override
    {
        if(!link.detach()) return;
        const PxBase* observed=this;
        void* data=this->userData;
        NpFactory::getInstance().onParticleBufferRelease(this);
        PX_DELETE_THIS;
        NpPhysics::getInstance().notifyDeletionListenersMemRelease(observed,data);
    }
};

class Regular final : public Storage<PxVulkanParticleBuffer>
{
public:
    Regular(Context& ctx_,PxU32 n,PxU32) : Storage(ctx_,n,PxConcreteType::ePARTICLE_BUFFER) {}
    const char* getConcreteTypeName() const override { return "PxParticleBuffer"; }
    bool isKindOf(const char* name) const override
    {
        if(!Pxstrcmp(name,PxTypeInfo<RegularStorage>::name())) return true;
        PX_IS_KIND_OF(name,"PxParticleBuffer",PxBase);
    }
};

class Diffuse final : public Storage<PxVulkanParticleAndDiffuseBuffer>
{
    const PxU32 maximum;
    PxDiffuseParticleParams params;
public:
    Diffuse(Context& ctx_,PxU32 n,PxU32 d)
        : Storage(ctx_,n,PxConcreteType::ePARTICLE_DIFFUSE_BUFFER),maximum(d) { link.diffuseLimit=d; }
    const char* getConcreteTypeName() const override { return "PxParticleAndDiffuseBuffer"; }
    bool isKindOf(const char* name) const override
    {
        if(!Pxstrcmp(name,PxTypeInfo<DiffuseStorage>::name())) return true;
        if(!Pxstrcmp(name,"PxParticleBuffer")) return true;
        PX_IS_KIND_OF(name,"PxParticleAndDiffuseBuffer",PxBase);
    }
    PxVec4* getDiffusePositionLifeTime() const override { pointerError(); return nullptr; }
    PxVec4* getDiffuseVelocities() const override { pointerError(); return nullptr; }
    PxU32 getNbActiveDiffuseParticles() const override { return link.diffuseCount.load(); }
    void setMaxActiveDiffuseParticles(PxU32 count) override
    {
        if(!link.writable()) return;
        if(count>maximum)
        {
            PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Diffuse limit exceeds buffer capacity.");
            return;
        }
        link.diffuseLimit=count;
        link.flags|=PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM;
    }
    PxU32 getMaxDiffuseParticles() const override { return maximum; }
    void setDiffuseParticleParams(const PxDiffuseParticleParams& value) override
    {
        if(!link.writable()) return;
        params=value;
        link.flags|=PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM;
    }
    PxDiffuseParticleParams getDiffuseParticleParams() const override { return params; }
};

template<class T>
T* makeBuffer(PxPhysics& physics,PxU32 n,PxU32 diffuse,PxVulkanContext& context)
{
    Context& ctx=static_cast<Context&>(context);
    const PxU32 maxCount=ctx.properties.limits.maxStorageBufferRange/16;
    if(&physics!=&PxGetPhysics() || !n || n>maxCount || diffuse>maxCount)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid SDK or Vulkan particle capacity.");
        return nullptr;
    }
    T* object=PX_NEW(T)(ctx,n,diffuse);
    if(!object) return nullptr;
    if(!object->init(diffuse))
    {
        PX_DELETE(object);
        return nullptr;
    }
    NpFactory::getInstance().addParticleBuffer(object);
    return object;
}
}
} // namespace vk

PxVulkanParticleBuffer* PxCreateVulkanParticleBuffer(PxPhysics& physics,PxU32 n,PxVulkanContext& context)
{
    return vk::makeBuffer<vk::Regular>(physics,n,0,context);
}

PxVulkanParticleAndDiffuseBuffer* PxCreateVulkanParticleAndDiffuseBuffer(
    PxPhysics& physics,PxU32 n,PxU32 d,PxVulkanContext& context)
{
    return vk::makeBuffer<vk::Diffuse>(physics,n,d,context);
}
} // namespace physx
