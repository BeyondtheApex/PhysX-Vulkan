// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleSimulation.h"
#include "ParticleDiffuse.h"
#include <atomic>
#include "RigidShapeBroadPhase.h"
#include "PxVulkanParticleBuffer.h"

namespace physx { namespace vk {
class ParticleBindings;
struct ParticleLink
{
    ParticleBindings* owner=nullptr;
    PxParticleBuffer* buffer=nullptr;
    PxU32 flags=0;
    std::atomic<PxU32> start{0};
    PxU32 index=0;
    // An application may query the last published count while a worker
    // completes its submission. Never expose a speculative GPU counter.
    std::atomic<PxU32> diffuseCount{0};
    PxU32 diffuseLimit=0,diffuseSlot=PX_MAX_U32;
    bool pendingDiffuseParams=false;
    bool busy=false;
    bool sceneLocked() const;
    bool writable() const;
    bool detach();
};

template<class Api>
class BoundStorage : public Api
{
protected:
    explicit BoundStorage(PxType type) : Api(type) {}
public:
    ParticleLink link;
    PxU32 getFlatListStartIndex() const override
    {
        return particleBufferOffset(this->getUniqueId(),link.start.load(std::memory_order_relaxed));
    }
    void raiseFlags(PxParticleBufferFlag::Enum value) override { if(!link.sceneLocked()) link.flags|=value; }
};

using RegularStorage=BoundStorage<PxVulkanParticleBuffer>;
using DiffuseStorage=BoundStorage<PxVulkanParticleAndDiffuseBuffer>;

// Own the binding, not the user object. The main-particle part of a
// diffuse buffer comes after all regular buffers, as in createUserParticleData.
class ParticleBindings
{
    PX_NOCOPY(ParticleBindings)
    Context& ctx;
    friend class ParticleBatch;
    friend struct SceneParticles;
    bool predicted=false;
    friend class ParticleIsland;
    ParticleSimulation simulation;
    ParticleDiffuse spray;
    PxArray<ParticleLink*> regular,diffuse;
    PxArray<ParticleSlice> slices;
    bool pending=false,changed=false;
    bool attach(ParticleLink&,PxParticleBuffer&,const PxVulkanParticleViews&,PxArray<ParticleLink*>&);
    ParticleLink& at(PxU32 i) const
    {
        return *(i<regular.size()?regular[i]:diffuse[i-regular.size()]);
    }
public:
    const bool* sceneGuard=nullptr;
    explicit ParticleBindings(Context& context) : ctx(context),simulation(context),spray(context) {}
    ~ParticleBindings();
    Context& context() const { return ctx; }
    bool sceneCapacity(PxU32& capacity,PxU32* active=nullptr,PxU32* diffuseLimit=nullptr) const;
    bool add(PxParticleBuffer&);
    bool remove(PxParticleBuffer&);
    PxU32 size() const { return regular.size()+diffuse.size(); }
    bool recordMain(VkCommandBuffer,const ParticleStep&);
    bool prepare(VkCommandBuffer,const ParticleStep&,const ParticleBounds::Leaf*,const ParticleBounds::Input* diffuseInput=nullptr);
    bool solve(VkCommandBuffer cmd) { return pending && simulation.solve(cmd); }
    bool publish(VkCommandBuffer cmd) { return pending && simulation.publish(cmd); }
    const Buffer* committedBounds() const { return simulation.committedBounds(); }
    bool complete(bool submitted,PxU32& status);
};

// A batch borrows its systems and BP until complete(). Each entry owns one
// registered leaf in the scene's indexed cache. The caller clears shared
// status before recording, so preceding scene faults also prevent commit.
class ParticleBatch
{
    PX_NOCOPY(ParticleBatch)
    PxArray<ParticleBindings*> systems;
    Bp::BroadPhase* active=nullptr;
    VkCommandBuffer target=VK_NULL_HANDLE;
public:
    struct Entry
    {
        ParticleBindings& system;
        const ParticleStep& step;
        PxU32 leaf;
        const ParticleBounds::Input* diffuse=nullptr;
    };
    ParticleBatch()=default;
    ~ParticleBatch() { PX_ASSERT(!target); }
    bool record(VkCommandBuffer,Bp::BroadPhase&,const Buffer& cache,PxU32 leafCount,
                const Buffer& status,const Entry*,PxU32 count);
    bool recordIndependent(VkCommandBuffer,Context&,const Buffer& cache,const Buffer& status,const Entry*,PxU32);
    bool complete(bool submitted,PxU32& error);
private:
    friend class ParticleIsland;
    friend struct SceneParticles;
    bool prepareEntries(VkCommandBuffer,Context&,const Buffer&,PxU32,const Buffer&,const Entry*,PxU32,PxArray<PxU32>&);
    bool constrain(VkCommandBuffer,const Entry*,PxU32,const PxArray<PxU32>&);
    bool recordImpl(VkCommandBuffer,Context&,Bp::BroadPhase*,const Buffer&,PxU32,const Buffer&,const Entry*,PxU32);
};
}

template<> struct PxTypeInfo<vk::RegularStorage>
{
    static const char* name() { return "VulkanRegularStorage"; }
    enum { eFastTypeId=PxConcreteType::eUNDEFINED };
};
template<> struct PxTypeInfo<vk::DiffuseStorage>
{
    static const char* name() { return "VulkanDiffuseStorage"; }
    enum { eFastTypeId=PxConcreteType::eUNDEFINED };
};
}
