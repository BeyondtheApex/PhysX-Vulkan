// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleSimulation.h"
#include "PxVulkanParticleBuffer.h"

namespace physx { namespace vk {
class ParticleBindings;
struct ParticleLink
{
    ParticleBindings* owner=nullptr;
    PxParticleBuffer* buffer=nullptr;
    PxU32 flags=0,start=0,index=0;
    bool busy=false;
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
    PxU32 getFlatListStartIndex() const override { return link.start; }
    void raiseFlags(PxParticleBufferFlag::Enum value) override { link.flags|=value; }
};

using RegularStorage=BoundStorage<PxVulkanParticleBuffer>;
using DiffuseStorage=BoundStorage<PxVulkanParticleAndDiffuseBuffer>;

// Own the binding, not the user object. The main-particle part of a
// diffuse buffer comes after all regular buffers, as in createUserParticleData.
class ParticleBindings
{
    PX_NOCOPY(ParticleBindings)
    Context& ctx;
    ParticleSimulation simulation;
    PxArray<ParticleLink*> regular,diffuse;
    PxArray<ParticleSlice> slices;
    bool pending=false,changed=false;
    bool attach(ParticleLink&,PxParticleBuffer&,const PxVulkanParticleViews&,PxArray<ParticleLink*>&);
    ParticleLink& at(PxU32 i) const
    {
        return *(i<regular.size()?regular[i]:diffuse[i-regular.size()]);
    }
public:
    explicit ParticleBindings(Context& context) : ctx(context),simulation(context) {}
    ~ParticleBindings();
    bool add(PxParticleBuffer&);
    bool remove(PxParticleBuffer&);
    PxU32 size() const { return regular.size()+diffuse.size(); }
    bool recordMain(VkCommandBuffer,const ParticleStep&);
    bool prepare(VkCommandBuffer,const ParticleStep&,const ParticleBounds::Leaf*,const ParticleBounds::Input* diffuseInput=nullptr);
    bool solve(VkCommandBuffer cmd) { return pending && simulation.solve(cmd); }
    const Buffer* committedBounds() const { return simulation.committedBounds(); }
    bool complete(bool submitted,PxU32& status);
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
