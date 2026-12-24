// SPDX-License-Identifier: Apache-2.0
#include "ParticleBindings.h"
#include "BpBroadPhase.h"
#include "foundation/PxSort.h"

namespace physx { namespace vk {
namespace {
constexpr PxU32 mainFlags=PxParticleBufferFlag::eUPDATE_POSITION|
    PxParticleBufferFlag::eUPDATE_VELOCITY|PxParticleBufferFlag::eUPDATE_PHASE;

void clear(ParticleLink& link)
{
    link.owner=nullptr;
    link.buffer=nullptr;
    link.start.store(0,std::memory_order_relaxed);
    link.busy=false;
}
}

bool ParticleLink::sceneLocked() const
{
    if(!owner || !owner->sceneGuard || !*owner->sceneGuard) return false;
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Particle buffer belongs to a running scene.");
    return true;
}

bool ParticleLink::writable() const
{
    if(sceneLocked()) return false;
    if(!busy) return true;
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
        "Particle buffer has an outstanding Vulkan simulation submission.");
    return false;
}

bool ParticleLink::detach()
{
    return writable() && (!owner || owner->remove(*buffer));
}

ParticleBindings::~ParticleBindings()
{
    PX_ASSERT(!pending);
    for(PxU32 i=0;i<size();++i) clear(at(i));
}

bool ParticleBindings::attach(ParticleLink& link,PxParticleBuffer& buffer,const PxVulkanParticleViews& views,
                              PxArray<ParticleLink*>& list)
{
    if(pending || link.owner || views.context!=&ctx || !list.pushBack(&link)) return false;
    changed=true;
    link.index=list.size()-1;
    link.owner=this;
    link.buffer=&buffer;
    link.flags|=mainFlags;
    return true;
}

bool ParticleBindings::sceneCapacity(PxU32& capacity,PxU32* active,PxU32* diffuseLimit) const
{
    PxU64 total=0,live=0,limit=0;
    for(PxU32 i=0;i<size();++i)
    {
        const PxParticleBuffer& user=*at(i).buffer;
        limit+=at(i).diffuseLimit;
        total+=user.getMaxParticles();
        live+=user.getNbActiveParticles();
    }
    if(total>PX_MAX_U32 || limit>PX_MAX_U32) return false;
    if(diffuseLimit) *diffuseLimit=PxU32(limit);
    capacity=PxU32(total);
    if(active) *active=PxU32(live);
    return true;
}

bool ParticleBindings::add(PxParticleBuffer& buffer)
{
    if(auto* b=buffer.is<RegularStorage>()) return attach(b->link,buffer,b->getVulkanViews(),regular);
    if(auto* b=buffer.is<DiffuseStorage>()) return attach(b->link,buffer,b->getVulkanViews(),diffuse);
    return false;
}

bool ParticleBindings::remove(PxParticleBuffer& buffer)
{
    if(pending) return false;
    auto* a=buffer.is<RegularStorage>();
    auto* b=buffer.is<DiffuseStorage>();
    if(!a && !b) return false;
    auto& list=a?regular:diffuse;
    auto& link=a?a->link:b->link;
    if(link.owner!=this) return false;
    const PxU32 index=link.index;
    list.replaceWithLast(index);
    if(index<list.size()) list[index]->index=index;
    clear(link);
    changed=true;
    return true;
}

bool ParticleBindings::recordMain(VkCommandBuffer cmd,const ParticleStep& step)
{
    if(!prepare(cmd,step,nullptr)) return false;
    if(solve(cmd) && publish(cmd)) return true;
    PxU32 ignored;
    complete(false,ignored);
    return false;
}

bool ParticleBindings::prepare(VkCommandBuffer cmd,const ParticleStep& step,
    const ParticleBounds::Leaf* leaf,const ParticleBounds::Input* diffuseInput)
{
    if(predicted)
    {
        // The same command buffer was submitted and fenced before scene
        // broad phase. Keep its gathered data and refresh only solve inputs.
        auto& sim=simulation;
        if(!pending || !leaf || cmd!=sim.recording || sim.prepared.views!=step.views ||
           !sim.transfers[sim.next].resume(cmd,leaf->status,slices.begin(),size())) return false;
        auto& p=sim.prepared;
        p.motion=step.motion;
        p.iterations=step.iterations;
        p.primitives=step.primitives;
        p.diffusePrimitives=step.diffusePrimitives;
        p.constraints=step.constraints;
        sim.sceneStatus=leaf->status;
        predicted=false;
        return true;
    }
    if(pending || !slices.resize(size()) || !spray.slices.reserve(diffuse.size())) return false;
    spray.slices.clear();
    PxU32 first=0;
    bool potentials=false;
    for(PxU32 i=0;i<size();++i)
    {
        ParticleLink& link=at(i);
        if(changed)
        {
            link.flags|=mainFlags;
            if(i>=regular.size()) link.flags|=PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM;
        }
        PxParticleBuffer& b=*link.buffer;
        const PxVulkanParticleViews v=i<regular.size()?static_cast<RegularStorage&>(b).getVulkanViews()
                                                      :static_cast<DiffuseStorage&>(b).getVulkanViews();
        const PxU32 n=b.getMaxParticles();
        const VkDeviceSize bytes=16ull*n;
        slices[i]={b.getUniqueId(),n,b.getNbActiveParticles(),link.flags&mainFlags,
                   {v.positionInvMass,VK_NULL_HANDLE,bytes},{v.velocity,VK_NULL_HANDLE,bytes},
                   {v.phase,VK_NULL_HANDLE,4ull*n},{}};
        link.diffuseSlot=PX_MAX_U32;
        const PxU32 alive=link.diffuseCount.load();
        if(!diffuseInput && (link.diffuseLimit || alive))
        {
            const auto& user=static_cast<DiffuseStorage&>(b);
            const VkDeviceSize d=16ull*user.getMaxDiffuseParticles();
            if(link.diffuseLimit) potentials=true;
            link.diffuseSlot=spray.slices.size();
            spray.slices.pushBack(DiffuseSlice{{v.diffusePositionLife,VK_NULL_HANDLE,d},
                {v.diffuseVelocity,VK_NULL_HANDLE,d},user.getDiffuseParticleParams(),
                first,b.getNbActiveParticles(),alive,link.diffuseLimit});
        }
        first+=b.getNbActiveParticles();
    }
    if(spray.slices.size())
    {
        ParticleStep configured=step;
        configured.diffuse=&spray;
        configured.fluid.potentials|=potentials;
        if(!spray.gather(cmd,step.grid)) return false;
        const auto input=spray.input();
        if(!simulation.prepare(cmd,configured,slices.begin(),size(),leaf,&input)) return false;
    }
    else if(!simulation.prepare(cmd,step,slices.begin(),size(),leaf,diffuseInput)) return false;
    for(PxU32 i=0;i<size();++i)
    {
        ParticleLink& link=at(i);
        link.busy=true;
        // A new raiseFlags during flight must survive even if it targets
        // the same attribute. Return these bits on cancellation or error.
        link.pendingDiffuseParams=i>=regular.size() && (link.flags&PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM)!=0;
        if(link.pendingDiffuseParams) link.flags&=~PxU32(PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM);
        link.flags&=~slices[i].flags;
    }
    pending=true;
    return true;
}

bool ParticleBindings::complete(bool submitted,PxU32& status)
{
    if(!pending) return false;
    pending=predicted=false;
    const bool success=simulation.complete(submitted,status);
    if(success) changed=false;
    for(PxU32 i=0;i<size();++i)
    {
        ParticleLink& link=at(i);
        link.busy=false;
        if(success)
        {
            link.start.store(simulation.committed()->offset(i),std::memory_order_relaxed);
            if(link.diffuseSlot!=PX_MAX_U32) link.diffuseCount=spray.count(link.diffuseSlot);
        }
        else
        {
            if(link.pendingDiffuseParams) link.flags|=PxParticleBufferFlag::eUPDATE_DIFFUSE_PARAM;
            link.flags|=slices[i].flags;
        }
        link.pendingDiffuseParams=false;
    }
    return success;
}
bool ParticleBatch::record(VkCommandBuffer cmd,Bp::BroadPhase& bp,const Buffer& cache,PxU32 leafCount,
    const Buffer& status,const Entry* entries,PxU32 count)
{
    return recordImpl(cmd,sceneDevice(bp),&bp,cache,leafCount,status,entries,count);
}

bool ParticleBatch::recordIndependent(VkCommandBuffer cmd,Context& ctx,const Buffer& cache,
    const Buffer& status,const Entry* entries,PxU32 count)
{
    return recordImpl(cmd,ctx,nullptr,cache,count,status,entries,count);
}

static bool planBodyGroups(const ParticleBatch::Entry* entries,PxU32 count,const Buffer& cache,
                           const Buffer& status,PxArray<PxU32>& coupled)
{
    // Keep recording order within each table. The index tie-breaker
    // makes the result independent of sort stability and buffer addresses.
    for(PxU32 i=0;i<count;++i)
    {
        if(!entries[i].step.constraints) continue;
        if(!coupled.size() && !coupled.reserve(count)) return false;
        coupled.pushBack(i);
    }
    if(!coupled.size()) return true;
    PxSort(coupled.begin(),coupled.size(),[&](PxU32 a,PxU32 b) {
        const PxU64 x=PxU64(entries[a].step.constraints->bodies.handle);
        const PxU64 y=PxU64(entries[b].step.constraints->bodies.handle);
        return x==y?a<b:x<y;
    });
    // Prevent an output stream from overwriting another system's
    // rows, source geometry, body table or publication status.
    enum Role { unique,geometry,table,surface,atlas };
    struct Use { const Buffer* buffer; Role role; };
    PxArray<Use> uses;
    if(count>(PX_MAX_U32-2)/10 || !uses.reserve(2+10*count)) return false;
    uses.pushBack(Use{&cache,unique});
    uses.pushBack(Use{&status,unique});
    for(PxU32 i=0;i<count;++i)
    {
        const auto& step=entries[i].step;
        const ParticlePrimitiveBatch* lists[]={step.primitives,step.diffusePrimitives};
        for(const auto* list:lists)
        {
            if(!list) continue;
            uses.pushBack(Use{&list->shapes,geometry});
            uses.pushBack(Use{&list->contacts,unique});
            if(list->surfaces) uses.pushBack(Use{list->surfaces,surface});
            if(list->atlas) uses.pushBack(Use{list->atlas,atlas});
        }
        if(!step.constraints) continue;
        if(!step.primitives) return false;
        uses.pushBack(Use{&step.constraints->bodies,table});
        uses.pushBack(Use{&step.constraints->rows,unique});
    }
    for(unsigned pass=0;pass<2;++pass)
    {
        auto key=[&](const Use& item) {
            return pass?PxU64(item.buffer->memory):PxU64(item.buffer->handle);
        };
        PxSort(uses.begin(),uses.size(),[&](const Use& a,const Use& b){ return key(a)<key(b); });
        for(PxU32 i=1;i<uses.size();++i)
        {
            const Use& a=uses[i-1];
            const Use& b=uses[i];
            if(key(a) && key(a)==key(b) && (a.role==unique || a.role!=b.role ||
               a.buffer->handle!=b.buffer->handle)) return false;
        }
    }
    return true;
}

bool ParticleBatch::constrain(VkCommandBuffer cmd,const Entry* entries,PxU32 count,const PxArray<PxU32>& coupled)
{
    for(PxU32 i=0;i<count;++i)
        if(!entries[i].step.constraints && !systems[i]->simulation.constrain(cmd)) return false;
    for(PxU32 first=0;first<coupled.size();)
    {
        const auto& step=entries[coupled[first]].step;
        const auto& bodies=*step.constraints;
        if(bodies.links) return false;
        PxU32 end=first+1;
        for(;end<coupled.size();++end)
        {
            const auto& other=entries[coupled[end]].step;
            const auto& batch=*other.constraints;
            if(batch.bodies.handle!=bodies.bodies.handle) break;
            if(batch.nodes!=bodies.nodes || batch.slots!=bodies.slots ||
               other.iterations.dt!=step.iterations.dt || other.iterations.updates!=step.iterations.updates ||
               other.iterations.positions!=step.iterations.positions ||
               other.motion.positionIterations!=step.motion.positionIterations) return false;
        }
        auto& leader=systems[coupled[first]]->simulation;
        if(!leader.stageBodies(cmd)) return false;
        for(PxU32 j=first;j<end;++j)
            if(!systems[coupled[j]]->simulation.beginConstraints(cmd,&leader.rigid,j+1==end)) return false;
        for(PxU32 iteration=0;iteration<step.iterations.updates;++iteration)
        {
            leader.resetBodySums(cmd);
            for(PxU32 j=first;j<end;++j)
                if(!systems[coupled[j]]->simulation.iterateConstraints(cmd,iteration)) return false;
        }
        for(PxU32 j=first;j<end;++j)
            if(!systems[coupled[j]]->simulation.endConstraints(cmd)) return false;
        first=end;
    }
    return true;
}

bool ParticleBatch::prepareEntries(VkCommandBuffer cmd,Context& ctx,const Buffer& cache,
    PxU32 leafCount,const Buffer& status,const Entry* entries,PxU32 count,PxArray<PxU32>& coupled)
{
    if(target || !cmd || !entries || !count || count>leafCount || !cache.handle || !status.handle ||
       cache.size<64ull*leafCount || status.size<4 || cache.handle==status.handle) return false;
    PxArray<PxU32> ids;
    if(!ids.resize(count) || !systems.resize(count)) return false;
    for(PxU32 i=0;i<count;++i)
    {
        if(entries[i].leaf>=leafCount || &entries[i].system.context()!=&ctx) return false;
        ids[i]=entries[i].leaf;
        systems[i]=&entries[i].system;
    }
    PxSort(ids.begin(),count);
    for(PxU32 i=1;i<count;++i) if(ids[i-1]==ids[i]) return false;
    if(!planBodyGroups(entries,count,cache,status,coupled)) return false;
    PxU32 prepared=0;
    auto abort=[&]() {
        PxU32 ignored;
        for(PxU32 i=0;i<prepared;++i) systems[i]->complete(false,ignored);
        return false;
    };
    for(;prepared<count;++prepared)
    {
        const Entry& entry=entries[prepared];
        const ParticleBounds::Leaf leaf={cache,status,entry.leaf};
        if(!entry.system.prepare(cmd,entry.step,&leaf,entry.diffuse)) return abort();
    }
    target=cmd;
    return true;
}

bool ParticleBatch::recordImpl(VkCommandBuffer cmd,Context& ctx,Bp::BroadPhase* bp,const Buffer& cache,
    PxU32 leafCount,const Buffer& status,const Entry* entries,PxU32 count)
{
    PxArray<PxU32> coupled;
    if(!prepareEntries(cmd,ctx,cache,leafCount,status,entries,count,coupled)) return false;
    auto abort=[&]() {
        PxU32 ignored;
        complete(false,ignored);
        return false;
    };
    if(bp)
    {
        if(!beginShapeQueries(*bp,cmd,cache,leafCount,status)) return abort();
        active=bp;
    }
    if(!constrain(cmd,entries,count,coupled)) return abort();
    for(auto* system:systems) if(!system->simulation.advance(cmd)) return abort();
    for(auto* system:systems) if(!system->simulation.integrate(cmd)) return abort();
    if(bp && !finishShapeQueries(*bp,cmd)) return abort();
    for(auto* system:systems) if(!system->publish(cmd)) return abort();
    return true;
}

bool ParticleBatch::complete(bool submitted,PxU32& error)
{
    if(!target) return false;
    if(active)
    {
        if(submitted) active->fetchBroadPhaseResults();
        else discardShapeQueries(*active,target);
    }
    target=VK_NULL_HANDLE;
    active=nullptr;
    bool success=true;
    error=0;
    for(auto* system:systems)
    {
        PxU32 status;
        if(!system->complete(submitted,status)) success=false;
        error|=status;
    }
    return success;
}
} }
