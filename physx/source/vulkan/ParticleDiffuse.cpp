// SPDX-License-Identifier: Apache-2.0
#include "ParticleDiffuse.h"
#include "ParticleSimulation.h"
#include <cmath>

namespace physx { namespace vk {
struct ParticleDiffuse::Push
{
    PxU32 stage,width,n,d;
    PxU32 x,y,z,potentials;
    PxU32 activeCount,source,first,oldCount;
    PxU32 outputBase,limit,index,scratch;
    float cell,radius,dt,rest;
    float gx,gy,gz,maxSpeed;
    float threshold,lifetime,air,bubble;
    float buoyancy,kinetic,pressure,divergence;
};

namespace {
void transferBarrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

ParticleDiffuse::~ParticleDiffuse()
{
    state.destroy(device);
    metadata.destroy(device);
    work.destroy(device);
    counts.destroy(device);
}

bool ParticleDiffuse::reserve(Buffer& buffer,PxU64 words,bool host)
{
    if(!words || words>ctx.properties.limits.maxStorageBufferRange/4) return false;
    if(buffer.size>=4*words) return true;
    Buffer replacement;
    if(!replacement.create(ctx,4*words,host)) return false;
    buffer.destroy(device);
    buffer=replacement;
    return true;
}

bool ParticleDiffuse::gather(VkCommandBuffer target,const ParticleGrid& grid)
{
    static_assert(sizeof(Push)==128,"Diffuse constants must fit the Vulkan minimum");
    const PxU32 num=slices.size();
    if(!num || !target) return false;
    PxU64 live=0,possible=0,temporary=0,maximum=0;
    for(const auto& s:slices)
    {
        const auto& m=s.params;
        const float values[]={m.threshold,m.lifetime,m.airDrag,m.bubbleDrag,m.buoyancy,
                              m.kineticEnergyWeight,m.pressureWeight,m.divergenceWeight,m.collisionDecay};
        for(float v:values) if(!std::isfinite(v)) return false;
        const PxU64 total=PxU64(s.oldCount)+s.active;
        const PxU64 bytes=16ull*PxMax(s.oldCount,s.limit);
        if(!s.positions.handle || !s.velocities.handle || s.positions.handle==s.velocities.handle ||
           bytes>s.positions.size || bytes>s.velocities.size || total>PX_MAX_U32 ||
           s.source>grid.capacity || s.active>grid.capacity-s.source) return false;
        maximum+=PxMax(s.oldCount,s.limit);
        live+=s.oldCount;
        possible+=PxMin<PxU64>(s.limit,total);
        temporary=PxMax(temporary,total+s.active+(total+127)/128);
    }
    // Shrinking a limit never truncates the input to prediction. Allocate
    // only the reachable output footprint (at most one birth per source).
    const PxU64 d=PxMax<PxU64>(1,PxMax(live,possible));
    // Grow geometrically up to the configured limit to avoid allocating
    // a new pair of buffers on every emission frame. Never round down d.
    PxU64 allocation=d;
    const PxU64 previous=state.size/80;
    if(previous<d)
    {
        const PxU64 growth=PxMin(maximum,previous+previous/2);
        if(growth<=ctx.properties.limits.maxStorageBufferRange/80) allocation=PxMax(d,growth);
    }
    if(!reserve(state,20*allocation) || !reserve(metadata,1) ||
       !reserve(work,PxMax<PxU64>(4+3*allocation,1028ull+num+temporary)) || !reserve(counts,num,true)) return false;
    stride=PxU32(d);
    if(outputs.size()<num)
    {
        static const PxU32 code[]={
#include "ParticleDiffuse.inl"
        };
        PxArray<VkDescriptorSet> next;
        if(!next.resize(num) || !create(code,sizeof(code),sizeof(Push),4,next.begin(),num)) return false;
        outputs.swap(next);
    }
    transferBarrier(target);
    const PxU32 active=PxU32(live);
    vkCmdUpdateBuffer(target,metadata.handle,0,4,&active);
    vkCmdFillBuffer(target,work.handle,0,16,0);
    PxU32 first=0;
    for(PxU32 i=0;i<num;++i)
    {
        const auto& s=slices[i];
        const Buffer* bindings[]={&s.positions,&s.velocities,&state,&work};
        updateBindings(bindings,4,outputs[i]);
        if(!s.oldCount) continue;
        VkBufferCopy region={0,16ull*first,16ull*s.oldCount};
        vkCmdCopyBuffer(target,s.positions.handle,state.handle,1,&region);
        region.dstOffset+=16ull*stride;
        vkCmdCopyBuffer(target,s.velocities.handle,state.handle,1,&region);
        first+=s.oldCount;
    }
    ParticleGrid g=grid;
    g.capacity=stride;
    g.flags=ParticleGrid::eDIFFUSE;
    // Without shape contacts, each lane can gather its original particle
    // directly. Advection traverses the sorted *primary* grid.
    return prediction.record(target,g,state,metadata,work);
}

void ParticleDiffuse::dispatch(VkCommandBuffer target,Push& p,PxU32 stage,PxU32 groups)
{
    if(!groups) return;
    const PxU32 rows=(groups+65534)/65535;
    p.stage=(p.stage&~7u)|stage;
    p.width=(groups+rows-1)/rows;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,p.width,rows,1);
}

void ParticleDiffuse::solve(VkCommandBuffer target,const ParticleStep& step,const Buffer& ordered,const Buffer& fluid)
{
    const Buffer* streams[]={&ordered,&fluid,&state,&work};
    updateBindings(streams,4);
    bind(target);
    const auto& g=step.grid;
    Push p={};
    p.stage=(step.fullAdvection?8u:0u)|(step.fluid.disabled?16u:0u);
    p.n=g.capacity;
    p.d=stride;
    p.x=g.x; p.y=g.y; p.z=g.z;
    p.potentials=4+4*g.groups+4*g.capacity;
    p.scratch=1028+slices.size();
    p.cell=g.cell; p.radius=step.fluid.radius; p.dt=g.dt; p.rest=step.shapeRestOffset;
    p.gx=g.gx; p.gy=g.gy; p.gz=g.gz; p.maxSpeed=step.motion.maxVelocity;
    dispatch(target,p,0,8);
    for(PxU32 i=0;i<slices.size();++i)
    {
        const auto& s=slices[i];
        const auto& m=s.params;
        p.index=i; p.source=s.source; p.activeCount=s.active;
        p.oldCount=s.oldCount; p.limit=s.limit;
        p.threshold=m.threshold; p.lifetime=m.lifetime;
        p.air=m.airDrag; p.bubble=m.bubbleDrag; p.buoyancy=m.buoyancy;
        p.kinetic=m.kineticEnergyWeight; p.pressure=m.pressureWeight; p.divergence=m.divergenceWeight;
        const PxU32 tiles=(s.active+s.oldCount+127)/128;
        dispatch(target,p,1,tiles);
        dispatch(target,p,2,1);
        dispatch(target,p,3,tiles);
        p.first+=s.oldCount;
        p.outputBase+=PxMin(s.limit,s.active+s.oldCount);
    }
    dispatch(target,p,4,1);
}

void ParticleDiffuse::publish(VkCommandBuffer target,const Buffer& status)
{
    // All systems have merged errors before any user storage is touched.
    transferBarrier(target);
    const VkBufferCopy result={0,8,4},sizes={4*1028,0,4ull*slices.size()};
    vkCmdCopyBuffer(target,status.handle,work.handle,1,&result);
    vkCmdCopyBuffer(target,work.handle,counts.handle,1,&sizes);
    Push p={};
    p.d=stride;
    for(PxU32 i=0;i<slices.size();++i)
    {
        const auto& s=slices[i];
        const PxU32 reachable=PxMin(s.limit,s.oldCount+s.active);
        bind(target,outputs[i]);
        p.index=i;
        dispatch(target,p,5,(reachable+127)/128);
        p.outputBase+=reachable;
    }
}
} }
