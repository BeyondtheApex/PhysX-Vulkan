// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanSmoothing.h"
#include "ComputePass.h"
#include <cmath>

namespace physx { namespace vk {
namespace
{
struct GridPush
{
    PxU32 n,capacity,width,flags,mask,limit,stage,run,src,dst;
    float cell;
};

struct SmoothPush
{
    PxU32 n,width,points,phase,original,counts,indices,stride;
    float distance,invDistance,distanceSq,strength;
    PxU32 radius;
};

void barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
}

template<class Push>
void dispatch(VkCommandBuffer cmd,ComputePass& pass,Push& params,PxU32 n)
{
    const PxU32 blocks=(n+127)/128,rows=(blocks+65534)/65535,width=(blocks+rows-1)/rows;
    params.width=128*width;
    vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,width,rows,1);
    barrier(cmd);
}

bool positive(float x) { return x>0.f && std::isfinite(x) && std::isfinite(1.f/x); }
}

class Neighborhood final : public PxVulkanParticleNeighborhoodProvider,public PxUserAllocated
{
    ComputePass pass;
    Buffer grid,report;
    GridPush params={};
    VkBuffer source=VK_NULL_HANDLE;
    friend class Smoothing;
public:
    explicit Neighborhood(Context& context):pass(context) {}
    ~Neighborhood() override
    {
        grid.destroy(pass.device);
        report.destroy(pass.device);
    }
    void release() override { PX_DELETE_THIS; }
    bool init(PxU32 capacity,float cellSize,PxU32 limit)
    {
        static const PxU32 code[]={
#include "ParticleNeighborhood.inl"
        };
        return setCellProperties(limit,cellSize) && setMaxParticles(capacity) &&
            report.create(pass.ctx,8,true) && pass.create(code,sizeof(code),sizeof(params),4);
    }
    PxU32 getMaxParticles() const override { return params.capacity; }
    PxU32 getMaxGridCells() const override { return params.limit; }
    float getCellSize() const override { return params.cell; }
    bool setCellProperties(PxU32 limit,float size) override
    {
        if(!limit || !positive(size)) return false;
        params.limit=limit;
        params.cell=size;
        source=VK_NULL_HANDLE;
        return true;
    }
    bool setMaxParticles(PxU32 capacity) override
    {
        if(!capacity || capacity>(pass.ctx.properties.limits.maxStorageBufferRange-8)/32) return false;
        if(capacity==params.capacity) return true;
        Buffer replacement;
        if(!replacement.create(pass.ctx,8+32ull*capacity,false)) return false;
        grid.destroy(pass.device);
        grid=replacement;
        params.capacity=capacity;
        source=VK_NULL_HANDLE;
        return true;
    }
    PxU32 getStatus() const override { return source?static_cast<const PxU32*>(report.mapped)[0]:PX_MAX_U32; }
    PxU32 getNumGridCellsInUse() const override { return source?static_cast<const PxU32*>(report.mapped)[1]:0; }
    bool buildNeighborhood(VkBuffer positions,PxU32 n,VkCommandBuffer cmd,VkBuffer phases,
                           PxU32 mask,VkBuffer active) override
    {
        source=VK_NULL_HANDLE;
        if(!cmd || !positions || n>params.capacity) return false;
        source=positions;
        params.n=n;
        params.mask=mask;
        params.flags=(phases?1u:0u)|(active?2u:0u);
        const PxU64 extent=active?params.capacity:n;
        params.src=2+4*params.capacity;
        params.dst=2;
        barrier(cmd);
        vkCmdFillBuffer(cmd,grid.handle,0,8,0);
        if(active) vkCmdFillBuffer(cmd,grid.handle,4ull*params.src,4ull*((params.capacity+31)/32),0);
        barrier(cmd);
        if(n)
        {
            Buffer pos,phase,indices;
            pos.handle=positions; pos.size=16*extent;
            phase.handle=phases; phase.size=4*extent;
            indices.handle=active; indices.size=4ull*n;
            const Buffer* buffers[]={&pos,phases?&phase:&pos,active?&indices:&pos,&grid};
            pass.updateBindings(buffers,4);
            pass.bind(cmd);
            params.stage=0;
            dispatch(cmd,pass,params,n);
            params.stage=1;
            for(params.run=1;params.run<n;params.run*=2)
            {
                PxSwap(params.src,params.dst);
                dispatch(cmd,pass,params,n);
            }
            PxSwap(params.src,params.dst);
            params.stage=2;
            dispatch(cmd,pass,params,n);
            params.stage=3;
            dispatch(cmd,pass,params,1);
        }
        const VkBufferCopy region={0,0,8};
        vkCmdCopyBuffer(cmd,grid.handle,report.handle,1,&region);
        barrier(cmd);
        return true;
    }
};

class Smoothing final : public PxVulkanSmoothedPositionGenerator,public PxUserAllocated
{
    ComputePass pass;
    Buffer host;
    VkBuffer output=VK_NULL_HANDLE;
    PxU32 capacity=0,externalCapacity=0;
    float strength=0.f;
    bool enabled=true;

    bool record(VkCommandBuffer cmd,SmoothPush& params,VkBuffer status,const Buffer& data,const Buffer& neighbors)
    {
        if(!cmd || !status || !output || output==status || output==data.handle || output==neighbors.handle ||
            !positive(params.distance) || !positive(params.distanceSq) || !positive(params.invDistance)) return false;
        Buffer error,result;
        error.handle=status; error.size=4;
        result.handle=output; result.size=16ull*capacity;
        const Buffer* buffers[]={&error,&data,&neighbors,&result};
        pass.updateBindings(buffers,4);
        pass.bind(cmd);
        params.strength=strength;
        barrier(cmd);
        dispatch(cmd,pass,params,params.n);
        return true;
    }
public:
    explicit Smoothing(Context& context):pass(context) {}
    ~Smoothing() override { host.destroy(pass.device); }
    void release() override { PX_DELETE_THIS; }
    bool init(PxU32 n,float value)
    {
        static const PxU32 code[]={
#include "ParticleSmoothing.inl"
        };
        return setMaxParticles(n) && setSmoothing(value) && pass.create(code,sizeof(code),sizeof(SmoothPush),4);
    }
    void setEnabled(bool value) override { enabled=value; }
    bool isEnabled() const override { return enabled; }
    bool setSmoothing(float value) override
    {
        if(!std::isfinite(value)) return false;
        strength=value;
        return true;
    }
    PxU32 getMaxParticles() const override { return capacity; }
    bool setMaxParticles(PxU32 n) override
    {
        if(!n || n>pass.ctx.properties.limits.maxStorageBufferRange/16 || (externalCapacity && n>externalCapacity))
            return false;
        if(host.handle && 16ull*n>host.size)
        {
            Buffer replacement;
            if(!replacement.create(pass.ctx,16ull*n,true,false,true)) return false;
            host.destroy(pass.device);
            host=replacement;
            output=host.handle;
        }
        capacity=n;
        return true;
    }
    bool setResultBufferHost() override
    {
        if(!host.handle && !host.create(pass.ctx,16ull*capacity,true,false,true)) return false;
        externalCapacity=0;
        output=host.handle;
        return true;
    }
    const PxVec4* getSmoothedPositionsHost() const override { return static_cast<const PxVec4*>(host.mapped); }
    bool setResultBufferDevice(VkBuffer buffer,PxU32 size) override
    {
        if(!buffer || buffer==host.handle || size<capacity) return false;
        host.destroy(pass.device);
        output=buffer;
        externalCapacity=size;
        return true;
    }
    VkBuffer getSmoothedPositionsDeviceBuffer() const override { return output; }

    bool onBegin(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onAdvance(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onPostSolve(const PxVulkanParticleSystemViews& v,VkCommandBuffer cmd) override
    {
        return generateSmoothedPositions(v,cmd);
    }
    bool generateSmoothedPositions(const PxVulkanParticleSystemViews& v,VkCommandBuffer cmd) override
    {
        const PxU64 n=v.nbParticles;
        if(!cmd || v.context!=&pass.ctx || n>capacity) return false;
        if(!n) return true;
        if(!v.hasState || !v.maxNeighborhood || v.neighborStride!=n) return false;
        if(output==v.positionInvMass.buffer || output==v.velocity.buffer || output==v.phase.buffer ||
           output==v.groupMaterials.buffer || output==v.materials.buffer) return false;
        Buffer ordered,contacts;
        const PxU64 limit=pass.ctx.properties.limits.maxStorageBufferRange;
        auto include=[limit](Buffer& buffer,const PxVulkanParticleRange& r,PxU64 words) {
            if(!r.buffer || (buffer.handle && buffer.handle!=r.buffer) || (r.offset&3) ||
                r.offset>limit || words>(limit-r.offset)/4 || r.bytes<4*words) return false;
            buffer.handle=r.buffer;
            buffer.size=PxMax<VkDeviceSize>(buffer.size,r.offset+4*words);
            return true;
        };
        if(!include(ordered,v.sortedPositionInvMass,4*n) || !include(ordered,v.sortedPhase,n) ||
           !include(ordered,v.sortedToUnsorted,n) || !include(contacts,v.neighborCount,n) ||
           !include(contacts,v.neighborIndices,n*v.maxNeighborhood)) return false;
        SmoothPush p={v.nbParticles,0,PxU32(v.sortedPositionInvMass.offset/4),PxU32(v.sortedPhase.offset/4),
            PxU32(v.sortedToUnsorted.offset/4),PxU32(v.neighborCount.offset/4),PxU32(v.neighborIndices.offset/4),
            v.neighborStride,v.particleContactDistance,v.particleContactDistanceInv,v.particleContactDistanceSq,0,0};
        return record(cmd,p,v.status,ordered,contacts);
    }
    bool generateSmoothedPositions(VkBuffer positions,PxVulkanParticleNeighborhoodProvider& provider,
                                   PxU32 n,float offset,VkCommandBuffer cmd) override
    {
        auto& neighborhood=static_cast<Neighborhood&>(provider);
        const auto& g=neighborhood.params;
        const PxU32 extent=(g.flags&2)?g.capacity:n;
        const float distance=2.f*offset;
        if(!positions || neighborhood.source!=positions || &pass.ctx!=&neighborhood.pass.ctx ||
           n!=g.n || extent>capacity || !cmd || !positive(distance)) return false;
        if(!n) return true;
        // The factory recommends cell == distance. A standalone caller
        // may supply a finer grid, so include all intersecting cells.
        const double radius=std::ceil(double(distance)/double(g.cell));
        SmoothPush p={n,0,0,0,0,0,g.src,0,distance,1.f/distance,distance*distance,0,
                      radius>=double(PX_MAX_U32)?PX_MAX_U32:PxU32(radius)};
        Buffer data;
        data.handle=positions; data.size=16ull*extent;
        return record(cmd,p,neighborhood.grid.handle,data,neighborhood.grid);
    }
};
} }

physx::PxVulkanSmoothedPositionGenerator* physx::PxCreateVulkanSmoothedPositionGenerator(
    PxVulkanContext& context,PxU32 maxParticles,PxReal strength)
{
    auto* generator=PX_NEW(vk::Smoothing)(static_cast<vk::Context&>(context));
    if(generator && !generator->init(maxParticles,strength)) { generator->release(); return nullptr; }
    return generator;
}

physx::PxVulkanParticleNeighborhoodProvider* physx::PxCreateVulkanParticleNeighborhoodProvider(
    PxVulkanContext& context,PxU32 maxParticles,PxReal offset,PxU32 maxGridCells)
{
    auto* provider=PX_NEW(vk::Neighborhood)(static_cast<vk::Context&>(context));
    if(provider && !provider->init(maxParticles,2.f*offset,maxGridCells)) { provider->release(); return nullptr; }
    return provider;
}
