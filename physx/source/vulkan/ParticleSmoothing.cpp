// SPDX-License-Identifier: Apache-2.0
#include "ParticleNeighborhoodQuery.h"
#include <cmath>

namespace physx { namespace vk {
namespace
{
struct GridPush
{
    PxU32 n,capacity,width,flags,mask,limit,stage,run,src,dst;
    float cell;
};

bool positive(float x) { return x>0.f && std::isfinite(x) && std::isfinite(1.f/x); }
}

class Neighborhood final : public PxVulkanParticleNeighborhoodProvider,public PxUserAllocated
{
    ComputePass pass;
    Buffer grid,report;
    GridPush params={};
    VkBuffer source=VK_NULL_HANDLE;
    friend struct ParticleNeighborhoodQuery;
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
        particleQueryBarrier(cmd);
        vkCmdFillBuffer(cmd,grid.handle,0,8,0);
        if(active) vkCmdFillBuffer(cmd,grid.handle,4ull*params.src,4ull*((params.capacity+31)/32),0);
        particleQueryBarrier(cmd);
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
            particleQueryDispatch(cmd,pass,params,n);
            params.stage=1;
            for(params.run=1;params.run<n;params.run*=2)
            {
                PxSwap(params.src,params.dst);
                particleQueryDispatch(cmd,pass,params,n);
            }
            PxSwap(params.src,params.dst);
            params.stage=2;
            particleQueryDispatch(cmd,pass,params,n);
            params.stage=3;
            particleQueryDispatch(cmd,pass,params,1);
        }
        const VkBufferCopy region={0,0,8};
        vkCmdCopyBuffer(cmd,grid.handle,report.handle,1,&region);
        particleQueryBarrier(cmd);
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

    bool record(VkCommandBuffer cmd,ParticleNeighborhoodQuery& query)
    {
        if(!cmd) return false;
        if(!query.params.n) return true;
        if(!query.accepts(output)) return false;
        Buffer result;
        result.handle=output; result.size=16ull*capacity;
        query.bind(cmd,pass,result);
        query.params.strength=strength;
        particleQueryDispatch(cmd,pass,query.params,query.params.n);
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
        return setMaxParticles(n) && setSmoothing(value) && pass.create(code,sizeof(code),sizeof(ParticleNeighborhoodQuery::Push),4);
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
        ParticleNeighborhoodQuery query;
        return query.init(pass.ctx,capacity,v) && record(cmd,query);
    }
    bool generateSmoothedPositions(VkBuffer positions,PxVulkanParticleNeighborhoodProvider& provider,
                                   PxU32 n,float offset,VkCommandBuffer cmd) override
    {
        ParticleNeighborhoodQuery query;
        return query.init(pass.ctx,capacity,positions,provider,n,offset) && record(cmd,query);
    }
};

bool ParticleNeighborhoodQuery::init(Context& ctx,PxU32 capacity,const PxVulkanParticleSystemViews& v)
{
    const PxU64 n=v.nbParticles;
    if(v.context!=&ctx || n>capacity) return false;
    if(!n) return true;
    if(!v.status || !v.hasState || !v.maxNeighborhood || v.neighborStride!=n) return false;
    scene=&v;
    const PxU64 limit=ctx.properties.limits.maxStorageBufferRange;
    auto include=[limit](Buffer& buffer,const PxVulkanParticleRange& r,PxU64 words) {
        if(!r.buffer || (buffer.handle && buffer.handle!=r.buffer) || (r.offset&3) ||
            r.offset>limit || words>(limit-r.offset)/4 || r.bytes<4*words) return false;
        buffer.handle=r.buffer;
        buffer.size=PxMax<VkDeviceSize>(buffer.size,r.offset+4*words);
        return true;
    };
    if(!include(data,v.sortedPositionInvMass,4*n) || !include(data,v.sortedPhase,n) ||
       !include(data,v.sortedToUnsorted,n) || !include(neighbors,v.neighborCount,n) ||
       !include(neighbors,v.neighborIndices,n*v.maxNeighborhood)) return false;
    status.handle=v.status; status.size=4;
    params={v.nbParticles,0,PxU32(v.sortedPositionInvMass.offset/4),PxU32(v.sortedPhase.offset/4),
        PxU32(v.sortedToUnsorted.offset/4),PxU32(v.neighborCount.offset/4),PxU32(v.neighborIndices.offset/4),
        v.neighborStride,v.particleContactDistance,v.particleContactDistanceInv,v.particleContactDistanceSq,0,0,0,v.nbParticles};
    return positive(params.distance) && positive(params.distanceSq) && positive(params.invDistance);
}

bool ParticleNeighborhoodQuery::init(Context& ctx,PxU32 capacity,VkBuffer positions,
    PxVulkanParticleNeighborhoodProvider& provider,PxU32 n,float offset)
{
    auto& neighborhood=static_cast<Neighborhood&>(provider);
    const auto& g=neighborhood.params;
    const PxU32 extent=(g.flags&2)?g.capacity:n;
    const float distance=2.f*offset;
    if(!positions || neighborhood.source!=positions || &ctx!=&neighborhood.pass.ctx ||
       n!=g.n || extent>capacity || !positive(distance)) return false;
    if(!n) return true;
    // The factory recommends cell == distance. A standalone caller
    // may supply a finer grid, so include all intersecting cells.
    const double radius=std::ceil(double(distance)/double(g.cell));
    params={n,0,0,0,0,0,g.src,0,distance,1.f/distance,distance*distance,0,
            radius>=double(PX_MAX_U32)?PX_MAX_U32:PxU32(radius),0,n};
    data.handle=positions; data.size=16ull*extent;
    neighbors.handle=neighborhood.grid.handle; neighbors.size=neighborhood.grid.size;
    status.handle=neighbors.handle; status.size=4;
    return positive(params.distanceSq) && positive(params.invDistance);
}

bool ParticleNeighborhoodQuery::accepts(VkBuffer output) const
{
    if(!output || output==status.handle || output==data.handle || output==neighbors.handle) return false;
    return !scene || (output!=scene->positionInvMass.buffer && output!=scene->velocity.buffer &&
        output!=scene->phase.buffer && output!=scene->groupMaterials.buffer && output!=scene->materials.buffer);
}

void ParticleNeighborhoodQuery::bind(VkCommandBuffer cmd,ComputePass& pass,const Buffer& result) const
{
    const Buffer* buffers[]={&status,&data,&neighbors,&result};
    pass.updateBindings(buffers,4);
    pass.bind(cmd);
    particleQueryBarrier(cmd);
}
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
