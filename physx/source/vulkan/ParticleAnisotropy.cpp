// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanAnisotropy.h"
#include "ParticleNeighborhoodQuery.h"
#include <cmath>

namespace physx { namespace vk {
class Anisotropy final : public PxVulkanAnisotropyGenerator,public PxUserAllocated
{
    ComputePass covariance,axes;
    Buffer host[3],scratch;
    VkBuffer output[3]={};
    PxU32 capacity=0,externalCapacity=0;
    bool enabled=true;
    float scale=1.f,minimum=.1f,maximum=2.f;
    struct AxisPush
    {
        PxU32 length,width;
        float scale,minRadius,maxRadius;
    };

    bool record(VkCommandBuffer cmd,ParticleNeighborhoodQuery& query)
    {
        if(!cmd || minimum>maximum) return false;
        auto& p=query.params;
        if(!p.n) return true;
        if(!std::isfinite(maximum*p.distance)) return false;
        Buffer result[3];
        for(PxU32 j=0;j<3;++j)
        {
            if(!query.accepts(output[j])) return false;
            result[j].handle=output[j];
            result[j].size=16ull*capacity;
        }

        // Vulkan 1.2 guarantees only four storage buffers per compute
        // stage. Keep all nine rounded entries and the scatter index in
        // a reusable tile. Tile boundaries do not partition neighbors.
        const PxU32 tile=PxMin(p.n,covariance.ctx.properties.limits.maxStorageBufferRange/40);
        if(scratch.size<40ull*tile)
        {
            Buffer next;
            if(!next.create(covariance.ctx,40ull*tile,false)) return false;
            scratch.destroy(covariance.device);
            scratch=next;
        }
        const Buffer* outputs[]={&scratch,&result[0],&result[1],&result[2]};
        axes.updateBindings(outputs,4);
        query.bind(cmd,covariance,scratch);
        for(p.first=0;p.first<p.n;p.first+=p.length)
        {
            p.length=PxMin(tile,p.n-p.first);
            if(p.first) covariance.bind(cmd);
            particleQueryDispatch(cmd,covariance,p,p.length);
            AxisPush a={p.length,0,scale,minimum*p.distance,maximum*p.distance};
            axes.bind(cmd);
            particleQueryDispatch(cmd,axes,a,p.length);
        }
        return true;
    }

    bool allocateHost(PxU32 n)
    {
        if(host[0].size>=16ull*n) return true;
        Buffer next[3];
        for(auto& b:next)
            if(!b.create(covariance.ctx,16ull*n,true,false,true))
            {
                for(auto& allocated:next) allocated.destroy(covariance.device);
                return false;
            }
        for(PxU32 j=0;j<3;++j)
        {
            host[j].destroy(covariance.device);
            host[j]=next[j];
            output[j]=host[j].handle;
        }
        externalCapacity=0;
        return true;
    }
    static bool assign(float& target,float value)
    {
        if(!std::isfinite(value) || value<0.f) return false;
        target=value;
        return true;
    }
public:
    explicit Anisotropy(Context& context):covariance(context),axes(context) {}
    ~Anisotropy() override
    {
        scratch.destroy(covariance.device);
        for(auto& b:host) b.destroy(covariance.device);
    }
    bool init(PxU32 n,float value,float low,float high)
    {
        static const PxU32 first[]={
#include "ParticleCovariance.inl"
        };
        static const PxU32 second[]={
#include "ParticleAnisotropy.inl"
        };
        return setMaxParticles(n) && setAnisotropyScale(value) && setAnisotropyMin(low) &&
               setAnisotropyMax(high) && low<=high &&
               covariance.create(first,sizeof(first),sizeof(ParticleNeighborhoodQuery::Push),4) &&
               axes.create(second,sizeof(second),sizeof(AxisPush),4);
    }
    void release() override { PX_DELETE_THIS; }
    void setEnabled(bool value) override { enabled=value; }
    bool isEnabled() const override { return enabled; }
    bool setAnisotropyMax(float value) override { return assign(maximum,value); }
    bool setAnisotropyMin(float value) override { return assign(minimum,value); }
    bool setAnisotropyScale(float value) override { return assign(scale,value); }
    PxU32 getMaxParticles() const override { return capacity; }
    bool setMaxParticles(PxU32 n) override
    {
        if(!n || n>covariance.ctx.properties.limits.maxStorageBufferRange/16 ||
           (externalCapacity && n>externalCapacity) || (host[0].handle && !allocateHost(n))) return false;
        capacity=n;
        return true;
    }
    bool setResultBufferHost() override { return allocateHost(capacity); }
    const PxVec4* getAnisotropyHost(PxU32 j) const override
    {
        return j<3?static_cast<const PxVec4*>(host[j].mapped):nullptr;
    }
    bool setResultBufferDevice(VkBuffer q1,VkBuffer q2,VkBuffer q3,PxU32 size) override
    {
        if(!q1 || !q2 || !q3 || size<capacity || q1==q2 || q1==q3 || q2==q3) return false;
        for(const auto& b:host) if(b.handle==q1 || b.handle==q2 || b.handle==q3) return false;
        for(auto& b:host) b.destroy(covariance.device);
        output[0]=q1; output[1]=q2; output[2]=q3;
        externalCapacity=size;
        return true;
    }
    VkBuffer getAnisotropyDeviceBuffer(PxU32 j) const override { return j<3?output[j]:VK_NULL_HANDLE; }
    bool onBegin(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onAdvance(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return true; }
    bool onPostSolve(const PxVulkanParticleSystemViews& v,VkCommandBuffer cmd) override
    {
        return generateAnisotropy(v,cmd);
    }
    bool generateAnisotropy(const PxVulkanParticleSystemViews& v,VkCommandBuffer cmd) override
    {
        ParticleNeighborhoodQuery query;
        return query.init(covariance.ctx,capacity,v) && record(cmd,query);
    }
    bool generateAnisotropy(VkBuffer positions,PxVulkanParticleNeighborhoodProvider& provider,
                            PxU32 n,float offset,VkCommandBuffer cmd) override
    {
        ParticleNeighborhoodQuery query;
        return query.init(covariance.ctx,capacity,positions,provider,n,offset) && record(cmd,query);
    }
};
} }

physx::PxVulkanAnisotropyGenerator* physx::PxCreateVulkanAnisotropyGenerator(
    PxVulkanContext& context,PxU32 maxParticles,PxReal scale,PxReal low,PxReal high)
{
    auto* generator=PX_NEW(vk::Anisotropy)(static_cast<vk::Context&>(context));
    if(generator && !generator->init(maxParticles,scale,low,high)) { generator->release(); return nullptr; }
    return generator;
}
