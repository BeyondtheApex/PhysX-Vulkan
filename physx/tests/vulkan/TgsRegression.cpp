// SPDX-License-Identifier: Apache-2.0
#include "TgsCases.h"
#include "TgsBodies.h"
#include <limits>
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>

using namespace physx;
namespace {
struct Errors : PxErrorCallback
{
    bool failed=false;
    void reportError(PxErrorCode::Enum, const char* message, const char*, int) override
    {
        failed=true;
        std::fprintf(stderr,"%s\n",message);
    }
};

struct Inputs
{
    vk::Context& ctx;
    vk::Buffer v, r, m;
    explicit Inputs(vk::Context& owner) : ctx(owner) {}
    ~Inputs() { v.destroy(ctx.device); r.destroy(ctx.device); m.destroy(ctx.device); }
};

static bool run(vk::TgsAverage& kernel,std::istream& reference)
{
    if(!kernel.init()) return false;
    unsigned cases=0, differing=0;
    float maxAbs=0;
    for(uint32_t n:regression::sizes)
        for(uint32_t s:regression::partitions)
        {
            regression::Case c(n,s);
            const auto& p=c.p;
            const auto nv=c.velocities.size()*16, nr=c.refs.size()*4, nm=c.active.size()*4;
            Inputs input(kernel.ctx);
            if(!input.v.create(kernel.ctx,nv,true) || !input.r.create(kernel.ctx,nr,true) ||
               !input.m.create(kernel.ctx,nm,true)) return false;
            std::memcpy(input.v.mapped,c.velocities.data(),nv);
            std::memcpy(input.r.mapped,c.refs.data(),nr);
            std::memcpy(input.m.mapped,c.active.data(),nm);
            vk::AverageParams params={n,p.start,p.articulations,s,p.averageBase,p.outputBase,p.lanes};
            if(!kernel.begin() || !kernel.prepare(input.v,input.r,input.m,params)) return false;
            kernel.record(kernel.cmd);
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(kernel.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            if(!kernel.finish()) return false;
            std::vector<float> expected(nv/4);
            reference.read(reinterpret_cast<char*>(expected.data()),nv);
            reference.read(reinterpret_cast<char*>(c.active.data()),nm);
            if(!reference || std::memcmp(c.active.data(),input.m.mapped,nm) ||
               std::memcmp(c.refs.data(),input.r.mapped,nr)) return false;
            const auto* actual=static_cast<const float*>(input.v.mapped);
            const size_t first=p.outputBase+p.start, second=first+p.bodies+p.start;
            for(size_t i=0;i<expected.size();++i)
            {
                if(!std::memcmp(&actual[i],&expected[i],4)) continue;
                const size_t idx=i/4;
                const bool writable=(idx>=first && idx<first+n && (idx-first)%7!=0) ||
                    (idx>=second && idx<second+n && i%4<2 && (idx-second)%7!=0);
                const float error=std::abs(expected[i]-actual[i]);
                // Keep mismatch statistics for diagnostics. No tolerance is applied
                // to the pinned fixtures, even for writable velocity components.
                if(!writable || !std::isfinite(error) || differing==0)
                {
                    std::fprintf(stderr,"Mismatch bodies=%u slabs=%u word=%zu CUDA=%g Vulkan=%g\n",
                                 n,s,i,double(expected[i]),double(actual[i]));
                    if(!writable || !std::isfinite(error)) return false;
                }
                maxAbs=std::max(error,maxAbs);
                ++differing;
            }
            ++cases;
        }
    std::printf("TGS average: %u cases, %u non-bitwise velocity words, max abs %.9g\n",cases,differing,double(maxAbs));
    return differing==0;
}

struct DeviceBuffers
{
    vk::Context& ctx;
    vk::Buffer device[5],host[6];
    explicit DeviceBuffers(vk::Context& owner) : ctx(owner) {}
    ~DeviceBuffers()
    {
        for(auto& buffer:device) buffer.destroy(ctx.device);
        for(auto& buffer:host) buffer.destroy(ctx.device);
    }
    bool upload(VkCommandBuffer cmd,unsigned i,const void* src,size_t size)
    {
        if(!device[i].create(ctx,size,false) || !host[i].create(ctx,size,true)) return false;
        if(src)
        {
            std::memcpy(host[i].mapped,src,size);
            const VkBufferCopy region={0,0,size};
            vkCmdCopyBuffer(cmd,host[i].handle,device[i].handle,1,&region);
        }
        return true;
    }
    void download(VkCommandBuffer cmd,unsigned i,unsigned dst)
    {
        const VkBufferCopy region={0,0,device[i].size};
        vkCmdCopyBuffer(cmd,device[i].handle,host[dst].handle,1,&region);
    }
};

void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkAccessFlags writes,
             VkPipelineStageFlags dst,VkAccessFlags reads)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=writes;
    b.dstAccessMask=reads;
    vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
}

bool compare(std::istream& ref,const vk::Buffer& actual,const char* label)
{
    std::vector<unsigned> expected(actual.size/4);
    ref.read(reinterpret_cast<char*>(expected.data()),actual.size);
    if(!ref) return false;
    const auto* result=static_cast<const unsigned*>(actual.mapped);
    for(size_t i=0;i<expected.size();++i)
    {
        if(expected[i]==result[i]) continue;
        std::fprintf(stderr,"%s word %zu CUDA=%08x Vulkan=%08x\n",label,i,expected[i],result[i]);
        return false;
    }
    return true;
}

bool testBodies(vk::TgsBodies& pass,std::istream& ref,regression::BodyCase& c,bool velocity,
                float& maxRotation,unsigned expectedStatus=0)
{
    const auto& p=c.p;
    const vk::AverageParams layout={p.bodies,p.start,p.articulations,p.slabs,p.averageBase,p.outputBase,p.lanes};
    const size_t nv=c.velocities.size()*16,nr=c.refs.size()*4,nm=c.active.size()*4,nb=c.bodies.size()*sizeof(c.bodies[0]);
    DeviceBuffers buf(pass.ctx);
    auto* d=buf.device;
    auto* h=buf.host;
    auto cmd=pass.cmd;
    if(!pass.begin() || !buf.upload(cmd,0,c.velocities.data(),nv) || !buf.upload(cmd,1,c.refs.data(),nr) ||
       !buf.upload(cmd,2,c.active.data(),nm) || !buf.upload(cmd,3,c.bodies.data(),nb) ||
       !buf.upload(cmd,4,nullptr,pass.statusBytes(layout)) || !h[5].create(pass.ctx,nv,true) ||
       !pass.initialize(layout,d[0],d[1],d[2],d[3],d[4],c.accelerationStep,c.invDt)) return false;
    constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    for(unsigned step=0;step<regression::positionSteps;++step)
    {
        pass.accelerate();
        if(step==0)
        {
            // A device-side snapshot only. No CPU access or waits between stages.
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
            buf.download(cmd,0,5);
            barrier(cmd,copy,0,compute,0);
            if(!velocity) pass.reduce();
        }
        pass.propagate(false);
    }
    pass.writeBack();
    if(velocity)
    {
        pass.reduce();
        pass.propagate(true);
    }
    barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,
            VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
    for(unsigned i=0;i<5;++i) buf.download(cmd,i,i);
    barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
    if(!pass.finish()) return false;
    const auto status=*static_cast<const unsigned*>(h[4].mapped);
    if(status!=expectedStatus || std::memcmp(c.refs.data(),h[1].mapped,nr)) return false;
    if(expectedStatus)
        return !std::memcmp(c.bodies.data(),h[3].mapped,nb) && !std::memcmp(c.velocities.data(),h[5].mapped,nv) &&
               !std::memcmp(c.velocities.data(),h[0].mapped,nv) && !std::memcmp(c.active.data(),h[2].mapped,nm);
    if(!compare(ref,h[5],"substep") || !compare(ref,h[0],"velocity") || !compare(ref,h[2],"mask")) return false;
    ref.read(reinterpret_cast<char*>(c.bodies.data()),nb);
    if(!ref) return false;
    const auto* result=static_cast<const vk::TgsBodyData*>(h[3].mapped);
    for(size_t i=0;i<c.bodies.size();++i)
    {
        auto expected=c.bodies[i];
        const auto& q=result[i].rotation;
        const auto& r=expected.rotation;
        const float diff=std::max({std::abs(q.x-r.x),std::abs(q.y-r.y),std::abs(q.z-r.z),std::abs(q.w-r.w)});
        const float norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
        // CUDA __sincosf and SPIR-V sin/cos have distinct implementations.
        // Only orientation may vary, by at most eight float epsilons after four steps.
        constexpr float limit=8*std::numeric_limits<float>::epsilon();
        if(!std::isfinite(norm) || !std::isfinite(r.x+r.y+r.z+r.w) || std::abs(norm-1)>limit || diff>limit)
        {
            std::fprintf(stderr,"Rotation %zu diff=%.9g norm=%.9g\n",i,double(diff),double(norm));
            return false;
        }
        maxRotation=std::max(maxRotation,diff);
        if(i) expected.rotation=q;
        if(std::memcmp(&expected,&result[i],sizeof(expected)))
        {
            std::fprintf(stderr,"Non-rotation body mismatch %zu\n",i);
            return false;
        }
    }
    return true;
}

bool runBodies(vk::TgsBodies& pass,std::istream& ref)
{
    if(!pass.init()) return false;
    float maxRotation=0;
    unsigned cases=0;
    for(unsigned fault:{1u,2u,3u,4u})
    {
        regression::BodyCase bad(17,3);
        const unsigned flag=fault==4 ? 1u : fault;
        if(flag&1) bad.refs[0]=flag==3 ? 32u : bad.p.averageBase;
        if(fault==4) bad.refs[0]=0xfffffffeu;
        if(flag&2) bad.refs[1]=bad.refs[2]=0;
        if(!testBodies(pass,ref,bad,flag==2,maxRotation,flag)) return false;
    }
    if(!regression::visitBodies([&](regression::BodyCase& c,bool velocity) {
        if(!testBodies(pass,ref,c,velocity,maxRotation))
        {
            std::fprintf(stderr,"TGS bodies=%u slabs=%u velocity=%d invDt=%g\n",
                         c.p.bodies,c.p.slabs,int(velocity),double(c.invDt));
            return false;
        }
        ++cases;
        return true;
    })) return false;
    std::printf("TGS body pipeline: %u cases, max quaternion component error %.9g, 4 invalid remaps detected\n",
                cases,double(maxRotation));
    return ref.peek()==std::char_traits<char>::eof();
}
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    std::ifstream reference(argv[1],std::ios::binary);
    if(!reference) return 3;
    char format[sizeof(regression::referenceFormat)];
    if(!reference.read(format,sizeof(format)) || std::memcmp(format,regression::referenceFormat,sizeof(format)))
    {
        std::fprintf(stderr,"Incompatible TGS reference. Regenerate using this revision of TgsReference.cu.\n");
        return 3;
    }
    Errors errors;
    PxDefaultAllocator allocator;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    PxVulkanContextDesc config;
    config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,config);
    if(!context) return 5;
    bool ok;
    {
        vk::TgsAverage kernel(*static_cast<vk::Context*>(context));
        vk::TgsBodies pipeline(*static_cast<vk::Context*>(context));
        ok=run(kernel,reference) && runBodies(pipeline,reference);
    }
    context->release();
    foundation->release();
    return ok && !errors.failed ? 0 : 6;
}
