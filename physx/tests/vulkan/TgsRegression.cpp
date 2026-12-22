// SPDX-License-Identifier: Apache-2.0
#include "TgsCases.h"
#include "TgsAverage.h"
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
            if(!kernel.begin() || !kernel.record(input.v,input.r,input.m,params)) return false;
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
    return differing==0 && reference.peek()==std::char_traits<char>::eof();
}
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    std::ifstream reference(argv[1],std::ios::binary);
    if(!reference) return 3;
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
        ok=run(kernel,reference);
    }
    context->release();
    foundation->release();
    return ok && !errors.failed ? 0 : 6;
}
