// SPDX-License-Identifier: Apache-2.0
// Check a live, wrapped timestamp ring against the SDK's cumulative time.
// This is a diagnostics regression. Its runs are not performance samples.
#include "ComputeAuditScene.h"
#include <array>
#include <vector>

namespace {
using namespace computeAudit;
using Sample=PxVulkanComputeInterval;
constexpr PxU32 window=128;
using Block=std::array<Sample,window+2>;
static_assert(sizeof(Sample)==2*sizeof(PxU64),"timestamp layout");

void rejected(PxVulkanContext& ctx,PxU64 first,PxU32 count)
{
    Block v{};
    std::memset(v.data(),0xa5,sizeof(v));
    const Block before=v;
    require(!PxCopyVulkanComputeIntervals(ctx,first,count,v.data()+1),"invalid interval accepted");
    require(!std::memcmp(v.data(),before.data(),sizeof(v)),"failed copy modified output");
}

void run(Host& host)
{
    auto& ctx=*host.ctx;
    const auto caps=PxGetVulkanDeviceCapabilities(ctx);
    World world(host);
    world.open(false,-2.f,0.f);
    world.step(1.f/128.f);
    const auto warm=PxGetVulkanComputeStatistics(ctx);
    require(warm.submissions && warm.mappedBytes,"no profiled work");
    PxResetVulkanComputeStatistics(ctx);
    const auto reset=PxGetVulkanComputeStatistics(ctx);
    require(!reset.submissions && !reset.timedSubmissions && !reset.gpuNanoseconds && !reset.waitNanoseconds &&
            reset.mappedBytes==warm.mappedBytes && reset.deviceBytes==warm.deviceBytes &&
            reset.peakDeviceBytes==reset.deviceBytes && reset.peakMappedBytes==reset.mappedBytes,
            "reset lost live accounting or retained samples");
    require(PxCopyVulkanComputeIntervals(ctx,0,0,nullptr),"empty interval");
    rejected(ctx,0,1);
    rejected(ctx,UINT64_MAX,2);
    if(!caps.timestampValidBits)
    {
        world.step(1.f/128.f);
        const auto s=PxGetVulkanComputeStatistics(ctx);
        require(s.submissions && !s.timedSubmissions && !s.gpuNanoseconds,"unsupported device timestamp reported");
        rejected(ctx,0,1);
        std::puts("SKIP timestamp wrap because this queue has no timestamp bits");
        return;
    }
    require(caps.timestampValidBits<=64 && caps.timestampPeriod>0.f &&
            std::isfinite(caps.timestampPeriod),"device timestamp capabilities");
    const PxU64 mask=UINT64_MAX>>(64-caps.timestampValidBits);
    std::vector<Sample> history;
    PxU64 ns=0;
    for(PxU32 frame=0;frame<256 && history.size()<window*2+7;++frame)
    {
        world.step(1.f/128.f);
        const auto s=PxGetVulkanComputeStatistics(ctx);
        const PxU64 n=s.timedSubmissions;
        require(n>=history.size() && n<=s.submissions && n-history.size()<=window,"timestamp sequence");
        const auto delta=PxU32(n-history.size());
        Block added{};
        const Sample guard{UINT64_MAX,UINT64_MAX};
        added[0]=added[delta+1]=guard;
        require(PxCopyVulkanComputeIntervals(ctx,history.size(),delta,added.data()+1),"new interval copy");
        require(!std::memcmp(&added[0],&guard,sizeof(guard)) &&
                !std::memcmp(&added[delta+1],&guard,sizeof(guard)),"interval copy overrun");
        for(PxU32 i=1;i<=delta;++i)
        {
            const auto t=added[i];
            require(!((t.beginTicks|t.endTicks)&~mask),"upper timestamp bits");
            ns+=PxU64(double((t.endTicks-t.beginTicks)&mask)*caps.timestampPeriod+.5);
            history.push_back(t);
        }
        require(ns==s.gpuNanoseconds,"interval sum disagrees with compute statistics");
        const PxU32 retained=PxU32(n>window?window:n);
        const PxU64 first=n-retained;
        Block copy{};
        require(PxCopyVulkanComputeIntervals(ctx,first,retained,copy.data()),"retained interval copy");
        if(retained)
        {
            require(!std::memcmp(copy.data(),history.data()+first,retained*sizeof(Sample)),"out of order ring");
            require(!PxCopyVulkanComputeIntervals(ctx,n-1,1,nullptr),"accepted null output");
            rejected(ctx,n-1,2);
        }
        if(first) rejected(ctx,first-1,2);
        rejected(ctx,n,1);
        require(PxCopyVulkanComputeIntervals(ctx,n,0,nullptr),"empty range at end");
    }
    require(history.size()>=window*2+7,"could not exercise two timestamp wraps");
    PxSetVulkanComputeStatisticsEnabled(ctx,false);
    const auto off=PxGetVulkanComputeStatistics(ctx);
    world.step(1.f/128.f);
    const auto paused=PxGetVulkanComputeStatistics(ctx);
    require(paused.timedSubmissions==off.timedSubmissions && paused.submissions==off.submissions &&
            paused.gpuNanoseconds==off.gpuNanoseconds,"disabled profiling advanced counters");
    PxSetVulkanComputeStatisticsEnabled(ctx,true);
    PxResetVulkanComputeStatistics(ctx);
    rejected(ctx,history.size()-1,1);
    world.step(1.f/128.f);
    Sample first{};
    require(PxCopyVulkanComputeIntervals(ctx,0,1,&first),"restart after wrap and reset");
    std::printf("Timestamp bits=%u samples=%zu gpuNs=%llu\n",caps.timestampValidBits,history.size(),ns);
}
}

int main(int argc,char** argv) try
{
    if(!regressionDevice::parse(argc,argv,1)) return 1;
    regressionDevice::config.enableValidation=true;
    Errors errors;
    {
        Host host(errors);
        host.open();
        run(host);
    }
    require(!errors.failed,"SDK error during release");
    std::puts("PASS compute interval API");
    return 0;
}
catch(const std::exception& e)
{
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 2;
}
