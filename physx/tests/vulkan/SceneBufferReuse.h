// SPDX-License-Identifier: Apache-2.0
#pragma once

// Run four different scenes through their first upload in parallel. Let
// all workers retire before touching the reuse window or releasing scenes.
static void simultaneousReads(World (&scenes)[4])
{
    std::thread workers[4];
    std::exception_ptr errorsByIndex[4];
    for(PxU32 i=0;i<4;++i) {
        workers[i]=std::thread([&scenes,&errorsByIndex,i] {
            try {
                scenes[i].publish();
                scenes[i].read();
                scenes[i].retry();
            } catch(...) { errorsByIndex[i]=std::current_exception(); }
        });
    }
    for(auto& worker:workers) worker.join();
    for(const auto& failure:errorsByIndex) if(failure) std::rethrow_exception(failure);
}

static void testReuse()
{
    Host host;
    host.open();
    auto& gpu=*host.gpu;
    constexpr PxU64 cap=128ull<<20;
    check(!PxBeginVulkanSceneReuse(gpu,0),"zero budget accepted");
    check(!PxBeginVulkanSceneReuse(gpu,cap,193),"invalid pool budget accepted");
    check(!PxEndVulkanSceneReuse(gpu).peakBytes,"empty end retained memory");
    {
        World untouched;
        untouched.create(host,10);
        untouched.publish();
        untouched.read();
        const auto live=PxGetVulkanComputeStatistics(gpu);
        check(live.submissions!=0 && live.mappedBytes!=0,"missing baseline");
        PxResetVulkanComputeStatistics(gpu);
        const auto reset=PxGetVulkanComputeStatistics(gpu);
        check(!reset.submissions && !reset.timedSubmissions && !reset.gpuNanoseconds && !reset.waitNanoseconds &&
              reset.deviceBytes==live.deviceBytes && reset.peakDeviceBytes==live.deviceBytes &&
              reset.mappedBytes==live.mappedBytes && reset.peakMappedBytes==live.mappedBytes,
              "statistics reset lost live buffers");

        {
            World retired[4];
            for(PxU32 i=0;i<4;++i) retired[i].create(host,i);
            simultaneousReads(retired);
            check(PxBeginVulkanSceneReuse(gpu,cap,192),"reuse start");
            check(!PxBeginVulkanSceneReuse(gpu,cap),"nested reuse accepted");
        }
        const auto between=PxGetVulkanComputeStatistics(gpu);
        check(between.deviceBytes==live.deviceBytes && between.mappedBytes==live.mappedBytes,"parked memory counted live");
        {
            World next[4];
            for(PxU32 i=0;i<4;++i) next[i].create(host,4+i);
            simultaneousReads(next);
            const auto reused=PxEndVulkanSceneReuse(gpu);
            check(reused.retained && reused.reused && reused.reusedBytes && reused.peakBytes<=cap,"missing reuse");
            check(reused.retainedPools && reused.reusedPools && reused.peakPools<=192,"missing pool reuse");
            std::printf("commands peak=%u retained=%u hits=%u misses=%u\n",
                        reused.peakPools,reused.retainedPools,reused.reusedPools,reused.missedPools);
            std::printf("window peak=%llu retained=%u hits=%u bytes=%llu misses=%u\n",
                        reused.peakBytes,reused.retained,reused.reused,reused.reusedBytes,reused.missed);
            untouched.publish();
            untouched.read();
            for(auto& world:next) { world.publish(); world.read(); }
            check(PxBeginVulkanSceneReuse(gpu,1,1),"tiny reuse start");
        }
        const auto tiny=PxEndVulkanSceneReuse(gpu);
        check(!tiny.peakBytes && !tiny.reused && !tiny.retained && tiny.discarded,"tiny budget retained oversize block");
        check(tiny.peakPools==1 && tiny.discardedPools,"tiny budget failed to discard excess pools");
        untouched.read();
        untouched.retry();
        check(PxBeginVulkanSceneReuse(gpu,cap),"final start");
    }
    const auto released=PxGetVulkanComputeStatistics(gpu);
    check(!released.mappedBytes && !released.deviceBytes,"released buffer accounting");
    const auto unclaimed=PxEndVulkanSceneReuse(gpu);
    check(unclaimed.retained && unclaimed.peakBytes && !unclaimed.reused,"unused blocks missing");
    check(!unclaimed.peakPools && !unclaimed.reusedPools && !unclaimed.retainedPools,"disabled command reuse");
    check(!PxEndVulkanSceneReuse(gpu).peakBytes,"end twice");
    for(PxU32 i=0;i<3;++i) {
        PxSetVulkanComputeStatisticsEnabled(gpu,i!=1);
        {
            World scratch;
            scratch.create(host,12+i);
            scratch.publish(); scratch.read();
            check(PxBeginVulkanSceneReuse(gpu,cap,17),"repeat start");
        }
        if(i<2) {
            const auto stats=PxEndVulkanSceneReuse(gpu);
            check(stats.retained && !stats.reused && stats.peakBytes<=cap,"unused window");
        }
    }
    // Leave an active window for the final context release. Validation and
    // the SDK allocator callback catch any unowned memory or leaked pool.
}
