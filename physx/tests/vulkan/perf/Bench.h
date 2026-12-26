// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <chrono>
#include <vector>
#include <cstdio>
#include <cstring>
#include <charconv>
#include <cstdlib>
#ifndef TEST_CUDA
#include "RegressionDevice.h"
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace bench
{
inline const auto processStart=std::chrono::steady_clock::now();
struct Options
{
    const char* scene=nullptr;
    unsigned count=0, warmup=0, frames=0;
    bool tgs=false,diag=false,check=false;
    bool parse(int argc,char** argv)
    {
        if(argc<7) return false;
        scene=argv[1];
        auto number=[](const char* s,unsigned& v) {
            const char* end=s+std::strlen(s);
            auto r=std::from_chars(s,end,v);
            return r.ec==std::errc{} && r.ptr==end;
        };
        if(!number(argv[2],count) || !count || !number(argv[3],warmup) ||
           !number(argv[4],frames) || !frames || warmup>1000000 || frames>1000000) return false;
        tgs=!std::strcmp(argv[5],"tgs");
        if(!tgs && std::strcmp(argv[5],"pgs")) return false;
        check=!std::strcmp(argv[6],"check");
        diag=!std::strcmp(argv[6],"diag");
        if(!check && !diag && std::strcmp(argv[6],"time")) return false;
#ifndef TEST_CUDA
        regressionDevice::config.enableValidation=check;
        return regressionDevice::parse(argc,argv,7);
#else
        return argc==7 && !check;
#endif
    }
};

struct Timer
{
    using Clock=std::chrono::steady_clock;
    Clock::time_point start;
    double setup=0;
    unsigned long long cycles=0, cycleStart=0;
    const Options& options;
    std::vector<double> times;
    std::vector<unsigned long long> cpu;
#ifndef TEST_CUDA
    physx::PxVulkanComputeStatistics first={};
#endif
    explicit Timer(const Options& o):options(o)
    {
        times.reserve(o.warmup+o.frames);
        cpu.reserve(o.warmup+o.frames);
    }
    static unsigned long long processCycles()
    {
        ULONG64 result;
        if(!QueryProcessCycleTime(GetCurrentProcess(),&result)) std::abort();
        return result;
    }
    static unsigned long long cpuTicks()
    {
        FILETIME created,exit,k,u;
        if(!GetProcessTimes(GetCurrentProcess(),&created,&exit,&k,&u)) std::abort();
        return ((static_cast<unsigned long long>(k.dwHighDateTime)+u.dwHighDateTime)<<32)
                +k.dwLowDateTime+u.dwLowDateTime;
    }
    template<typename Context> void begin(Context& context)
    {
#ifndef TEST_CUDA
        if((options.diag || options.check) && times.size()==options.warmup)
            first=physx::PxGetVulkanComputeStatistics(context);
#else
        if(times.empty()) std::printf("CUDA device=%d name=%s\n",int(context.getDevice()),context.getDeviceName());
#endif
        cpu.push_back(cpuTicks());
        cycleStart=processCycles();
        start=Clock::now();
        if(times.empty()) setup=std::chrono::duration<double,std::micro>(start-processStart).count();
    }
    void end()
    {
        const auto finish=Clock::now();
        if(times.size()>=options.warmup) cycles+=processCycles()-cycleStart;
        cpu.back()=cpuTicks()-cpu.back();
        times.push_back(std::chrono::duration<double,std::micro>(finish-start).count());
    }
    template<typename Context> void report(Context& context,const Options& o)
    {
        if(times.size()!=o.warmup+o.frames || cpu.size()!=times.size()) std::abort();
        unsigned long long ticks=0;
        for(unsigned i=o.warmup;i<times.size();++i) ticks+=cpu[i];
        std::printf("METRIC cpu_us=%.1f first_us=%.3f setup_us=%.3f cpu_cycles=%.1f",
                    double(ticks)/10/o.frames,times.front(),setup,double(cycles)/o.frames);
#ifndef TEST_CUDA
        if(o.check || o.diag)
        {
            const auto last=physx::PxGetVulkanComputeStatistics(context);
            std::printf(" submissions=%llu timed=%llu gpu_us=%.3f wait_us=%.3f device_B=%llu mapped_B=%llu",
                last.submissions-first.submissions,last.timedSubmissions-first.timedSubmissions,
                double(last.gpuNanoseconds-first.gpuNanoseconds)/1000/o.frames,
                double(last.waitNanoseconds-first.waitNanoseconds)/1000/o.frames,
                last.peakDeviceBytes,last.peakMappedBytes);
        }
#else
        (void)context;
#endif
        std::printf("\nFRAMES");
        for(unsigned i=o.warmup;i<times.size();++i) std::printf(" %.3f",times[i]);
        std::printf("\n");
    }
};
}
