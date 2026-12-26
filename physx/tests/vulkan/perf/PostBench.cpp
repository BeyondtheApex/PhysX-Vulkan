// SPDX-License-Identifier: Apache-2.0
// Standalone position smoothing. No scene stepping or simulation data access.
#include <PxPhysicsAPI.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <PxParticleNeighborhoodProvider.h>
#include <PxSmoothing.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanSmoothing.h>
#include "RegressionAllocation.h"
#endif
#include "Bench.h"
#include <atomic>
#include <cmath>

using namespace physx;
namespace {
struct Errors final : PxDefaultErrorCallback
{
    std::atomic<bool> failed{false};
    void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,msg,file,line);
    }
};
#ifdef TEST_CUDA
using Context=PxCudaContextManager;
#else
using Context=PxVulkanContext;
#include "ParticleUtilityCommands.h"
#endif

// On a regular plane the support contains only the eight adjacent points.
// Check every output against an independent double precision reference,
// outside the timed interval. Retain the full-array bit checksum as well.
bool verify(const PxVec4* output,const std::vector<PxVec4>& input,PxU32 width,float cell)
{
    if(!output) return false;
    unsigned long long checksum=0;
    double peak=0;
    const int n=int(input.size()),stride=int(width);
    for(int i=0;i<n;++i)
    {
        const auto& p=input[i];
        const auto& result=output[i];
        if(!result.isFinite() || result.w!=p.w) return false;
        double dx=0,dy=0,total=0;
        for(int y=-1;y<=1;++y)
        for(int x=-1;x<=1;++x)
        {
            if((!x && !y) || i%stride+x<0 || i%stride+x>=stride) continue;
            const int j=i+y*stride+x;
            if(j<0 || j>=n) continue;
            const double d=.5*std::sqrt(double(x*x+y*y));
            const double weight=1-d*d*d;
            total+=weight;
            dx+=weight*(input[j].x-p.x);
            dy+=weight*(input[j].y-p.y);
        }
        if(!total) return false;
        const double blend=.5*PxMin(1.,total/3.5)/total;
        peak=PxMax(peak,std::abs(double(result.x)-p.x-dx*blend));
        peak=PxMax(peak,std::abs(double(result.y)-p.y-dy*blend));
        peak=PxMax(peak,std::abs(double(result.z)-p.z));
        PxU32 words[4];
        std::memcpy(words,&result,sizeof(words));
        for(auto w:words) checksum=checksum*1000003ull+w;
    }
    std::printf("STATE points=%d width=%u cell=%.7g support=0.25 peak_vs_double=%.12g bits=%llu\n",
                n,width,cell,peak,checksum);
    // The cloud is centred, so a few ULP of roundoff scale with width.
    // Existing SmoothingClient has its own independent CUDA threshold.
    return peak<=32.0*PX_EPS_F32*PxMax(1.,width*.0625);
}

bool run(Context& ctx,const bench::Options& o)
{
    const PxU32 n=o.count;
    constexpr float offset=.125f;
    const float cell=!std::strcmp(o.scene,"fine")?.0625f:.25f;
    const PxU32 limit=PxMax(4096u,2*n);
    PxU32 width=1;
    while(width*width<n) ++width;
    std::vector<PxVec4> input(n);
    for(PxU32 i=0;i<n;++i)
        input[i]=PxVec4(.125f*float(int(i%width)-int(width/2)),
                        .125f*float(int(i/width)-int(width/2)),0.f,float(1+i%11));
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    auto* gpu=PxGetPhysicsGpu();
    if(!gpu) return false;
    PxScopedCudaLock lock(ctx);
    auto* grid=gpu->createParticleNeighborhoodProvider(&ctx,n,offset,limit);
    auto* generator=gpu->createSmoothedPositionGenerator(&ctx,n);
    auto* positions=C::allocDeviceBuffer<PxVec4>(ctx,n);
    auto* output=C::allocPinnedHostBuffer<PxVec4>(ctx,n);
#else
    auto* grid=PxCreateVulkanParticleNeighborhoodProvider(ctx,n,offset,limit);
    auto* generator=PxCreateVulkanSmoothedPositionGenerator(ctx,n);
    Commands q{PxGetVulkanDevice(ctx)};
    RegressionAllocation positions;
#endif
    auto test=[&]() {
        if(!grid || !generator) return false;
#ifdef TEST_CUDA
        if(!positions || !output || grid->getCellSize()!=cell) return false;
        generator->setSmoothing(.5f);
        generator->setResultBufferHost(output);
        if(ctx.getCudaContext()->memcpyHtoD(reinterpret_cast<CUdeviceptr>(positions),input.data(),16*n) ||
           ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
        if(!grid->setCellProperties(limit,cell) || !generator->setSmoothing(.5f) ||
           !generator->setResultBufferHost() || !q.init() || !positions.init(q.gpu,16*n,false) || !q.begin())
            return false;
        for(PxU32 i=0;i<n;i+=4096)
            vkCmdUpdateBuffer(q.cmd,positions.buffer,16*i,16*PxMin(4096u,n-i),input.data()+i);
        if(!q.finish(ctx)) return false;
        const auto* output=generator->getSmoothedPositionsHost();
#endif
        bench::Timer timer(o);
        for(PxU32 frame=0;frame<o.warmup+o.frames;++frame)
        {
            timer.begin(ctx);
#ifdef TEST_CUDA
            grid->buildNeighborhood(positions,n,nullptr);
            generator->generateSmoothedPositions(positions,*grid,n,offset,nullptr);
            if(ctx.getCudaContext()->streamSynchronize(nullptr)) return false;
#else
            if(!q.begin() || !grid->buildNeighborhood(positions.buffer,n,q.cmd) ||
               !generator->generateSmoothedPositions(positions.buffer,*grid,n,offset,q.cmd) ||
               !q.finish(ctx) || grid->getStatus()) return false;
#endif
            timer.end();
        }
        timer.report(ctx,o);
        return verify(output,input,width,cell);
    };
    const bool ok=test();
    PX_RELEASE(generator);
    PX_RELEASE(grid);
#ifdef TEST_CUDA
    if(output) C::freePinnedHostBuffer(ctx,output);
    C::freeDeviceBuffer(ctx,positions);
#endif
    return ok;
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv) || o.count<4 || o.count>500000 || o.tgs) return 2;
    // The original provider expects the cell width to equal the support.
    // Compare smaller cell widths to M210 and the geometric control only.
    if(std::strcmp(o.scene,"smooth")
#ifndef TEST_CUDA
       && std::strcmp(o.scene,"fine")
#endif
    ) return 2;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* ctx=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=ctx && ctx->contextIsValid();
#else
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=ctx!=nullptr;
    if(ok)
    {
        regressionDevice::report(*ctx);
        if(o.diag || o.check) PxSetVulkanComputeStatisticsEnabled(*ctx,true);
    }
#endif
    ok=ok && sdk && run(*ctx,o);
#ifndef TEST_CUDA
    if(ctx && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*ctx);
        PxSetVulkanComputeStatisticsEnabled(*ctx,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                    (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(ctx);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
