// SPDX-License-Identifier: Apache-2.0
// Link the unmodified solverMultiBlockTGS.cu object from the pinned CUDA build.
#include "PxgCommonDefines.h"
#include "PxgSolverBody.h"
#include "PxgIslandContext.h"
#include "PxgSolverCoreDesc.h"
#include "TgsCases.h"
#include <cstdio>
#include <cstdlib>

using namespace physx;
extern "C" __global__ void computeAverageSolverBodyVelocityTGS(
    const PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveDataTGS>*);

#define CUDA_CALL(call) do { auto e=(call); if(e!=cudaSuccess){ \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); std::exit(4); } } while(0)

template<class T> static T* upload(const T* data, size_t count=1)
{
    T* d;
    CUDA_CALL(cudaMalloc(&d,count*sizeof(T)));
    CUDA_CALL(cudaMemcpy(d,data,count*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}

static void run(regression::Case& c)
{
    const auto& p=c.p;
    static_assert(sizeof(PxgSolverReferences)==4 && sizeof(regression::Vec)==sizeof(float4),"layout");
    PxgIslandContext island={};
    island.mBodyStartIndex=p.start;
    island.mBodyCount=p.bodies;
    island.mArticulationCount=p.articulations;
    PxgSolverCoreDesc core={};
    core.numSlabs=p.slabs;
    core.numBatches=1;
    core.numArticBatches=0;
    core.accumulatedBodyDeltaVOffset=p.outputBase;
    core.solverBodyReferences=reinterpret_cast<PxgSolverReferences*>(upload(c.refs.data(),c.refs.size()));
    core.islandContextPool=upload(&island);
    PxgSolverSharedDesc<IterativeSolveDataTGS> shared={};
    auto& data=shared.iterativeData;
    data.solverBodyVelPool=reinterpret_cast<float4*>(upload(c.velocities.data(),c.velocities.size()));
    data.solverEncodedReferenceCount=upload(c.active.data(),c.active.size());
    auto* deviceCore=upload(&core);
    auto* deviceShared=upload(&shared);
    computeAverageSolverBodyVelocityTGS<<<(p.bodies*p.lanes+127)/128,dim3(32,4)>>>(deviceCore,deviceShared);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
    CUDA_CALL(cudaMemcpy(c.velocities.data(),data.solverBodyVelPool,c.velocities.size()*16,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(c.active.data(),data.solverEncodedReferenceCount,c.active.size()*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(deviceCore));
    CUDA_CALL(cudaFree(deviceShared));
    CUDA_CALL(cudaFree(core.solverBodyReferences));
    CUDA_CALL(cudaFree(core.islandContextPool));
    CUDA_CALL(cudaFree(data.solverBodyVelPool));
    CUDA_CALL(cudaFree(data.solverEncodedReferenceCount));
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    FILE* file=std::fopen(argv[1],"wb");
    if(!file) return 3;
    unsigned cases=0;
    for(auto n:regression::sizes)
        for(auto s:regression::partitions)
        {
            regression::Case c(n,s);
            run(c);
            if(std::fwrite(c.velocities.data(),16,c.velocities.size(),file)!=c.velocities.size() ||
               std::fwrite(c.active.data(),4,c.active.size(),file)!=c.active.size()) return 5;
            ++cases;
        }
    std::printf("Upstream computeAverageSolverBodyVelocityTGS: %u cases\n",cases);
    return std::fclose(file)!=0;
}
