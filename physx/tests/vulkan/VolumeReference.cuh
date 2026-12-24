// SPDX-License-Identifier: Apache-2.0
// Drive the pinned SDK's compiled kernels directly. This file supplies
// inputs and records each boundary. No solver equations are emulated here.
#pragma once
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "PxgSoftBody.h"
#include "PxDeformableVolume.h"
#include "PxgBodySim.h"
#include "PxgSolverBody.h"
#include "PxgSolverCoreDesc.h"
#include "PxgSimulationCoreDesc.h"
#include "PxNodeIndex.h"
#include "PxgArticulation.h"
#include "PxgArticulationCoreDesc.h"
#include "PxgArticulationBlockData.h"
#include "PxsDeformableVolumeMaterialCore.h"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace physx;
using U=PxU32;
using S=PxgSoftBody;
extern "C" __global__ void sb_gm_preIntegrateLaunch(S*,const U*,const PxVec3,float,bool,float*,bool);
extern "C" __global__ void sb_gm_stepSoftbodyLaunch(const S*,const U*,float,const PxVec3,bool);
using M=PxsDeformableVolumeMaterialData;
extern "C" __global__ void sb_gm_cp_solveTetrahedronsPartitionLaunch(S*,const U*,U,float,U,bool,bool,M*);
extern "C" __global__ void sb_gm_cp_averageVertsLaunch(S*,const U*,float);
static void ck(cudaError_t e)
{
    if(e!=cudaSuccess) { std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); std::exit(2); }
}
static std::vector<void*> allocated;
template<class T> T* alloc(size_t n)
{
    T* p=nullptr;
    ck(cudaMalloc(&p,n*sizeof(T)));
    allocated.push_back(p);
    ck(cudaMemset(p,0,n*sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& v)
{
    auto* d=alloc<T>(v.size());
    ck(cudaMemcpy(d,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}
template<class T> void write(FILE* file,const T* src,size_t n)
{
    if(std::fwrite(src,sizeof(T),n,file)!=n) std::exit(3);
}
template<class T> void capture(FILE* file,T* src,U n)
{
    std::vector<T> values(n);
    ck(cudaMemcpy(values.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
    write(file,values.data(),n);
}
