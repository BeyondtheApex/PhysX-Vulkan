// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "foundation/PxBounds3.h"
#include "PxgParticleSystem.h"
#include "PxgRadixSortDesc.h"
#include "PxsPBDMaterialCore.h"
#include "ParticleCases.h"
#include <fstream>
#include <cstdio>
#include <cstdlib>

using namespace physx;
using namespace particleFixture;
extern "C" __global__ void ps_preIntegrateLaunch(const PxgParticleSystem*,const PxU32*,PxVec3,PxReal,bool,bool);
extern "C" __global__ void ps_preDiffuseIntegrateLaunch(const PxgParticleSystem*,const PxU32*,PxVec3,PxReal);
extern "C" __global__ void ps_calculateHashLaunch(const PxgParticleSystem*,const PxU32*);
extern "C" __global__ void ps_calculateHashForDiffuseParticlesLaunch(const PxgParticleSystem*,const PxU32*);

static void check(cudaError_t e)
{
    if(e==cudaSuccess) return;
    std::fprintf(stderr,"Particle CUDA reference failed %s\n",cudaGetErrorString(e));
    std::exit(4);
}

template<typename T>
struct Device
{
    T* data=nullptr;
    Device(const T* src,size_t n)
    {
        check(cudaMalloc(&data,sizeof(T)*n));
        check(cudaMemcpy(data,src,sizeof(T)*n,cudaMemcpyHostToDevice));
    }
    ~Device() { check(cudaFree(data)); }
    void save(std::vector<T>& result,std::ofstream& out)
    {
        const size_t bytes=result.size()*sizeof(T);
        check(cudaMemcpy(result.data(),data,bytes,cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char*>(result.data()),bytes);
    }
};

extern "C" __global__ void radixSortMultiBlockLaunchWithoutCount(PxgRadixSortDesc*,PxU32);
extern "C" __global__ void radixSortMultiCalculateRanksLaunchWithoutCount(PxgRadixSortDesc*,PxU32);
extern "C" __global__ void ps_selfCollisionLaunch(const PxgParticleSystem*,PxU32);
extern "C" __global__ void ps_reorderDataAndFindCellStartLaunch(const PxgParticleSystem*,PxU32);

#include "particleSystem.cuh"
#include "copy.cuh"
#include "ParticleDensityControl.inl"
#include "ParticlePotentialProbe.cuh"
#include "ParticleFrameReference.cuh"
#include "ParticleFluidReference.cuh"
#include "ParticleTransferReference.cuh"
#include "ParticleBoundsReference.cuh"

static void order(Case& c,PxgParticleSystem& ps,std::ofstream& out)
{
    const U n=c.n,padded=(n+3)&~3u,cells=c.cells();
    std::vector<U> init(4*padded+16*32,0xffffffff);
    Device<U> temp(init.data(),init.size());
    auto* keys=temp.data;
    auto* ranks=keys+padded;
    auto* scratch=ranks+padded;
    auto* scratchRanks=scratch+padded;
    auto* sums=scratchRanks+padded;
    check(cudaMemcpy(keys,ps.mGridParticleHash,4*n,cudaMemcpyDeviceToDevice));
    check(cudaMemcpy(ranks,ps.mSortedToUnsortedMapping,4*n,cudaMemcpyDeviceToDevice));
    PxgRadixSortDesc desc[2]={{keys,ranks,scratch,scratchRanks,sums,n},{scratch,scratchRanks,keys,ranks,sums,n}};
    Device<PxgRadixSortDesc> rs(desc,2);
    for(U pass=0;pass<8;++pass)
    {
        auto* d=rs.data+(pass&1);
        radixSortMultiBlockLaunchWithoutCount<<<32,1024>>>(d,pass*4);
        check(cudaGetLastError());
        radixSortMultiCalculateRanksLaunchWithoutCount<<<32,1024>>>(d,pass*4);
        check(cudaGetLastError());
    }
    auto& words=c.sorted;
    Device<U> dst(words.data(),words.size());
    auto* sorted=reinterpret_cast<float4*>(dst.data);
    ps.mGridParticleHash=ps.mDiffuseGridParticleHash=keys;
    ps.mSortedToUnsortedMapping=ps.mDiffuseSortedToUnsortedMapping=ranks;
    ps.mSortedPositions_InvMass=ps.mDiffuseSortedPos_LifeTime=sorted;
    ps.mSortedVelocities=ps.mDiffuseSortedVel=sorted+n;
    ps.mSortedOriginPos_InvMass=ps.mDiffuseSortedOriginPos_LifeTime=sorted+2*n;
    ps.mSortedDeltaP=sorted+3*n;
    ps.mSortedPhaseArray=dst.data+16*n;
    ps.mUnsortedToSortedMapping=ps.mDiffuseUnsortedToSortedMapping=dst.data+17*n;
    ps.mCellStart=ps.mDiffuseCellStart=dst.data+20*n;
    ps.mCellEnd=ps.mDiffuseCellEnd=ps.mCellStart+cells;
    ps.mCommonData.mNumParticles=c.diffuse()?0:c.live;
    ps.mCommonData.mMaxDiffuseParticles=c.diffuse()?n:0;
    Device<PxgParticleSystem> instance(&ps,1);
    ps_reorderDataAndFindCellStartLaunch<<<dim3((n+1023)/1024,1,c.diffuse()?2:1),1024>>>(instance.data,0);
    check(cudaGetLastError());
    check(cudaMemcpy(dst.data+18*n,keys,4*n,cudaMemcpyDeviceToDevice));
    check(cudaMemcpy(dst.data+19*n,ranks,4*n,cudaMemcpyDeviceToDevice));
    dst.save(words,out);
    if(!c.diffuse())
    {
        Device<U> contacts(c.neighbors.data(),c.neighbors.size());
        Device<U> rest(c.hasRest()?c.meta.data()+c.restBase():c.meta.data(),c.hasRest()?4*n:1);
        ps.mCommonData.mMaxNeighborhood=c.limit();
        ps.mData.mSolidRestOffset=.0625f;
        ps.mDensityCollisionImpulses=reinterpret_cast<float2*>(contacts.data);
        ps.mCollisionIndex=contacts.data+2*n*c.limit();
        ps.mParticleSelfCollisionCount=contacts.data+3*n*c.limit();
        ps.mRestArray=c.hasRest()?reinterpret_cast<float4*>(rest.data):nullptr;
        Device<PxgParticleSystem> self(&ps,1);
        ps_selfCollisionLaunch<<<(n+63)/64,64>>>(self.data,0);
        check(cudaGetLastError());
        contacts.save(c.neighbors,out);
        fluidReference(c,ps,out);
        frameReference(c,ps,out);
    }
}

static void run(Case& c,std::ofstream& out)
{
    static_assert(sizeof(PxsPBDMaterialData)==stride*4 && PxgParticleContactInfo::MaxStaticContactsPerParticle==12);
    const U n=c.n;
    Device<V> state(c.state.data(),c.state.size());
    Device<U> meta(c.meta.data(),c.meta.size()),aux(c.aux.data(),c.aux.size());
    PxU16 map[groups];
    for(U i=0;i<groups;++i) map[i]=PxU16(c.meta[1+n+i]);
    Device<PxU16> handles(map,groups);
    PxgParticleSystem system{};
    auto& d=system.mCommonData;
    d.mNumParticles=c.live;
    d.mMaxParticles=n;
    d.mMaxDiffuseParticles=n;
    d.mGridCellWidth=c.cell;
    d.mGridSizeX=c.x();
    d.mGridSizeY=c.y();
    d.mGridSizeZ=c.z();
    auto* pos=reinterpret_cast<float4*>(state.data);
    system.mUnsortedPositions_InvMass=system.mDiffusePosition_LifeTime=pos;
    system.mUnsortedVelocities=system.mDiffuseVelocity=pos+n;
    system.mOriginPos_InvMass=system.mDiffuseOriginPos_LifeTime=pos+2*n;
    system.mAccumDeltaP=pos+3*n;
    system.mNumDiffuseParticles=reinterpret_cast<int*>(meta.data);
    system.mUnsortedPhaseArray=meta.data+1;
    system.mPhaseGroupToMaterialHandle=handles.data;
    system.mParticleMaterials=reinterpret_cast<PxsParticleMaterialData*>(meta.data+1+n+groups);
    system.mParticleMaterialStride=sizeof(PxsPBDMaterialData);
    system.mOneWayForces=c.diffuse()?nullptr:reinterpret_cast<float2*>(aux.data+4);
    system.mOneWayContactCount=aux.data+4+(c.diffuse()?0:24*n);
    system.mDiffuseOneWayContactCount=c.mode==4?nullptr:system.mOneWayContactCount;
    system.mGridParticleHash=system.mDiffuseGridParticleHash=system.mOneWayContactCount+n;
    system.mSortedToUnsortedMapping=system.mDiffuseSortedToUnsortedMapping=system.mOneWayContactCount+2*n;
    Device<PxgParticleSystem> systems(&system,1);
    U id=0;
    Device<U> active(&id,1);
    const PxVec3 gravity(c.gravity.x,c.gravity.y,c.gravity.z);
    const U blocks=(n+255)/256;
    if(c.diffuse())
    {
        ps_preDiffuseIntegrateLaunch<<<blocks,256>>>(systems.data,active.data,gravity,c.dt);
        check(cudaGetLastError());
        ps_calculateHashForDiffuseParticlesLaunch<<<blocks,256>>>(systems.data,active.data);
    }
    else
    {
        ps_preIntegrateLaunch<<<blocks,256>>>(systems.data,active.data,gravity,c.dt,(c.mode&1)!=0,(c.mode&2)!=0);
        check(cudaGetLastError());
        ps_calculateHashLaunch<<<blocks,256>>>(systems.data,active.data);
    }
    check(cudaGetLastError());
    state.save(c.state,out);
    aux.save(c.aux,out);
    order(c,system,out);
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    if(!probePotential()) return 5;
    std::ofstream out(argv[1],std::ios::binary);
    out.write(version,sizeof(version));
    for(U n:sizes) for(U flags=0;flags<7;++flags)
    {
        Case c(n,flags);
        run(c,out);
    }
    transferReference(out);
    boundsReference(out);
    out.close();
    if(!out) return 3;
    std::puts("Particle CUDA reference: pre-integrate, hash, sort, reorder, self collision, density, solve, apply, TGS step, vorticity and integration, 56 cases + buffer transfers + 36 bounds cases");
    return 0;
}
