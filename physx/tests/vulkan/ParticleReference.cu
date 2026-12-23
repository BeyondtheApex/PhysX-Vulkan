// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "foundation/PxBounds3.h"
#include "PxgParticleSystem.h"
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
    d.mGridSizeX=32;
    d.mGridSizeY=64;
    d.mGridSizeZ=128;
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
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    std::ofstream out(argv[1],std::ios::binary);
    out.write(version,sizeof(version));
    for(U n:sizes) for(U flags=0;flags<7;++flags)
    {
        Case c(n,flags);
        run(c,out);
    }
    out.close();
    if(!out) return 3;
    std::puts("Particle CUDA reference: pre-integrate and hash, 42 cases");
    return 0;
}
