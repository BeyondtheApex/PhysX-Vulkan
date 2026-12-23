// SPDX-License-Identifier: Apache-2.0
#include "ParticleBoundsCases.h"
#include "PxPBDParticleSystem.h"

extern "C" __global__ void ps_updateBoundFirstPassLaunch(const PxgParticleSystem*,PxU32,bool,PxBounds3*);
extern "C" __global__ void ps_updateBoundSecondPassLaunch(PxgParticleSystem*,PxU32,const PxBounds3*,PxU32,
                                                         PxBounds3*,const PxReal*,PxU32);

static void boundsReference(std::ofstream& out)
{
    static_assert(sizeof(PxBounds3)==24 && sizeof(PxVec3)==12);
    for(auto size:boundSizes)
    {
        BoundCase c(size);
        Device<V> main(c.main.data(),c.main.size()),diffuse(c.diffuse.data(),c.diffuse.size());
        Device<U> active(&size.active,1);
        Device<float> distances(&c.distance,1);
        std::vector<PxBounds3> tiles(c.tiles+1,PxBounds3::empty());
        Device<PxBounds3> bounds(tiles.data(),tiles.size());
        PxgParticleSystem s{};
        s.mCommonData.mNumParticles=size.count;
        s.mCommonData.mMaxDiffuseParticles=size.diffuse;
        s.mNumDiffuseParticles=reinterpret_cast<int*>(active.data);
        s.mUnsortedPositions_InvMass=reinterpret_cast<float4*>(main.data);
        s.mOriginPos_InvMass=s.mUnsortedPositions_InvMass+2*size.count;
        s.mDiffusePosition_LifeTime=reinterpret_cast<float4*>(diffuse.data);
        s.mDiffuseOriginPos_LifeTime=s.mDiffusePosition_LifeTime+2*size.diffuse;
        for(U mode=0;mode<4;++mode)
        {
            s.mData.mFlags=mode&2?PxU32(PxParticleFlag::eENABLE_SPECULATIVE_CCD):0;
            Device<PxgParticleSystem> systems(&s,1);
            const dim3 block(32,32);
            ps_updateBoundFirstPassLaunch<<<c.tiles,block>>>(systems.data,0,(mode&1)!=0,bounds.data+1);
            check(cudaGetLastError());
            ps_updateBoundSecondPassLaunch<<<1,block>>>(systems.data,0,bounds.data+1,c.tiles,bounds.data,distances.data,0);
            check(cudaGetLastError());
            bounds.save(tiles,out);
            check(cudaMemcpy(&s,systems.data,sizeof(s),cudaMemcpyDeviceToHost));
            out.write(reinterpret_cast<const char*>(&s.mData.mBoundCenter),12);
        }
    }
}
