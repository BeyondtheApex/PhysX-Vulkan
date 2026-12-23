// SPDX-License-Identifier: Apache-2.0
// Separate diagnostic for the original CUDA diffuse-potential kernel.
// All rank slots point to valid particles. Only the first neighbor is active.
extern "C" __global__ void ps_calculateDensityAndPotentialLaunch(PxgParticleSystem*,const PxU32*,bool);

static bool probePotential()
{
    const U n=3;
    const U phases[]={0x400000,0,0},counts[]={1,0,0};
    const U activeIndex=0;
    const PxU16 map=0;
    const V positions[]={{0,0,0,1},{.5f,0,0,1},{4,0,0,1}};
    const V velocities[]={{0,0,0,0},{1,0,0,0},{2,0,0,0}};
    const V zero={};
    Device<V> pos(positions,n),vel(velocities,n),derived(&zero,1);
    Device<PxU16> handles(&map,1);
    Device<U> flags(phases,n),contacts(counts,n),active(&activeIndex,1);
    const U blank[stride]={};
    Device<U> materialsDevice(blank,stride);
    for(U padding:{1u,2u})
    {
        U ranks[]={1,0,0,padding,0,0};
        Device<U> indices(ranks,6);
        std::vector<V> out(6,V{0,0,0,0});
        Device<V> result(out.data(),out.size());
        PxgParticleSystem ps{};
        ps.mData.mFlags=0;
        ps.mData.mSpiky1=ps.mData.mSpiky2=ps.mData.mLambdaScale=1.f;
        ps.mData.mRestDensity=ps.mData.mRestDensityBoundary=0;
        ps.mCommonData.mNumParticles=ps.mCommonData.mMaxParticles=n;
        ps.mCommonData.mMaxNeighborhood=2;
        ps.mCommonData.mMaxDiffuseParticles=1;
        ps.mCommonData.mParticleContactDistanceInv=ps.mCommonData.mParticleContactDistanceSq=1.f;
        ps.mSortedPositions_InvMass=reinterpret_cast<float4*>(pos.data);
        ps.mSortedVelocities=reinterpret_cast<float4*>(vel.data);
        ps.mCollisionIndex=indices.data;
        ps.mParticleSelfCollisionCount=contacts.data;
        ps.mSortedPhaseArray=flags.data;
        ps.mPhaseGroupToMaterialHandle=handles.data;
        ps.mDerivedPBDMaterialData=reinterpret_cast<PxgPBDParticleMaterialDerived*>(derived.data);
        ps.mParticleMaterials=reinterpret_cast<PxsParticleMaterialData*>(materialsDevice.data);
        ps.mParticleMaterialStride=sizeof(PxsPBDMaterialData);
        ps.mDensity=reinterpret_cast<float*>(result.data);
        ps.mDiffusePotentials=reinterpret_cast<float2*>(result.data+1);
        ps.mSurfaceNormal=reinterpret_cast<float4*>(result.data+3);
        Device<PxgParticleSystem> instance(&ps,1);
        ps_calculateDensityAndPotentialLaunch<<<1,256>>>(instance.data,active.data,true);
        check(cudaGetLastError());
        check(cudaMemcpy(out.data(),result.data,16*out.size(),cudaMemcpyDeviceToHost));
        std::printf("CUDA single neighbor: index=1 padding=%u density=%.9g divergence=%.9g void=%.9g\n",
                    padding,out[0].x,out[1].x,out[1].y);
        if(out[0].x!=.25f || out[1].y!=.5f) return false;
    }
    return true;
}
