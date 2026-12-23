// SPDX-License-Identifier: Apache-2.0
#include "ParticleTransferCases.h"

extern "C" __global__ void ps_updateUnsortedArrayLaunch(const PxgParticleSystem*,const PxU32*);
extern "C" __global__ void ps_updateUserBufferLaunch(const PxgParticleSystem*,const PxU32*);

static void transferReference(std::ofstream& out)
{
    Transfers t;
    Device<U> state(t.state.data(),t.state.size()),meta(t.meta.data(),t.meta.size()),user(t.user.data(),t.user.size());
    PxgParticleSimBuffer desc[t.num]={};
    for(U i=0;i<t.num;++i)
    {
        auto& b=desc[i];
        const U n=t.maxCount(i);
        U* src=user.data+t.start[i];
        b.mPositionInvMasses=reinterpret_cast<float4*>(src);
        b.mVelocities=b.mPositionInvMasses+n;
        b.mPhases=src+8*n;
        b.mRestPositions=t.rest(i)?reinterpret_cast<float4*>(src+t.restStart(i)):nullptr;
        b.mNumActiveParticles=t.counts[i];
        b.mFlags=t.masks[i];
    }
    Device<PxgParticleSimBuffer> buffers(desc,t.num);
    Device<U> offsets(t.offset,t.num);
    PxgParticleSystem s{};
    s.mCommonData.mNumParticleBuffers=t.num;
    s.mCommonData.mNumParticles=t.live;
    s.mParticleSimBuffers=buffers.data;
    s.mParticleBufferRunsum=offsets.data;
    s.mUnsortedPositions_InvMass=reinterpret_cast<float4*>(state.data);
    s.mUnsortedVelocities=s.mUnsortedPositions_InvMass+t.capacity;
    s.mUnsortedPhaseArray=meta.data+1;
    s.mRestArray=reinterpret_cast<float4*>(meta.data+t.restBase);
    U zero=0;
    Device<U> active(&zero,1);
    Device<PxgParticleSystem> systems(&s,1);
    const dim3 blocks(3,t.num);
    ps_updateUnsortedArrayLaunch<<<blocks,256>>>(systems.data,active.data);
    check(cudaGetLastError());
    ps_updateUserBufferLaunch<<<blocks,256>>>(systems.data,active.data);
    check(cudaGetLastError());
    state.save(t.state,out);
    meta.save(t.meta,out);
    user.save(t.user,out);
    check(cudaMemcpy(desc,buffers.data,sizeof(desc),cudaMemcpyDeviceToHost));
    for(const auto& b:desc) if(b.mFlags) std::exit(6);
}
