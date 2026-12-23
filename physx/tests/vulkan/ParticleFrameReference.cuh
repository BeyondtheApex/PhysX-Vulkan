// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void ps_stepParticlesLaunch(const PxgParticleSystem*,const PxU32*,PxReal,PxReal,bool,bool,bool,PxVec3);
extern "C" __global__ void ps_finalizeParticlesLaunch(const PxgParticleSystem*,PxU32,PxReal,PxReal);
extern "C" __global__ void ps_integrateLaunch(PxgParticleSystem*,const PxU32*,PxReal,PxReal);

static void frameReference(Case& c,PxgParticleSystem ps,std::ofstream& out)
{
    const U n=c.n,index=0,blocks=(n+127)/128;
    Device<U> active(&index,1);
    // Restore the pre-solve sorted snapshot. End-of-frame velocity
    // corrections exercise the averaging path independently of contacts.
    check(cudaMemcpy(ps.mSortedPositions_InvMass,c.sorted.data(),64*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(ps.mUnsortedPositions_InvMass,c.state.data(),64*n,cudaMemcpyHostToDevice));
    auto initial=c.corrections();
    Device<U> work(initial.data(),initial.size());
    ps.mDelta=reinterpret_cast<float4*>(work.data+4);
    ps.mData.mMaxVelocity=c.maxVelocity();
    ps.mData.mLockFlags=PxU16(c.locks());
    Device<PxgParticleSystem> instance(&ps,1);
    std::vector<U> scratch(16*n);
    auto write=[&](const void* src,U words) {
        check(cudaMemcpy(scratch.data(),src,4*words,cudaMemcpyDeviceToHost));
        out.write(reinterpret_cast<const char*>(scratch.data()),4*words);
    };
    const bool external=(c.mode&2)!=0;
    for(U i=0;i<c.steps();++i)
    {
        ps_stepParticlesLaunch<<<blocks,128>>>(instance.data,active.data,c.step(),1.f/c.dt,i==0,true,
            external,PxVec3(c.gravity.x,c.gravity.y,c.gravity.z));
        check(cudaGetLastError());
        write(ps.mSortedPositions_InvMass,16*n);
    }
    if(!external)
    {
        ps_finalizeParticlesLaunch<<<blocks,128>>>(instance.data,0,1.f/c.dt,c.mixing());
        check(cudaGetLastError());
    }
    write(ps.mSortedPositions_InvMass,16*n);
    ps_integrateLaunch<<<blocks,128>>>(instance.data,active.data,c.dt,c.epsilon());
    check(cudaGetLastError());
    write(ps.mUnsortedPositions_InvMass,16*n);
    work.save(initial,out);
}
