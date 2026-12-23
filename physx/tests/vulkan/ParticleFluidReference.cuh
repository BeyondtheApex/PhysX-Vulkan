// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void ps_updateMaterials(const PxgParticleSystem*,const PxU32*,const PxsPBDMaterialData*,PxReal);

extern "C" __global__ void ps_solveDensityLaunch(PxgParticleSystem*,const PxU32*,PxReal,PxReal);
extern "C" __global__ void ps_applyDeltaLaunch(PxgParticleSystem*,const PxU32*,PxReal);

extern "C" __global__ void ps_updateParticleLaunch(const PxgParticleSystem*,const PxU32*,PxReal,bool);

static void fluidReference(Case& c,PxgParticleSystem& ps,std::ofstream& out)
{
    const U n=c.n;
    const U index=0;
    Device<U> active(&index,1);
    const bool potentials=c.potentials();
    // Never dereference the guard pattern through upstream's second slot.
    // Preserve the exact neighborhood above. Give its unused second rank
    // a valid particle only in the raw density experiment.
    auto copy=c.neighbors;
    for(U i=0;i<n;++i)
        if(copy[3*n*c.limit()+i]==1) copy[2*n*c.limit()+n+i]=i;
    Device<U> padded(copy.data(),copy.size());
    auto* original=ps.mCollisionIndex;
    ps.mCollisionIndex=padded.data+2*n*c.limit();
    auto& d=ps.mCommonData;
    d.mMaxDiffuseParticles=c.enableDiffuse()?n:0;
    d.mParticleContactDistance=c.radius();
    d.mParticleContactDistanceSq=c.radius()*c.radius();
    d.mParticleContactDistanceInv=1.f/c.radius();
    auto& p=ps.mData;
    p.mFlags=c.disabled()?PxU32(PxParticleFlag::eDISABLE_SELF_COLLISION):0;
    p.mNumPhaseToMaterials=groups;
    p.mFluidRestOffset=c.restOffset();
    p.mInvRestDensity=1.f/c.restDensity();
    p.mFluidSurfaceConstraintScale=c.surfaceScale();
    p.mRestDensity=c.restDensity();
    p.mRestDensityBoundary=c.boundary();
    p.mSpiky1=c.spiky1();
    p.mSpiky2=c.spiky2();
    p.mLambdaScale=c.lambda();
    const U first=4+4*groups;
    Device<U> data(c.fluid.data(),c.fluid.size());
    ps.mDerivedPBDMaterialData=reinterpret_cast<PxgPBDParticleMaterialDerived*>(data.data+4);
    ps.mSurfaceNormal=reinterpret_cast<float4*>(data.data+first);
    ps.mDiffusePotentials=reinterpret_cast<float2*>(data.data+first+4*n);
    ps.mDensity=reinterpret_cast<float*>(data.data+first+6*n);
    ps.mStaticDensity=reinterpret_cast<float*>(data.data+first+7*n);
    Device<PxgParticleSystem> instance(&ps,1);
    ps_updateMaterials<<<1,256>>>(instance.data,active.data,
        reinterpret_cast<const PxsPBDMaterialData*>(ps.mParticleMaterials),1.f/c.dt);
    check(cudaGetLastError());
    ps_calculateDensityAndPotentialLaunch<<<(n+255)/256,256>>>(instance.data,active.data,potentials);
    check(cudaGetLastError());
    data.save(c.fluid,out);
    // Run the same input with a single lookup correction. Record the
    // complete second potential stream and assert every other field agrees.
    controlDensityLaunch<<<(n+255)/256,256>>>(instance.data,active.data,potentials);
    check(cudaGetLastError());
    auto control=c.fluid;
    check(cudaMemcpy(control.data(),data.data,control.size()*4,cudaMemcpyDeviceToHost));
    for(U i=0;i<control.size();++i)
        if(control[i]!=c.fluid[i] && (i<first+4*n || i>=first+6*n || (i&1))) std::exit(9);
    out.write(reinterpret_cast<const char*>(control.data()+first+4*n),8*n);
    ps.mCollisionIndex=original;
    p.mRelaxationFactor=c.relaxation();
    Device<U> deltas(c.solved.data(),4*n);
    ps.mDelta=reinterpret_cast<float4*>(deltas.data);
    check(cudaMemcpy(data.data,c.fluid.data(),4*c.fluid.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(instance.data,&ps,sizeof(ps),cudaMemcpyHostToDevice));
    ps_solveDensityLaunch<<<(n+255)/256,256>>>(instance.data,active.data,c.coefficient(),c.step());
    check(cudaGetLastError());
    check(cudaMemcpy(c.solved.data(),deltas.data,16*n,cudaMemcpyDeviceToHost));
    ps_applyDeltaLaunch<<<(n+255)/256,256>>>(instance.data,active.data,c.step());
    check(cudaGetLastError());
    check(cudaMemcpy(c.solved.data()+4*n,ps.mAccumDeltaP,16*n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.solved.data()+8*n,ps.mDensityCollisionImpulses,8*n*c.limit(),cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(c.solved.data()),4*c.solved.size());
    if(!c.iterations()) return;
    for(U iteration=0;iteration<c.iterations();++iteration)
    {
        if(iteration)
        {
            ps_calculateDensityAndPotentialLaunch<<<(n+255)/256,256>>>(instance.data,active.data,false);
            check(cudaGetLastError());
            ps_solveDensityLaunch<<<(n+255)/256,256>>>(instance.data,active.data,c.coefficient(),c.step());
            check(cudaGetLastError());
            ps_applyDeltaLaunch<<<(n+255)/256,256>>>(instance.data,active.data,c.step());
            check(cudaGetLastError());
        }
        ps_updateParticleLaunch<<<(n+255)/256,256>>>(instance.data,active.data,1.f/c.step(),c.skipPosition());
        check(cudaGetLastError());
    }
    check(cudaMemcpy(c.updated.data(),ps.mSortedPositions_InvMass,64*n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.updated.data()+16*n,ps.mAccumDeltaP,16*n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(c.updated.data()+20*n,ps.mDensityCollisionImpulses,8*n*c.limit(),cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(c.updated.data()),4*c.updated.size());

    // Replay the whole self-contact sequence from the sorted input.
    // Padded slots can be read by the raw CUDA potential kernel only.
    const U blocks=(n+255)/256;
    check(cudaMemcpy(ps.mSortedPositions_InvMass,c.sorted.data(),64*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(ps.mUnsortedPositions_InvMass,c.state.data(),64*n,cudaMemcpyHostToDevice));
    check(cudaMemcpy(ps.mDensityCollisionImpulses,c.neighbors.data(),8*n*c.limit(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(data.data,c.fluid.data(),4*c.fluid.size(),cudaMemcpyHostToDevice));
    p.mMaxVelocity=c.maxVelocity();
    p.mLockFlags=PxU16(c.locks());
    ps.mCollisionIndex=padded.data+2*n*c.limit();
    check(cudaMemcpy(instance.data,&ps,sizeof(ps),cudaMemcpyHostToDevice));
    const bool external=(c.mode&2)!=0;
    for(U k=0;k<c.iterations();++k)
    {
        if(k<c.steps())
        {
            ps_stepParticlesLaunch<<<blocks,256>>>(instance.data,active.data,c.step(),1.f/c.dt,k==0,true,
                external,PxVec3(c.gravity.x,c.gravity.y,c.gravity.z));
            check(cudaGetLastError());
        }
        ps_calculateDensityAndPotentialLaunch<<<blocks,256>>>(instance.data,active.data,k==0 && potentials);
        check(cudaGetLastError());
        ps_solveDensityLaunch<<<blocks,256>>>(instance.data,active.data,c.coefficient(),c.step());
        check(cudaGetLastError());
        ps_applyDeltaLaunch<<<blocks,256>>>(instance.data,active.data,c.step());
        check(cudaGetLastError());
        ps_updateParticleLaunch<<<blocks,256>>>(instance.data,active.data,1.f/c.step(),false);
        check(cudaGetLastError());
    }
    if(c.steps() && !external)
    {
        ps_finalizeParticlesLaunch<<<blocks,256>>>(instance.data,0,1.f/c.dt,c.mixing());
        check(cudaGetLastError());
    }
    std::vector<U> curlWords(4*n);
    Device<U> curl(curlWords.data(),4*n);
    ps.mCurl=reinterpret_cast<float4*>(curl.data);
    check(cudaMemcpy(instance.data,&ps,sizeof(ps),cudaMemcpyHostToDevice));
    ps_vorticityConfinementLaunch<<<blocks,256>>>(instance.data,active.data);
    check(cudaGetLastError());
    ps_solveVelocityLaunch<<<blocks,256>>>(instance.data,active.data,c.dt);
    check(cudaGetLastError());
    curl.save(curlWords,out);
    ps_integrateLaunch<<<blocks,256>>>(instance.data,active.data,c.dt,c.epsilon());
    check(cudaGetLastError());
    std::vector<U> frame(32*n+2*n*c.limit());
    check(cudaMemcpy(frame.data(),ps.mSortedPositions_InvMass,64*n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(frame.data()+16*n,ps.mUnsortedPositions_InvMass,64*n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(frame.data()+32*n,ps.mDensityCollisionImpulses,8*n*c.limit(),cudaMemcpyDeviceToHost));
    out.write(reinterpret_cast<const char*>(frame.data()),4*frame.size());
}
