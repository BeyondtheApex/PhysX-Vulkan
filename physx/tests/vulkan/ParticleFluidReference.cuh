// SPDX-License-Identifier: Apache-2.0
extern "C" __global__ void ps_updateMaterials(const PxgParticleSystem*,const PxU32*,const PxsPBDMaterialData*,PxReal);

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
}
