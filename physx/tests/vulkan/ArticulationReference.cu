// SPDX-License-Identifier: Apache-2.0
#include "CmSpatialVector.h"
#include "PxgArticulation.h"
#include "PxgArticulationCoreDesc.h"
#include "PxgBodySim.h"
#include "PxSpatialMatrix.h"
#include "internalConstraints2.cu"
#include "artiConstraintPrep2.cu"
#include "PxgSolverCoreDesc.h"
#include "PxgSolverBody.h"
#include "ArticulationCases.h"
#include <cstdio>
#include <cstdlib>
#include <new>

#include "PxgIslandContext.h"
using namespace physx;
extern "C" __global__ void artiComputeDependencies(PxgArticulationCoreDesc*,PxU32);
extern "C" __global__ void artiPropagateImpulses2PGS(PxgArticulationCoreDesc*,const PxgSolverCoreDesc*,
                                                     const PxgSolverSharedDesc<IterativeSolveData>*,PxU32);
extern "C" __global__ void artiPropagateImpulses2TGS(PxgArticulationCoreDesc*,const PxgSolverCoreDesc*,
                                                     const PxgSolverSharedDesc<IterativeSolveDataTGS>*,PxU32);
extern "C" __global__ void artiPropagateVelocity(PxgArticulationCoreDesc*,PxU32,float4*);
extern "C" __global__ void artiPropagateVelocityTGS(PxgArticulationCoreDesc*,PxU32,float4*);
extern "C" __global__ void updateBodiesLaunch_Part2(const PxgArticulationCoreDesc*,PxReal,bool);
extern "C" __global__ void updateBodiesLaunch_Part3(const PxgArticulationCoreDesc*,PxReal,bool);
extern "C" __global__ void updateBodiesLaunch1T(const PxgArticulationCoreDesc*,PxReal,bool);
extern "C" __global__ void stepArticulation1TTGS(const PxgArticulationCoreDesc*,float);
extern "C" __global__ void artiSaveVelocity1TPGS(PxgArticulationCoreDesc*);
extern "C" __global__ void artiApplyTgsSubstepForces(PxgArticulationCoreDesc*,float);
extern "C" __global__ void artiOutputVelocity(PxgArticulationCoreDesc*,const PxgSolverCoreDesc*,bool);
extern "C" __global__ void computeMassMatrix1T(const PxgArticulationCoreDesc*);
extern "C" __global__ void computeUnconstrainedAccelerationsLaunch1T(PxgArticulationCoreDesc*);
extern "C" __global__ void computeUnconstrainedSpatialInertiaLaunch1T(const PxgArticulationCoreDesc*);
extern "C" __global__ void computeUnconstrainedSpatialInertiaLaunchPartial1T(const PxgArticulationCoreDesc*);

extern "C" __global__ void computeUnconstrainedVelocities1TLaunch(const PxgArticulationCoreDesc*,bool,bool);

namespace cudaArticulation {
using namespace physx::vk::articulation;
void checkCuda(cudaError_t rc)
{
    if(rc!=cudaSuccess) { std::fprintf(stderr,"CUDA articulation: %s\n",cudaGetErrorString(rc)); std::exit(4); }
}
template<class T> struct Array
{
    T* p=nullptr;
    explicit Array(size_t n=1)
    {
        checkCuda(cudaMallocManaged(&p,sizeof(T)*n));
        for(size_t i=0;i<n;++i) new(p+i) T();
    }
    ~Array(){ checkCuda(cudaFree(p)); }
    T& operator[](size_t i){return p[i];}
};
__host__ __device__ PxVec3 xyz(Vec v) {return PxVec3(v.x,v.y,v.z);}
float4 xyzw(Vec v) {return make_float4(v.x,v.y,v.z,v.w);}
__host__ __device__ Vec pack(PxVec3 v,float w=0){return {v.x,v.y,v.z,w};}
__host__ __device__ Spatial pack(Cm::UnAlignedSpatialVector v){return {pack(v.top),pack(v.bottom)};}

// Call the SDK's private device routine with one lane per tree. Its slow
// path owns the entire lane's temporary joint state, so queries in a lane
// must run serially. Vulkan has no such restriction.
__global__ void evaluatePairs(PxgArticulationCoreDesc* core,const Tree* ranges,
                              const PxU32* offsets,const SelfImpulse* pairs,SelfDelta* output)
{
    const PxU32 a=blockIdx.x*32+threadIdx.x;
    if(a>=core->nbArticulations) return;
    const PxU32 lane=threadIdx.x,first=ranges[a].first;
    const auto& tree=core->mArticulationBlocks[blockIdx.x];
    auto* l=core->mArticulationLinkBlocks+blockIdx.x*core->mMaxLinksPerArticulation;
    auto* d=core->mArticulationDofBlocks+blockIdx.x*core->mMaxDofsPerArticulation;
    for(PxU32 index=offsets[a];index<offsets[a+1];++index)
    {
        SelfImpulse query=pairs[index];
        PxU32 u=query.a-first,v=query.b-first;
        Cm::UnAlignedSpatialVector i0(xyz(query.impulse0.top),xyz(query.impulse0.bottom));
        Cm::UnAlignedSpatialVector i1(xyz(query.impulse1.top),xyz(query.impulse1.bottom)),dv0,dv1;
        PxU32 x=u,y=v,steps=0;
        while(x!=y)
        {
            if(x>y) x=l[x].mParents[lane];
            else y=l[y].mParents[lane];
            ++steps;
        }
        // Longer chains exceed the SDK's local tendon stack. Strip the
        // distal part using the SDK propagation functions, evaluate the
        // remaining pair unchanged, then restore the distal velocity.
        PxU32 ids[64],n=0;
        PxReal q[64][3];
        while(steps>DY_ARTICULATION_TENDON_MAX_SIZE)
        {
            if(v==y || n==64) { asm("trap;"); return; }
            const auto& link=l[v];
            const PxVec3 r(link.mRw_x[lane],link.mRw_y[lane],link.mRw_z[lane]);
            q[n][0]=q[n][1]=q[n][2]=0;
            i1=-propagateImpulseW<WriteToProvidedQstZ>(r,d+link.mJointOffset[lane],-i1,
                 link.mDofs[lane],lane,nullptr,0.f,q[n]);
            ids[n++]=v;
            v=link.mParents[lane];
            --steps;
        }
        getImpulseSelfResponse(u,v,l[u],l[v],i0,i1,dv0,dv1,tree,l,d,lane);
        while(n)
        {
            const auto& link=l[ids[--n]];
            const PxVec3 r(link.mRw_x[lane],link.mRw_y[lane],link.mRw_z[lane]);
            dv1=propagateAccelerationW_child2ParentPreLoaded<ReadFromProvidedQstZ>(
                r,d+link.mJointOffset[lane],dv1,link.mDofs[lane],lane,q[n],nullptr);
        }
        output[index]={pack(dv0),pack(dv1)};
    }
}

// setupInternalConstraints shares one set of drive errors per warp.
// Invoke the pinned routine without requiring spatial/fixed tendon buffers.
__global__ void setupRows(PxgArticulationCoreDesc* core,float stepDt,bool tgs)
{
    const PxU32 a=blockIdx.x*32+threadIdx.x;
    if(a>=core->nbArticulations) return;
    setupInternalConstraints(core->mArticulationBlocks[blockIdx.x],
        core->mArticulationLinkBlocks+blockIdx.x*core->mMaxLinksPerArticulation,
        core->mArticulationDofBlocks+blockIdx.x*core->mMaxDofsPerArticulation,
        stepDt,core->dt,1.f/core->dt,tgs,threadIdx.x);
}

Blocks readBlocks(const PxgSpatialMatrixBlock& src,PxU32 lane)
{
    Dy::SpatialMatrix m;
    loadSpatialMatrix(src,lane,m);
    Blocks result;
    for(unsigned i=0;i<3;++i)
    {
        result.topLeft[i]=pack(m.topLeft[i]);
        result.topRight[i]=pack(m.topRight[i]);
        result.bottomLeft[i]=pack(m.bottomLeft[i]);
    }
    return result;
}

template<class T> bool writeArray(FILE* file,const std::vector<T>& values)
{
    return values.empty() || std::fwrite(values.data(),sizeof(T),values.size(),file)==values.size();
}

// updateBodiesLaunch1T narrows mJointOffset to PxU8 during TGS position
// enforcement. Preserve the original output AND run the unchanged kernel on
// individual parent/child pairs with a zero offset. Only pose and local axes
// enter the enforcement math. A fixed root excludes unrelated momentum work.
bool isolatedPositions(const regression::articulation::Batch& b,PxU32 nl,PxU32 nd,
                       Array<PxgArticulationBlockLinkData>& links,Array<PxgArticulationBlockDofData>& dofs,
                       std::vector<float>& positions)
{
    std::vector<PxU32> ids;
    for(PxU32 i=0;i<b.links.size();++i)
    {
        const auto& l=b.links[i];
        if(b.trees[l.tree].dofs>256 && l.dofs) ids.push_back(i);
    }
    if(ids.empty()) return true;
    const PxU32 n=PxU32(ids.size()),blocks=(n+31)/32;
    Array<PxgArticulationCoreDesc> core;
    Array<PxgArticulation> arts(n);
    Array<PxgArticulationBlockData> trees(blocks);
    Array<PxgArticulationBlockLinkData> pairs(2*blocks);
    Array<PxgArticulationBlockDofData> axes(3*blocks);
    Array<float> p(3*n),v(3*n),acc(3*n);
    auto& c=core[0];
    c.nbArticulations=n;
    c.isExternalForcesEveryTgsIterationEnabled=false;
    c.articulations=arts.p;
    c.mMaxLinksPerArticulation=2;
    c.mMaxDofsPerArticulation=3;
    c.mArticulationBlocks=trees.p;
    c.mArticulationLinkBlocks=pairs.p;
    c.mArticulationDofBlocks=axes.p;
    for(PxU32 k=0;k<n;++k)
    {
        const auto& l=b.links[ids[k]];
        const auto t=b.trees[l.tree];
        const PxU32 lane=l.tree%32,index=l.tree/32,src=index*nl+(ids[k]-t.first);
        const PxU32 bidx=k/32,dst=k%32;
        auto& tree=trees[bidx];
        tree.mNumLinks[dst]=2;
        tree.mTotalDofs[dst]=l.dofs;
        tree.mStateDirty[dst]=0;
        tree.mFlags[dst]=PxArticulationFlag::eFIX_BASE;
        tree.mArticulationIndex[dst]=k;
        arts[k].jointPositions=p.p+3*k;
        arts[k].jointVelocities=v.p+3*k;
        arts[k].jointAccelerations=acc.p+3*k;
        pairs[bidx*2].mAccumulatedPose.q[dst]=links[index*nl+(l.parent-t.first)].mAccumulatedPose.q[lane];
        auto& child=pairs[bidx*2+1];
        child.mAccumulatedPose.q[dst]=links[src].mAccumulatedPose.q[lane];
        child.mRelativeQuat[dst]=links[src].mRelativeQuat[lane];
        child.mParents[dst]=child.mJointOffset[dst]=0;
        child.mJointType[dst]=PxU8(l.jointType);
        child.mDofs[dst]=PxU8(l.dofs);
        for(PxU32 j=0;j<l.dofs;++j)
        {
            auto& d=axes[bidx*3+j];
            const auto& original=dofs[index*nd+(l.dof-t.dof)+j];
            d.mJointPositions[dst]=original.mJointPositions[lane];
            d.mJointVelocities[dst]=d.mJointUnconstrainedVelocities[dst]=d.mJointAccel[dst]=0;
            storeSpatialVector(d.mLocalMotionMatrix,loadSpatialVector(original.mLocalMotionMatrix,lane),dst);
        }
    }
    updateBodiesLaunch1T<<<(blocks+3)/4,dim3(32,4)>>>(core.p,b.gravityDt.w,false);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    for(PxU32 k=0;k<n;++k)
    {
        const auto& l=b.links[ids[k]];
        for(PxU32 j=0;j<l.dofs;++j) positions[l.dof+j]=p[3*k+j];
    }
    return true;
}

template<class Advance> bool publishFrames(FILE* file,const regression::articulation::Batch& b,Array<PxgArticulationCoreDesc>& core,
             Array<PxgArticulation>& arts,Array<PxgArticulationBlockData>& trees,Advance advance)
{
    const PxU32 n=PxU32(b.trees.size()),count=PxU32(b.links.size()),groups=(n+127)/128;
    Array<PxgSolverBodySleepData> sleep(n);
    Array<PxgArticulationLinkSleepData> linkSleep(count);
    Array<PxgArticulationLink> bodies(count);
    Array<float> counters(count);
    Array<PxTransform> poses(count);
    Array<Cm::UnAlignedSpatialVector> acceleration(count),incoming(count);
    auto& c=core[0];
    c.articulationSleepData=sleep.p;
    c.isSleepingDisabled=b.disableSleep;
    for(PxU32 a=0;a<n;++a)
    {
        const PxU32 first=b.trees[a].first;
        auto& art=arts[a];
        art.links=bodies.p+first;
        art.linkBody2Worlds=poses.p+first;
        art.linkWakeCounters=counters.p+first;
        art.linkSleepData=linkSleep.p+first;
        art.motionAccelerations=acceleration.p+first;
        art.linkIncomingJointForces=incoming.p+first;
        trees[a/32].mSleepThreshold[a%32]=b.sleep[a].threshold;
        sleep[a].wakeCounter=b.sleep[a].wake;
        sleep[a].internalFlags=b.sleep[a].flags;
    }
    for(PxU32 i=0;i<count;++i)
    {
        const auto& v=b.initial[i];
        bodies[i].initialAngVelXYZ_penBiasClamp=xyzw(v.angularClamp);
        bodies[i].initialLinVelXYZ_invMassW=xyzw(v.linearInvMass);
        counters[i]=v.sleepLinearWake.w;
        linkSleep[i].sleepLinVelAccXYZ=xyzw(v.sleepLinearWake);
        linkSleep[i].sleepLinVelAccXYZ.w=0;
        linkSleep[i].sleepAngVelAccXYZ=xyzw(v.sleepAngular);
    }
    for(unsigned frame=0;frame<regression::articulation::frameCount;++frame)
    {
        if(!advance(frame)) return false;
        updateBodiesLaunch_Part2<<<dim3(groups,1,(c.mMaxLinksPerArticulation+3)/4),dim3(32,4,4)>>>(core.p,b.gravityDt.w,!b.tgs);
        checkCuda(cudaGetLastError());
        updateBodiesLaunch_Part3<<<groups,dim3(32,4)>>>(core.p,b.gravityDt.w,!b.tgs);
        checkCuda(cudaGetLastError());
        checkCuda(cudaDeviceSynchronize());
        std::vector<TreeSleep> state(n);
        std::vector<PublishedLink> results(count);
        for(PxU32 a=0;a<n;++a)
        {
            state[a]={b.sleep[a].threshold,sleep[a].wakeCounter,sleep[a].internalFlags,0};
            const auto t=b.trees[a];
            for(PxU32 j=0;j<t.count;++j)
            {
                const PxU32 i=t.first+j;
                const auto& q=poses[i].q;
                const auto w=bodies[i].initialAngVelXYZ_penBiasClamp,v=bodies[i].initialLinVelXYZ_invMassW;
                const auto lin=linkSleep[i].sleepLinVelAccXYZ,ang=linkSleep[i].sleepAngVelAccXYZ;
                const auto velocity=pack(arts[a].motionVelocities[j]);
                if(w.x!=velocity.top.x || w.y!=velocity.top.y || w.z!=velocity.top.z ||
                   v.x!=velocity.bottom.x || v.y!=velocity.bottom.y || v.z!=velocity.bottom.z) return false;
                results[i]={pack(poses[i].p),{q.x,q.y,q.z,q.w},{w.x,w.y,w.z,w.w},{v.x,v.y,v.z,v.w},
                            pack(acceleration[i]),pack(incoming[i]),{lin.x,lin.y,lin.z,counters[i]},{ang.x,ang.y,ang.z,ang.w}};
            }
        }
        if(!writeArray(file,state) || !writeArray(file,results)) return false;
    }
    return true;
}

// Use the SDK implementation unchanged. Slabs in PhysX are dense
// [slab][local link][tree] with a separate uint2 of dirty endpoints.
__global__ void reduceSlabs(PxgArticulationCoreDesc* core,const ImpulseRange* spans)
{
    const unsigned lane=threadIdx.x,a=blockIdx.x*32+lane;
    if(a>=core->nbArticulations) return;
    auto& tree=core->mArticulationBlocks[blockIdx.x];
    if(!(tree.mStateDirty[lane]&PxgArtiStateDirtyFlag::eHAS_IMPULSES)) return;
    const unsigned refs=spans[a].references;
    averageLinkImpulsesAndPropagate(core->slabHasChanges,core->impulses,tree,
        core->mArticulationLinkBlocks+blockIdx.x*core->mMaxLinksPerArticulation,
        core->mArticulationDofBlocks+blockIdx.x*core->mMaxDofsPerArticulation,
        a,core->mMaxLinksPerArticulation,core->nbArticulations,core->nbSlabs,
        tree.mNumLinks[lane],lane,refs?1.f/float(refs):0.f);
    tree.mStateDirty[lane]=PxgArtiStateDirtyFlag::eVEL_DIRTY;
}

bool applySlabs(PxgArticulationCoreDesc& c,const regression::articulation::SlabCases& batch)
{
    const PxU32 n=c.nbArticulations,nl=c.mMaxLinksPerArticulation;
    Array<ImpulseRange> spans(n);
    Array<uint2> dirty(n*batch.width);
    Array<Cm::UnAlignedSpatialVector> z(size_t(n)*nl*batch.width);
    for(PxU32 i=0;i<n*batch.width;++i) dirty[i]=make_uint2(PX_MAX_U32,PX_MAX_U32);
    for(PxU32 a=0;a<n;++a)
    {
        const auto r=spans[a]=batch.spans[a];
        for(PxU32 s=0;s<r.count;++s)
        {
            const auto& slot=batch.slots[r.first+s];
            if(slot.link0==PX_MAX_U32 && slot.link1==PX_MAX_U32) continue;
            c.mArticulationBlocks[a/32].mStateDirty[a%32]|=PxgArtiStateDirtyFlag::eHAS_IMPULSES;
            dirty[s*n+a]=make_uint2(slot.link0,slot.link1);
            if(slot.link0!=PX_MAX_U32) z[(s*nl+slot.link0)*n+a]=Cm::UnAlignedSpatialVector{xyz(slot.z0.top),xyz(slot.z0.bottom)};
            if(slot.link1!=PX_MAX_U32) z[(s*nl+slot.link1)*n+a]=Cm::UnAlignedSpatialVector{xyz(slot.z1.top),xyz(slot.z1.bottom)};
        }
    }
    c.nbSlabs=batch.width;
    c.slabHasChanges=dirty.p;
    c.impulses=z.p;
    reduceSlabs<<<(n+31)/32,32>>>(&c,spans.p);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    c.nbSlabs=0;
    c.slabHasChanges=nullptr;
    c.impulses=nullptr;
    for(PxU32 i=0;i<n*batch.width;++i)
        if(dirty[i].x!=PX_MAX_U32 || dirty[i].y!=PX_MAX_U32) return false;
    return true;
}

// Build the SDK's native dependency input, then let forwardDynamic2
// select the common links, reduce slabs and emit partition velocities.
template<class State,class Output>
bool partitionTrace(FILE* file,PxgArticulationCoreDesc& c,const regression::articulation::Batch& b,
                    State writeState,Output writeOutput)
{
    using regression::articulation::PartitionCases;
    const PartitionCases batch(b);
    const PxU32 n=c.nbArticulations,nl=c.mMaxLinksPerArticulation,blocks=(n+31)/32;
    const PxU32 rounds=batch.rounds,width=batch.width,words=(nl+63)/64,step=blocks*words;
    Array<PxgArticulationBitFieldData> paths(step*nl),temporary(3*step),up(step*rounds);
    Array<PxU32> holding(n*rounds),refs(n*((width+31)/32));
    Array<float> scales(n*rounds);
    Array<uint4> masks(n*rounds*width);
    Array<uint2> dirty(n*width);
    Array<Cm::UnAlignedSpatialVector> z(size_t(n)*nl*width);
    Array<float4> velocities(2*width*blocks*96);
    Array<PxgSolverCoreDesc> solver;
    Array<PxgSolverSharedDesc<IterativeSolveData>> pgs(blocks);
    Array<PxgSolverSharedDesc<IterativeSolveDataTGS>> tgs(blocks);
    Array<PxgIslandContext> island;
    Array<ImpulseRange> spans(n);
    island[0].mBodyCount=island[0].mBodyStartIndex=0;
    solver[0].islandContextPool=island.p;
    c.nbSlabs=width;
    c.slabHasChanges=dirty.p;
    c.impulses=z.p;
    c.slabDirtyMasks=masks.p;
    c.mTempPathToRootBitFieldBlocks=temporary.p;
    c.mTempSharedBitFieldBlocks=temporary.p+step;
    c.mTempRootBitFieldBlocks=temporary.p+2*step;
    c.mPathToRootsPerPartition=up.p;
    c.mPathToRootBitFieldBlocks=paths.p;
    c.mImpulseHoldingLink=holding.p;
    c.mPartitionAverageScale=scales.p;
    auto outputIndex=[=](PxU32 s,PxU32 a,PxU32 side){return ((2*s+side)*blocks+a/32)*96+a%32;};
    for(PxU32 i=0;i<n*width;++i) dirty[i]=make_uint2(PX_MAX_U32,PX_MAX_U32);
    for(PxU32 i=0;i<n*width*rounds;++i) masks[i]=make_uint4(PX_MAX_U32,0,PX_MAX_U32,0);
    for(PxU32 a=0;a<n;++a)
    {
        const Tree t=b.trees[a];
        for(PxU32 i=0;i<t.count;++i)
        {
            for(PxU32 j=i;;j=b.links[t.first+j].parent-t.first)
            {
                paths[(a/32*nl+i)*words+j/64].bitField[a%32]|=PxU64(1)<<(j%64);
                if(!j) break;
            }
        }
        spans[a]=batch.spans[a];
        spans[a].references=0; // final SDK sweep counts dirty slabs
        for(PxU32 s=0;s<spans[a].count;++s)
        {
            refs[a+(s/32)*n]|=1u<<(s%32);
            for(PxU32 r=0;r<rounds;++r)
            {
                const auto& slot=batch.slots[r][spans[a].first+s];
                masks[(r*width+s)*n+a]=make_uint4(slot.link0,outputIndex(s,a,0),slot.link1,outputIndex(s,a,1));
            }
        }
    }
    auto sync=[](){checkCuda(cudaGetLastError());checkCuda(cudaDeviceSynchronize());};
    artiComputeDependencies<<<blocks,32>>>(&c,rounds);
    sync();
    // The pinned SDK indexes a partition's multiword path table at
    // warp + word, so adjacent warps can write different bits to the
    // same address. Measure the raw discrepancy before isolating those
    // two kernels. Keep the global tree stride and unmodified kernels.
    const bool overlap=blocks>1 && words>1;
    const PxU32 launches=overlap?blocks:1;
    Array<PxgArticulationCoreDesc> views(launches);
    for(PxU32 i=0;i<launches;++i)
    {
        auto& d=views[i];
        d=c;
        d.slabHasChanges+=32*i;
        d.impulses+=32*i;
        d.slabDirtyMasks+=32*i;
        d.mTempPathToRootBitFieldBlocks+=i*words;
        d.mTempSharedBitFieldBlocks+=i*words;
        d.mTempRootBitFieldBlocks+=i*words;
        d.mPathToRootsPerPartition+=i*words;
        d.mPathToRootBitFieldBlocks+=i*words*nl;
        d.mImpulseHoldingLink+=32*i;
        d.mPartitionAverageScale+=32*i;
        d.mArticulationBlocks+=i;
        d.mArticulationLinkBlocks+=i*nl;
        d.mArticulationDofBlocks+=i*c.mMaxDofsPerArticulation;
        pgs[i].iterativeData.solverEncodedReferenceCount=refs.p+32*i;
        tgs[i].iterativeData.solverEncodedReferenceCount=refs.p+32*i;
    }
    auto pathErrors=[&](bool raw)
    {
        PxU32 errors=0;
        for(PxU32 r=1;r<rounds;++r)
            for(PxU32 a=0;a<n;++a)
                for(PxU32 w=0;w<words;++w)
                {
                    PxU64 expected=0;
                    const auto& span=spans[a];
                    for(PxU32 s=0;s<span.count;++s)
                    {
                        const auto& slot=batch.slots[r-1][span.first+s];
                        if(slot.link0!=PX_MAX_U32) expected|=paths[(a/32*nl+slot.link0)*words+w].bitField[a%32];
                        if(slot.link1!=PX_MAX_U32) expected|=paths[(a/32*nl+slot.link1)*words+w].bitField[a%32];
                    }
                    if(up[r*step+a/32*(raw?1:words)+w].bitField[a%32]!=expected) ++errors;
                }
        return errors;
    };
    if(overlap)
    {
        std::printf("CUDA partition dependencies: %u raw path mismatches for %u blocks, %u words\n",
                    pathErrors(true),blocks,words);
        for(PxU32 i=0;i<blocks;++i)
            artiComputeDependencies<<<1,PxMin(32u,n-32*i)>>>(views.p+i,rounds);
        sync();
    }
    if(pathErrors(false)) return false;
    for(PxU32 r=0;r<rounds;++r)
    {
        for(PxU32 a=0;a<n;++a)
        {
            if(PartitionCases::gap(a,r)) continue;
            c.mArticulationBlocks[a/32].mStateDirty[a%32]|=PxgArtiStateDirtyFlag::eHAS_IMPULSES;
            for(PxU32 s=0;s<spans[a].count;++s)
            {
                const auto& slot=batch.slots[r][spans[a].first+s];
                if(dirty[s*n+a].x!=PX_MAX_U32 || dirty[s*n+a].y!=PX_MAX_U32) return false;
                dirty[s*n+a]=make_uint2(slot.link0,slot.link1);
                if(slot.link0!=PX_MAX_U32) z[(s*nl+slot.link0)*n+a]=Cm::UnAlignedSpatialVector(xyz(slot.z0.top),xyz(slot.z0.bottom));
                if(slot.link1!=PX_MAX_U32) z[(s*nl+slot.link1)*n+a]=Cm::UnAlignedSpatialVector(xyz(slot.z1.top),xyz(slot.z1.bottom));
            }
        }
        if(r+1==rounds)
        {
            reduceSlabs<<<blocks,32>>>(&c,spans.p);
            sync();
            if(!writeState() || !writeOutput() || !writeOutput()) return false;
            break;
        }
        checkCuda(cudaMemset(velocities.p,0xff,2*width*blocks*96*sizeof(float4)));
        for(PxU32 i=0;i<launches;++i)
        {
            const PxU32 grid=overlap?1:blocks,lanes=overlap?PxMin(32u,n-32*i):32u;
            if(b.tgs) artiPropagateImpulses2TGS<<<grid,lanes>>>(views.p+i,solver.p,tgs.p+i,r+1);
            else artiPropagateImpulses2PGS<<<grid,lanes>>>(views.p+i,solver.p,pgs.p+i,r+1);
        }
        if(b.tgs) artiPropagateVelocityTGS<<<dim3(blocks,width),32>>>(&c,r+1,velocities.p);
        else artiPropagateVelocity<<<dim3(blocks,width),32>>>(&c,r+1,velocities.p);
        sync();
        if(!writeState()) return false;
        std::vector<PxU32> ids(n,PX_MAX_U32);
        std::vector<Spatial> samples;
        for(PxU32 a=0;a<n;++a)
        {
            if(PartitionCases::gap(a,r+1)) continue;
            const PxU32 link=holding[(r+1)*n+a];
            if(link>=b.trees[a].count || c.mArticulationBlocks[a/32].mLinkWithDeferredImpulse[a%32]!=link)
                return false;
            ids[a]=link;
            samples.push_back(pack(loadSpatialVector(c.mArticulationLinkBlocks[a/32*nl+link].mScratchImpulse,a%32)));
            for(PxU32 s=0;s<spans[a].count;++s)
            {
                const auto& slot=batch.slots[r+1][spans[a].first+s];
                for(PxU32 k=0;k<2;++k)
                {
                    if((k?slot.link1:slot.link0)==PX_MAX_U32) continue;
                    const auto at=outputIndex(s,a,k);
                    const auto x=velocities[at],y=velocities[at+32];
                    samples.push_back({b.tgs?Vec{x.w,y.x,y.y,0}:Vec{y.x,y.y,y.z,0},{x.x,x.y,x.z,0}});
                    if(b.tgs)
                    {
                        const auto d=velocities[at+64];
                        samples.push_back({{d.y,d.z,d.w,0},{y.z,y.w,d.x,0}});
                    }
                }
            }
        }
        if(!writeArray(file,ids) || !writeArray(file,samples)) return false;
    }
    c.nbSlabs=0;
    c.slabHasChanges=nullptr;
    c.impulses=nullptr;
    c.slabDirtyMasks=nullptr;
    c.mTempPathToRootBitFieldBlocks=c.mTempSharedBitFieldBlocks=c.mTempRootBitFieldBlocks=nullptr;
    c.mPathToRootsPerPartition=c.mPathToRootBitFieldBlocks=nullptr;
    c.mImpulseHoldingLink=nullptr;
    c.mPartitionAverageScale=nullptr;
    return true;
}

}
#include "ArticulationContactReference.cuh"
namespace cudaArticulation {
bool writeBatch(FILE* file,const regression::articulation::Batch& b)
{
    const PxU32 n=PxU32(b.trees.size()),blocks=(n+31)/32;
    PxU32 nl=1,nd=1;
    for(auto t:b.trees) { nl=PxMax(nl,t.count); nd=PxMax(nd,t.dofs); }
    Array<Cm::UnAlignedSpatialVector> flat(b.links.size());
    Array<PxgArticulationCoreDesc> core;
    Array<PxgArticulation> arts(n);
    Array<PxgBodySim> bodies(n);
    Array<PxU32> solver(n);
    Array<float> efforts(b.dofs.size()+1);
    Array<float> scales(b.links.size()),cfm(b.links.size());
    Array<PxSpatialMatrix> matrices(b.links.size());
    Array<PxNodeIndex> nodes(n+2);
    Array<PxgArticulationBlockData> trees(blocks);
    Array<PxgArticulationBlockLinkData> links(blocks*nl);
    Array<PxgArticulationBlockDofData> dofs(blocks*nd);
    Array<PxgArticulationLinkProp> props(b.links.size());
    Array<Cm::UnAlignedSpatialVector> acc(b.links.size()),isolated(b.links.size());
    auto& c=core[0];
    c.nbArticulations=n;
    c.articulationOffset=2;
    c.islandNodeIndices=nodes.p;
    c.mBodySimBufferDeviceData=bodies.p;
    c.articulations=arts.p;
    c.solverBodyIndices=solver.p;
    c.invLengthScale=1.f;
    c.mMaxLinksPerArticulation=nl;
    c.mMaxDofsPerArticulation=nd;
    c.mArticulationBlocks=trees.p;
    c.mArticulationLinkBlocks=links.p;
    c.mArticulationDofBlocks=dofs.p;
    c.gravity=xyz(b.gravityDt);
    c.dt=b.gravityDt.w;
    c.isExternalForcesEveryTgsIterationEnabled=b.substeps;
    for(PxU32 a=0;a<n;++a)
    {
        const Tree t=b.trees[a];
        const PxU32 lane=a%32;
        nodes[a+2]=PxNodeIndex(n-1-a);
        bodies[n-1-a].articulationRemapId=a;
        auto& art=arts[a];
        art.data.numLinks=PxU16(t.count);
        art.data.numJointDofs=PxU16(t.dofs);
        art.data.confiDirty=false;
        art.data.gpuDirtyFlag=art.data.updateDirty=0;
        trees[a/32].mNumLinks[lane]=t.count;
        trees[a/32].mTotalDofs[lane]=t.dofs;
        trees[a/32].mArticulationIndex[lane]=a;
        art.linkProps=props.p+t.first;
        art.jointForce=efforts.p+t.dof;
        art.spatialResponseMatrixW=matrices.p+t.first;
        art.cfmScale=scales.p+t.first;
        art.cfms=cfm.p+t.first;
        art.motionVelocities=flat.p+t.first;
        trees[a/32].mMotionVelocitiesPtr[lane]=art.motionVelocities;
        trees[a/32].mFlags[lane]=b.links[t.first].fixedBase?PxArticulationFlag::eFIX_BASE:0;
        if(a%2) trees[a/32].mFlags[lane]|=PxArticulationFlag::eDRIVE_LIMITS_ARE_FORCES;
        art.externalAccelerations=(b.links[t.first].flags&HasAcceleration)?acc.p+t.first:nullptr;
        art.zAForces=isolated.p+t.first;
        for(PxU32 i=0;i<t.count;++i)
        {
            auto& l=links[a/32*nl+i];
            const Link& s=b.links[t.first+i];
            art.linkProps[i].invInertiaXYZ_invMass=xyzw(s.inverseInertiaMass);
            const auto& f=b.frames[t.first+i];
            l.mParentPose.p[lane]=xyzw(f.parentP);
            l.mParentPose.q[lane]=xyzw(f.parentQ);
            l.mChildPose.p[lane]=xyzw(f.childP);
            l.mChildPose.q[lane]=xyzw(f.childQ);
            l.mAccumulatedPose.p[lane]=xyzw(s.position);
            l.mAccumulatedPose.q[lane]=xyzw(s.rotation);
            l.mParents[lane]=s.parent-t.first;
            l.mJointOffset[lane]=s.dof-t.dof;
            l.mDofs[lane]=PxU8(s.dofs);
            l.mJointType[lane]=PxU8(s.jointType);
            scales[t.first+i]=s.cfmScale;
            l.mRw_x[lane]=s.rw.x;
            l.mRw_y[lane]=s.rw.y;
            l.mRw_z[lane]=s.rw.z;
            l.mDisableGravity[lane]=(s.flags&DisableGravity)!=0;
            l.mRetainsAcceleration[lane]=(s.flags&RetainAcceleration)!=0;
            l.mLinDampingX_AngDampingY_maxLinVelSqZ_maxAngVelSqW[lane]=xyzw(s.dampingLimits);
            storeSpatialVector(l.mMotionVelocity,{xyz(s.angular),xyz(s.linear)},lane);
            if(art.externalAccelerations)
                art.externalAccelerations[i]=Cm::UnAlignedSpatialVector(xyz(s.externalLinear),xyz(s.externalAngular));
        }
        for(PxU32 i=0;i<t.dofs;++i)
        {
            auto& d=dofs[a/32*nd+i];
            const Dof& s=b.dofs[t.dof+i];
            const auto& ctrl=b.controls[t.dof+i];
            d.mDofIds[lane]=PxU8(ctrl.axis);
            d.mMotion[lane]=PxU8(ctrl.motion);
            d.mJointPositions[lane]=ctrl.state.x;
            auto& data=d.mConstraintData;
            data.mDriveType[lane]=ctrl.driveType;
            data.mDriveTargetPos[lane]=ctrl.state.y;
            data.mDriveTargetVel[lane]=ctrl.state.z;
            data.mDeprecatedFrictionCoefficient[lane]=ctrl.state.w;
            data.mDriveStiffness[lane]=ctrl.gains.x;
            data.mDamping[lane]=ctrl.gains.y;
            data.mMaxForce[lane]=ctrl.gains.z;
            data.mMaxEffort[lane]=ctrl.gains.w;
            data.mSpeedEffortGradient[lane]=ctrl.limits.z;
            data.mVelocityDependentResistance[lane]=ctrl.limits.w;
            data.mStaticFrictionEffort[lane]=ctrl.friction.x;
            data.mDynamicFrictionEffort[lane]=ctrl.friction.y;
            data.mViscousFrictionCoefficient[lane]=ctrl.friction.z;
            data.mMaxActuatorVelocity[lane]=ctrl.friction.w;
            data.mLimits_LowLimitX_highLimitY[lane]=make_float2(ctrl.limits.x,ctrl.limits.y);
            data.mLimitError_LowX_highY[lane]=make_float2(0,0);
            data.mDriveImpulse[lane]=data.mHighImpulse[lane]=data.mLowImpulse[lane]=data.mAccumulatedFrictionImpulse[lane]=1.f;
            d.mJointVelocities[lane]=s.angularSpeed.w;
            d.mConstraintData.mArmature[lane]=s.armatureEffort.x;
            d.mConstraintData.mExternalEffort[lane]=s.armatureEffort.z;
            art.jointForce[i]=s.armatureEffort.y;
            d.mInvStIsT_x[lane]=d.mInvStIsT_y[lane]=d.mInvStIsT_z[lane]=0.f;
            d.mConstraintData.mMaxJointVelocity[lane]=s.linear.w;
            storeSpatialVector(b.local?d.mLocalMotionMatrix:d.mWorldMotionMatrix,{xyz(s.angularSpeed),xyz(s.linear)},lane);
        }
    }
    // Exercise the cached (unchanged configuration) forward velocity path.
    if(b.local)
    {
        computeUnconstrainedVelocities1TLaunch<<<(blocks+3)/4,dim3(32,4)>>>(core.p,false,false);
        checkCuda(cudaGetLastError());
    }
    computeUnconstrainedSpatialInertiaLaunchPartial1T<<<(blocks+3)/4,dim3(32,4)>>>(core.p);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<Inertia> result(b.links.size());
    std::vector<Motion> velocities(b.links.size());
    std::vector<WorldColumn> world(b.dofs.size());
    for(PxU32 a=0;a<n;++a)
    {
        const Tree t=b.trees[a];
        const PxU32 lane=a%32;
        if(std::fwrite(&trees[a/32].mCOM_TotalInvMassW[lane],16,1,file)!=1) return false;
        for(PxU32 i=0;i<t.count;++i)
        {
            const auto& l=links[a/32*nl+i];
            Inertia& r=result[t.first+i];
            if(b.local)
            {
                auto v=pack(loadSpatialVector(l.mMotionVelocity,lane));
                velocities[t.first+i]={v.top,v.bottom,i?Vec{l.mRw_x[lane],l.mRw_y[lane],l.mRw_z[lane],0}:Vec{}};
            }
            PxMat33 m;
            loadPxMat33(l.mIsolatedInertia,lane,m);
            r.column0Mass=pack(m.column0,l.mMass[lane]);
            r.column1=pack(m.column1);
            r.column2=pack(m.column2);
            r.coriolis=pack(loadSpatialVector(l.mCoriolis,lane));
            r.externalZ=pack(loadSpatialVector(l.mZAVector,lane));
            r.internalZ=pack(loadSpatialVector(l.mZAIntVector,lane));
            r.bias=pack(loadSpatialVector(l.mBiasForce,lane));
            if(b.substeps) r.isolatedZ=pack(isolated[t.first+i]);
            if(arts[a].externalAccelerations) r.nextAcceleration=pack(acc[t.first+i]);
        }
    }
    if(std::fwrite(result.data(),sizeof(Inertia),result.size(),file)!=result.size()) return false;
    for(PxU32 a=0;b.local && a<n;++a)
    {
        const Tree t=b.trees[a];
        for(PxU32 i=0;i<t.dofs;++i)
        {
            const auto& d=dofs[a/32*nd+i];
            const auto col=loadSpatialVector(d.mWorldMotionMatrix,a%32);
            world[t.dof+i]={pack(col.top,d.mJointVelocities[a%32]),pack(col.bottom)};
        }
    }
    if(b.local && (!writeArray(file,velocities) || !writeArray(file,world))) return false;
    computeUnconstrainedSpatialInertiaLaunch1T<<<(blocks+3)/4,dim3(32,4)>>>(core.p);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<Subtree> subtrees(b.links.size());
    std::vector<Projection> projection(b.dofs.size());
    std::vector<Blocks> inverse(n);
    for(PxU32 a=0;a<n;++a)
    {
        const Tree t=b.trees[a];
        const PxU32 lane=a%32;
        inverse[a]=readBlocks(trees[a/32].mInvSpatialArticulatedInertia,lane);
        for(PxU32 i=0;i<t.count;++i)
        {
            const auto& l=links[a/32*nl+i];
            subtrees[t.first+i]={readBlocks(l.mSpatialArticulatedInertia,lane),
                                 pack(loadSpatialVector(l.mZAVector,lane)),
                                 pack(loadSpatialVector(l.mZAIntVector,lane))};
        }
        for(PxU32 i=0;i<t.dofs;++i)
        {
            const auto& d=dofs[a/32*nd+i];
            projection[t.dof+i]={pack(loadSpatialVector(d.mIsW,lane)),pack(loadSpatialVector(d.mIsInvDW,lane)),
                {d.mInvStIsT_x[lane],d.mInvStIsT_y[lane],d.mInvStIsT_z[lane],0},
                {d.mQstZ[lane],d.mQstZIcInternal[lane],d.mConstraintData.mExternalEffort[lane],0}};
        }
    }
    if(!writeArray(file,subtrees) || !writeArray(file,projection) || !writeArray(file,inverse)) return false;
    // writeMatrix shares one staging array across a CUDA block.
    computeMassMatrix1T<<<blocks,32>>>(core.p);
    checkCuda(cudaGetLastError());
    computeUnconstrainedAccelerationsLaunch1T<<<(blocks+3)/4,dim3(32,4)>>>(core.p);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<Acceleration> acceleration(b.links.size());
    std::vector<Response> responses(b.links.size());
    std::vector<Vec> joint(b.dofs.size());
    for(PxU32 a=0;a<n;++a)
    {
        const Tree t=b.trees[a];
        const PxU32 lane=a%32;
        for(PxU32 i=0;i<t.count;++i)
        {
            const auto& l=links[a/32*nl+i];
            PxSpatialMatrix matrix;
            loadSpatialMatrix(l.mSpatialResponseMatrix,lane,matrix);
            auto& response=responses[t.first+i];
            if(cfm[t.first+i]!=l.mCfm[lane]) return false;
            response.cfm.x=l.mCfm[lane];
            for(unsigned col=0;col<6;++col)
                for(unsigned row=0;row<6;++row)
                {
                    const float x=matrix.column[col][row];
                    if(x!=matrices[t.first+i].column[col][row]) return false;
                    response.column[col][row]=x;
                }
            const auto v=loadSpatialVector(l.mMotionVelocity,lane);
            if(v.top!=flat[t.first+i].top || v.bottom!=flat[t.first+i].bottom) return false;
            acceleration[t.first+i]={pack(loadSpatialVector(l.mMotionAcceleration,lane)),
                pack(loadSpatialVector(l.mMotionAccelerationInternal,lane)),pack(v),
                pack(loadSpatialVector(l.mBiasForce,lane))};
        }
        for(PxU32 i=0;i<t.dofs;++i)
        {
            const auto& d=dofs[a/32*nd+i];
            joint[t.dof+i]={d.mJointAccel[lane],d.mJointVelocities[lane],d.mJointUnconstrainedVelocities[lane],0};
        }
    }
    if(!writeArray(file,acceleration) || !writeArray(file,joint) || !writeArray(file,responses)) return false;
    Array<Tree> ranges(n);
    Array<PxU32> offsets(n+1);
    Array<SelfImpulse> queries(b.requests.size());
    Array<SelfDelta> deltas(b.requests.size());
    for(PxU32 i=0;i<n;++i) { ranges[i]=b.trees[i]; offsets[i]=b.offsets[i]; }
    offsets[n]=PxU32(b.requests.size());
    for(PxU32 i=0;i<offsets[n];++i) queries[i]=b.requests[i];
    evaluatePairs<<<blocks,32>>>(core.p,ranges.p,offsets.p,queries.p,deltas.p);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    if(std::fwrite(deltas.p,sizeof(SelfDelta),b.requests.size(),file)!=b.requests.size()) return false;
    setupRows<<<blocks,32>>>(core.p,b.stepDt,b.tgs);
    checkCuda(cudaGetLastError());
    checkCuda(cudaDeviceSynchronize());
    std::vector<JointRow> rows(b.dofs.size());
    for(PxU32 a=0;a<n;++a)
    {
        const auto t=b.trees[a];
        const PxU32 lane=a%32;
        for(PxU32 i=0;i<t.dofs;++i)
        {
            const auto& d=dofs[a/32*nd+i].mConstraintData;
            const auto drive=d.getImplicitDriveDesc(lane);
            const auto err=d.mLimitError_LowX_highY[lane];
            rows[t.dof+i]={pack(loadSpatialVector(d.mRow0,lane)),pack(loadSpatialVector(d.mRow1,lane)),
                pack(loadSpatialVector(d.mDeltaVA,lane)),pack(loadSpatialVector(d.mDeltaVB,lane)),
                {d.mResponse[lane],d.mRecipResponse[lane],d.mMaxDeprecatedFrictionForce[lane],d.mConstraintMaxImpulse[lane]},
                {err.x,err.y,drive.driveTargetPosBias,0},
                {drive.driveTargetVelPlusInitialBias,drive.driveBiasCoefficient,drive.driveVelMultiplier,drive.driveImpulseMultiplier},
                {d.mDriveImpulse[lane],d.mAccumulatedFrictionImpulse[lane],d.mLowImpulse[lane],d.mHighImpulse[lane]}};
        }
    }
    if(!writeArray(file,rows)) return false;
    for(bool oblique:{false,true})
    {
        if(!writeContacts(file,b,matrices.p,flat.p,cfm.p,oblique)) return false;
        // One SDK block avoids the unrelated multi-warp path alias.
        if(n==12 && !writeContacts(file,b,matrices.p,flat.p,cfm.p,oblique,core.p,true)) return false;
        if(n==12 && !writeContacts(file,b,matrices.p,flat.p,cfm.p,oblique,core.p)) return false;
        if(n==12 && !writeContacts(file,b,matrices.p,flat.p,cfm.p,oblique,core.p,false,true)) return false;
    }
    Array<PxgArticulationTraversalStackData> stack(blocks*nl);
    Array<PxgSolverSharedDesc<IterativeSolveData>> pgs;
    Array<PxgSolverSharedDesc<IterativeSolveDataTGS>> tgs;
    c.mArticulationTraversalStackBlocks=stack.p;
    c.nbSlabs=0;
    const Cm::UnAlignedSpatialVector zero(PxVec3(0.f),PxVec3(0.f));
    // Preserve the raw CUDA trajectory, including the two singular
    // fixtures. Replay these batches with just the singular reciprocal
    // set to zero after setup, using the same unmodified solve kernels.
    const unsigned controlRuns=b.guarded?2u:1u;
    const unsigned fixedRuns=controlRuns+unsigned(b.substeps || !b.tgs);
    const unsigned traceRuns=fixedRuns+unsigned(b.integrate);
    const unsigned internalRuns=n==12 && b.finalize?4:0;
    for(unsigned sample=0;sample<internalRuns+traceRuns+unsigned(b.finalize);++sample)
    {
        const bool inTree=sample<internalRuns;
        const unsigned run=inTree?0:sample-internalRuns;
        const bool sequence=run>=controlRuns;
        const bool finalize=run==traceRuns;
        const bool integrate=run>=fixedRuns;
        for(PxU32 a=0;a<n;++a)
        {
            const auto t=b.trees[a];
            const PxU32 lane=a%32;
            auto& tree=trees[a/32];
            tree.mStateDirty[lane]=0;
            storeSpatialVector(tree.mRootDeferredZ,zero,lane);
            for(PxU32 i=0;i<t.count;++i)
            {
                auto& l=links[a/32*nl+i];
                if(integrate)
                {
                    l.mAccumulatedPose.p[lane]=xyzw(b.links[t.first+i].position);
                    l.mAccumulatedPose.q[lane]=xyzw(b.links[t.first+i].rotation);
                    const Frame& f=b.frames[t.first+i];
                    auto quat=[](Vec q){return PxQuat(q.x,q.y,q.z,q.w);};
                    const PxQuat relative=(quat(f.childQ)*quat(f.parentQ).getConjugate()).getNormalized();
                    l.mRelativeQuat[lane]=make_float4(relative.x,relative.y,relative.z,relative.w);
                    l.mPreTransform.q[lane]=l.mAccumulatedPose.q[lane];
                    l.mPreTransform.p[lane]=l.mAccumulatedPose.p[lane];
                    l.mDeltaQ[lane]=make_float4(0,0,0,1);
                    storeSpatialVector(l.mPosMotionVelocity,zero,lane);
                }
                if(sequence) storeSpatialVector(l.mMotionVelocity,flat[t.first+i],lane);
                storeSpatialVector(l.mScratchImpulse,zero,lane);
                l.mNbStaticJoints[lane]=l.mNbStaticContacts[lane]=0;
                l.mStaticJointStartIndex[lane]=l.mStaticContactStartIndex[lane]=0;
                l.mChildrenOffset[lane]=l.mNumChildren[lane]=0;
                const auto& dm=b.frames[t.first+i].deltaMotion;
                storeSpatialVector(l.mDeltaMotion,{xyz(dm.top),xyz(dm.bottom)},lane);
                storeSpatialVector(l.mSolverSpatialDeltaVel,zero,lane);
                storeSpatialVector(l.mConstraintForces,zero,lane);
                storeSpatialVector(l.mSolverSpatialImpulse,zero,lane);
                storeSpatialVector(l.mSolverSpatialInternalConstraintImpulse,zero,lane);
                if(i)
                {
                    auto& parent=links[a/32*nl+l.mParents[lane]];
                    auto& count=parent.mNumChildren[lane];
                    if(!count) parent.mChildrenOffset[lane]=i;
                    if(parent.mChildrenOffset[lane]+count!=i) return false;
                    ++count;
                }
            }
            for(PxU32 j=0;j<t.dofs;++j)
            {
                auto& d=dofs[a/32*nd+j];
                if(finalize) d.mJointPositions[lane]=b.controls[t.dof+j].state.x;
                if(sequence) d.mJointVelocities[lane]=d.mJointUnconstrainedVelocities[lane];
                d.mDeferredQstZ[lane]=0.f;
                auto& row=d.mConstraintData;
                row.mDriveImpulse[lane]=row.mAccumulatedFrictionImpulse[lane]=0.f;
                row.mLowImpulse[lane]=row.mHighImpulse[lane]=0.f;
                if(b.guarded && run==1 && a==1 && j==0)
                {
                    if(!std::isinf(row.mRecipResponse[lane]) || row.mResponse[lane]!=0.f) return false;
                    row.mRecipResponse[lane]=0.f;
                }
            }
        }
        std::vector<SolverLink> states(b.links.size());
        std::vector<Vec> impulses(b.dofs.size());
        bool friction=true;
        auto iterate=[&](Iteration it)
        {
            using Vel=Dy::ArticulationConstraintProcessingConfig::VelLimit;
            const auto speed=it.order==Combined?Vel::eBEFORE_STATIC_CONSTRAINTS:
                             it.order==BeforeContacts?Vel::eNONE:Vel::eAFTER_STATIC_CONSTRAINTS;
            if(b.tgs)
                artiSolveInternalConstraintsTGS1T<<<blocks,32>>>(core.p,b.stepDt,1.f/b.stepDt,it.velocity,it.elapsed,
                    it.bias,0.f,nullptr,nullptr,tgs.p,friction,b.substeps,it.order!=AfterContacts,speed,it.order!=BeforeContacts);
            else
                artiSolveInternalConstraints1T<<<blocks,32>>>(core.p,b.stepDt,1.f/b.stepDt,it.velocity,it.elapsed,
                    it.bias,inTree?ContactCases::bias:0.f,nullptr,nullptr,pgs.p,friction,b.substeps,it.order!=AfterContacts,speed,it.order!=BeforeContacts);
            checkCuda(cudaGetLastError());
            checkCuda(cudaDeviceSynchronize());
        };
        auto writeState=[&]()
        {
            for(PxU32 a=0;a<n;++a)
            {
                const auto t=b.trees[a];
                const PxU32 lane=a%32;
                for(PxU32 i=0;i<t.count;++i)
                {
                    const auto& l=links[a/32*nl+i];
                    auto& state=states[t.first+i];
                    state.impulse=pack(i?loadSpatialVector(l.mSolverSpatialImpulse,lane):
                                         loadSpatialVector(trees[a/32].mRootDeferredZ,lane));
                    state.internal=pack(loadSpatialVector(l.mSolverSpatialInternalConstraintImpulse,lane));
                    float q[3]={};
                    for(PxU32 k=0;k<l.mDofs[lane];++k)
                        q[k]=dofs[a/32*nd+l.mJointOffset[lane]+k].mDeferredQstZ[lane];
                    state.deferred={q[0],q[1],q[2],0};
                }
                for(PxU32 j=0;j<t.dofs;++j)
                {
                    const auto& d=dofs[a/32*nd+j].mConstraintData;
                    impulses[t.dof+j]={d.mDriveImpulse[lane],d.mAccumulatedFrictionImpulse[lane],
                                       d.mLowImpulse[lane],d.mHighImpulse[lane]};
                }
            }
            return writeArray(file,states) && writeArray(file,impulses);
        };
        if(inTree)
        {
            const bool self=sample>=2,oblique=(sample&1)!=0;
            ContactCases fixture(b,oblique);
            fixture.makeInternal(b,self);
            InternalContacts internalRows(PxU32(fixture.patches.size()));
            InternalContactInput input={internalRows,links.p,pgs.p->iterativeData,tgs.p->iterativeData,self};
            if(!writeContacts(file,b,matrices.p,flat.p,cfm.p,oblique,nullptr,false,false,&input)) return false;
            // Use the SDK's actual same-tree batch mask and ancestor
            // bitfields, independently from the Vulkan DFS scratch.
            const PxU32 words=(nl+63)/64;
            Array<PxgArticulationBitFieldData> path(nl*words),temp(3*words);
            Array<PxgSolverCoreDesc> selfSolver;
            Array<PxgIslandContext> island;
            if(self)
            {
                selfSolver.p->islandContextPool=island.p;
                c.mPathToRootBitFieldBlocks=path.p;
                c.mTempPathToRootBitFieldBlocks=temp.p;
                c.mTempSharedBitFieldBlocks=temp.p+words;
                c.mTempRootBitFieldBlocks=temp.p+2*words;
                trees[0].mSelfConstraintOffset=0;
                trees[0].mTotalSelfConstraintCount=internalRows.n;
                for(PxU32 a=0;a<n;++a)
                {
                    const auto& tree=b.trees[a];
                    for(PxU32 i=0;i<tree.count;++i)
                    {
                        for(PxU32 j=i;;j=b.links[tree.first+j].parent-tree.first)
                        {
                            path[i*words+j/64].bitField[a]|=PxU64(1)<<(j%64);
                            if(!j) break;
                        }
                    }
                }
            }
            unsigned step=0;
            bool concluded=false;
            for(const auto it:b.iterations)
            {
                if(it.velocity && !b.tgs && !concluded)
                {
                    concludeInternalContacts<<<internalRows.n,1>>>(internalRows.batches.p,pgs.p->iterativeData);
                    checkCuda(cudaGetLastError());
                    checkCuda(cudaDeviceSynchronize());
                    concluded=true;
                }
                friction=b.tgs || step!=0;
                if(self && it.order!=BeforeContacts)
                {
                    if(b.tgs)
                        artiPropagateRigidImpulsesAndSolveSelfConstraintsTGS1T<<<1,32>>>(core.p,selfSolver.p,
                            it.velocity,it.elapsed,tgs.p,true,0.f);
                    else
                        artiPropagateRigidImpulsesAndSolveSelfConstraints1T<<<1,32>>>(core.p,selfSolver.p,
                            it.velocity,it.elapsed,pgs.p,friction,ContactCases::bias);
                    checkCuda(cudaGetLastError());
                    checkCuda(cudaDeviceSynchronize());
                }
                iterate(it);
                if(!writeState() || !internalRows.write(file,b.tgs)) return false;
                if(it.order!=BeforeContacts) ++step;
            }
            if(self)
            {
                trees[0].mTotalSelfConstraintCount=0;
                c.mPathToRootBitFieldBlocks=nullptr;
                c.mTempPathToRootBitFieldBlocks=c.mTempSharedBitFieldBlocks=c.mTempRootBitFieldBlocks=nullptr;
            }
            pgs.p->iterativeData={};
            tgs.p->iterativeData={};
            continue;
        }
        if(!sequence)
        {
            for(const auto it:b.iterations)
            {
                iterate(it);
                if(!writeState()) return false;
            }
            if(b.guarded && !run) continue;
        }
        Array<PxgSolverCoreDesc> solverCore;
        const size_t planeSize=size_t(n)*nl;
        const unsigned planes=b.tgs?4u:2u;
        Array<float4> out(planes*planeSize);
        solverCore[0].outArtiVelocity=out.p;
        const bool save=sequence && !b.tgs;
        std::vector<Vec> packed((save?4u:planes)*b.links.size());
        std::vector<SolverFeedback> feedback(b.links.size());
        std::vector<StepState> poses(integrate?b.links.size():0);
        auto writeOutput=[&]()
        {
            checkCuda(cudaMemset(out.p,0xff,planes*planeSize*sizeof(float4)));
            artiOutputVelocity<<<(blocks+3)/4,dim3(32,4)>>>(core.p,solverCore.p,b.tgs);
            checkCuda(cudaGetLastError());
            checkCuda(cudaDeviceSynchronize());
            for(PxU32 a=0;a<n;++a)
            {
                const auto t=b.trees[a];
                const PxU32 lane=a%32;
                if(trees[a/32].mStateDirty[lane]) return false;
                for(PxU32 i=0;i<t.count;++i)
                {
                    const auto& l=links[a/32*nl+i];
                    feedback[t.first+i]={pack(loadSpatialVector(l.mSolverSpatialDeltaVel,lane)),
                                         pack(loadSpatialVector(l.mConstraintForces,lane))};
                    acceleration[t.first+i].velocity=pack(loadSpatialVector(l.mMotionVelocity,lane));
                    if(integrate)
                    {
                        const auto p=l.mAccumulatedPose.p[lane],q=l.mAccumulatedPose.q[lane],delta=l.mDeltaQ[lane];
                        poses[t.first+i]={{p.x,p.y,p.z,0},{q.x,q.y,q.z,q.w},{delta.x,delta.y,delta.z,delta.w},
                                          pack(loadSpatialVector(l.mDeltaMotion,lane)),pack(loadSpatialVector(l.mPosMotionVelocity,lane))};
                    }
                    if(save)
                    {
                        const auto pos=pack(loadSpatialVector(l.mPosMotionVelocity,lane));
                        packed[2*b.links.size()+t.first+i]=pos.bottom;
                        packed[3*b.links.size()+t.first+i]=pos.top;
                    }
                    for(unsigned k=0;k<planes;++k)
                    {
                        float4 v=out[k*planeSize+a*nl+i];
                        packed[k*b.links.size()+t.first+i]={v.x,v.y,v.z,v.w};
                    }
                }
                for(PxU32 j=0;j<t.dofs;++j)
                {
                    const auto& d=dofs[a/32*nd+j];
                    joint[t.dof+j].y=d.mJointVelocities[lane];
                    if(integrate) joint[t.dof+j].w=d.mJointPositions[lane];
                    if(save) joint[t.dof+j].w=d.mPosJointVelocities[lane];
                }
            }
            return writeArray(file,acceleration) && writeArray(file,joint) && writeState() &&
                   writeArray(file,feedback) && writeArray(file,packed) && (!integrate || writeArray(file,poses));
        };
        auto solve=[&]()
        {
            // Repeat from the unconstrained state. Keep the force-only
            // trace independent of the full TGS integration trace.
            bool saved=false;
            for(const auto it:b.iterations)
            {
                if(save && it.velocity && !saved)
                {
                    artiSaveVelocity1TPGS<<<(blocks+3)/4,dim3(32,4)>>>(core.p);
                    checkCuda(cudaGetLastError());
                    checkCuda(cudaDeviceSynchronize());
                    for(PxU32 a=0;a<n;++a) if(trees[a/32].mStateDirty[a%32]) return false;
                    if(!finalize && !writeOutput()) return false;
                    saved=true;
                }
                if(b.substeps && !it.velocity && it.order!=AfterContacts)
                {
                    artiApplyTgsSubstepForces<<<(n+127)/128,128>>>(core.p,b.stepDt);
                    checkCuda(cudaGetLastError());
                    checkCuda(cudaDeviceSynchronize());
                    if(!finalize && !writeState()) return false;
                }
                iterate(it);
                if(!finalize && !writeState()) return false;
                if(b.tgs && !it.velocity && it.order!=BeforeContacts)
                {
                    if(integrate)
                    {
                        stepArticulation1TTGS<<<(blocks+3)/4,dim3(32,4)>>>(core.p,b.stepDt);
                        checkCuda(cudaGetLastError());
                        checkCuda(cudaDeviceSynchronize());
                        for(PxU32 a=0;a<n;++a) if(trees[a/32].mStateDirty[a%32]) return false;
                    }
                    if(!finalize && !writeOutput()) return false;
                }
            }
            return saved==save && (finalize || writeOutput());
        };
        if(sequence)
        {
            if(!solve()) return false;
        }
        else
        {
            // Dirty, clean, then another velocity iteration on the rest fixtures.
            for(unsigned read=0;read<b.velocityReads;++read)
            {
                if(read==2) iterate(b.iterations.back());
                if(!writeOutput()) return false;
            }
            // Accumulate over an outstanding internal sweep, then over
            // another external batch. Flush twice to catch stale impulses.
            using regression::articulation::SlabCases;
            for(unsigned r=0;r<SlabCases::rounds;++r)
            {
                if(r==0) iterate(b.iterations.back());
                if(!applySlabs(c,SlabCases(b,r)) || !writeState()) return false;
                if(r==0) continue;
                if(r==1) iterate(b.iterations.back());
                if(!writeOutput() || !writeOutput()) return false;
            }
            if(!partitionTrace(file,c,b,writeState,writeOutput)) return false;
        }
        if(finalize)
        {
            // Exercise the dirty path: no output kernel between the final
            // velocity iteration and the SDK's frame update.
            const size_t count=b.dofs.size();
            Array<float> jp(count+1),jv(count+1),ja(count+1);
            for(PxU32 a=0;a<n;++a)
            {
                const auto& t=b.trees[a];
                arts[a].jointPositions=jp.p+t.dof;
                arts[a].jointVelocities=jv.p+t.dof;
                arts[a].jointAccelerations=ja.p+t.dof;
                if(!trees[a/32].mStateDirty[a%32]) return false;
            }
            auto advance=[&](unsigned frame)
            {
                if(frame)
                {
                    // Reuse the SDK block data, including the last velocities,
                    // sleep accumulators, poses and retained external accelerations.
                    const dim3 block(32,4);
                    const PxU32 groups=(blocks+3)/4;
                    computeUnconstrainedVelocities1TLaunch<<<groups,block>>>(core.p,false,false);
                    checkCuda(cudaGetLastError());
                    computeUnconstrainedSpatialInertiaLaunchPartial1T<<<groups,block>>>(core.p);
                    checkCuda(cudaGetLastError());
                    computeUnconstrainedSpatialInertiaLaunch1T<<<groups,block>>>(core.p);
                    checkCuda(cudaGetLastError());
                    computeMassMatrix1T<<<blocks,32>>>(core.p);
                    checkCuda(cudaGetLastError());
                    computeUnconstrainedAccelerationsLaunch1T<<<groups,block>>>(core.p);
                    checkCuda(cudaGetLastError());
                    setupRows<<<blocks,32>>>(core.p,b.stepDt,b.tgs);
                    checkCuda(cudaGetLastError());
                    if(!solve()) return false;
                    for(PxU32 a=0;a<n;++a) if(!trees[a/32].mStateDirty[a%32]) return false;
                }
                std::vector<float> corrected(count);
                if(b.tgs && !isolatedPositions(b,nl,nd,links,dofs,corrected)) return false;
                updateBodiesLaunch1T<<<(blocks+3)/4,dim3(32,4)>>>(core.p,b.gravityDt.w,!b.tgs);
                checkCuda(cudaGetLastError());
                checkCuda(cudaDeviceSynchronize());
                std::vector<regression::articulation::FrameSample> samples(b.links.size());
                std::vector<Vec> results(count);
                for(PxU32 a=0;a<n;++a)
                {
                    const auto t=b.trees[a];
                    const PxU32 lane=a%32;
                    if(trees[a/32].mStateDirty[lane]) return false;
                    for(PxU32 i=0;i<t.count;++i)
                    {
                        const auto& l=links[a/32*nl+i];
                        const auto p=l.mAccumulatedPose.p[lane],q=l.mAccumulatedPose.q[lane];
                        samples[t.first+i]={{p.x,p.y,p.z,0},{q.x,q.y,q.z,q.w},
                            pack(loadSpatialVector(l.mMotionVelocity,lane)),
                            pack(loadSpatialVector(l.mSolverSpatialDeltaVel,lane)),
                            pack(loadSpatialVector(l.mConstraintForces,lane)),
                            b.substeps?pack(isolated[t.first+i]):Spatial{}};
                    }
                    for(PxU32 i=t.dof;i<t.dof+t.dofs;++i)
                        results[i]={b.tgs && t.dofs>256?corrected[i]:jp[i],jv[i],ja[i],jp[i]};
                }
                if(!writeArray(file,samples) || !writeArray(file,results)) return false;
                // Preserve the raw aliased output in the trace, but feed
                // full-width coordinates back into the next SDK step.
                if(b.tgs && frame+1<regression::articulation::frameCount)
                {
                    for(PxU32 a=0;a<n;++a)
                    {
                        const Tree t=b.trees[a];
                        if(t.dofs<=256) continue;
                        for(PxU32 j=0;j<t.dofs;++j)
                        {
                            jp[t.dof+j]=corrected[t.dof+j];
                            dofs[a/32*nd+j].mJointPositions[a%32]=corrected[t.dof+j];
                        }
                    }
                }
                return true;
            };
            if(!publishFrames(file,b,core,arts,trees,advance)) return false;
        }
    }
    return true;
}
}
bool writeArticulations(FILE* file)
{
    for(unsigned i=0;i<regression::articulation::batchCount;++i) if(!cudaArticulation::writeBatch(file,regression::articulation::Batch(i))) return false;
    std::printf("Upstream forwardDynamics: 16 articulation batches, 12 with joint velocity propagation, all with reverse propagation, spatial response, acceleration, pair impulses, external solver slabs, partition dependencies and velocity previews, extended contact preparation and solving, internal rows, PGS/TGS sweeps, velocity output, PGS position velocity save, TGS substep forces pose integration, eight consecutive frame updates, link forces and sleep\n");
    return true;
}
