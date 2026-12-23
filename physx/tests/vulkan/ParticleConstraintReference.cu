// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include "foundation/PxVec4.h"
#include "foundation/PxMathUtils.h"
#include "PxgParticleSystem.h"
#include "PxgBodySim.h"
#include "PxgSolverBody.h"
#include "PxgSolverCoreDesc.h"
#include "PxgSimulationCoreDesc.h"
#include "PxNodeIndex.h"
#include "PxgArticulation.h"
#include "PxgArticulationCoreDesc.h"
#include "PxgArticulationBlockData.h"
#include "PxgParticleSystemCoreKernelIndices.h"
#include "PxsPBDMaterialCore.h"
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
using namespace physx;
extern "C" __global__ void ps_contactPrepareLaunch(
    PxgParticleSystem*,PxgParticlePrimitiveContact*,PxU32*,PxgParticlePrimitiveConstraintBlock*,
    PxgPrePrepDesc*,PxgConstraintPrepareDesc*,float2*,PxReal,bool,float4*,PxgSolverSharedDescBase*);

extern "C" __global__ void ps_solvePCOutputParticleDeltaVLaunch(
    PxgParticleSystem*,PxgParticlePrimitiveContact*,PxgParticlePrimitiveConstraintBlock*,PxU32*,PxgPrePrepDesc*,
    PxgSolverCoreDesc*,PxgSolverSharedDesc<IterativeSolveData>*,float4*,float2*,PxReal,PxReal,bool,PxgArticulationCoreDesc*);
extern "C" __global__ void ps_solvePCOutputParticleDeltaVTGSLaunch(
    PxgParticleSystem*,PxgParticlePrimitiveContact*,PxgParticlePrimitiveConstraintBlock*,PxU32*,PxgPrePrepDesc*,
    PxgSolverCoreDesc*,PxgSolverSharedDesc<IterativeSolveData>*,float4*,float2*,PxReal,PxReal,bool,PxgArticulationCoreDesc*);
extern "C" __global__ void ps_solvePCOutputRigidDeltaVLaunch(
    PxgParticleSystem*,PxgParticlePrimitiveContact*,PxgParticlePrimitiveConstraintBlock*,PxU32*,PxgPrePrepDesc*,
    PxgSolverCoreDesc*,PxgSolverSharedDesc<IterativeSolveData>*,float4*,float2*,PxReal,PxReal,bool,PxgArticulationCoreDesc*);
extern "C" __global__ void ps_solvePCOutputRigidDeltaVTGSLaunch(
    PxgParticleSystem*,PxgParticlePrimitiveContact*,PxgParticlePrimitiveConstraintBlock*,PxU32*,PxgPrePrepDesc*,
    PxgSolverCoreDesc*,PxgSolverSharedDesc<IterativeSolveData>*,float4*,float2*,PxReal,PxReal,bool,PxgArticulationCoreDesc*);

extern "C" __global__ void accumulateDeltaVRigidFirstLaunch(const PxU64*,const PxU32*,float4*,float4*,PxU64*);
extern "C" __global__ void accumulateDeltaVRigidSecondLaunch(const PxU64*,const PxU32*,const float4*,const float4*,
    const PxU64*,PxgPrePrepDesc*,PxgSolverCoreDesc*,PxgArticulationCoreDesc*,PxgSolverSharedDesc<IterativeSolveData>*,bool);

void ck(cudaError_t e){ if(e!=cudaSuccess){ std::printf("CUDA %s\n",cudaGetErrorString(e));std::exit(2); } }
std::vector<void*> allocations;
template<class T> T* upload(T* ptr,size_t n=1)
{
    T* target=nullptr;
    ck(cudaMalloc(&target,n*sizeof(T)));
    allocations.push_back(target);
    ck(cudaMemcpy(target,ptr,n*sizeof(T),cudaMemcpyHostToDevice));
    return target;
}
struct Record { float4 point,prediction,pose,rotation,scale,volume,contact; uint4 flags; };
struct Out { float4 pivot,m0,m1,m2,point,contact,n,ra,t,rf0,rf1; PxU64 node,id; };
int run(bool articulated,const std::vector<Record>& records,FILE* f)
{
    std::vector<PxgParticlePrimitiveContact> contacts;
    std::vector<float4> points;
    constexpr unsigned bodies=17;
    PxgSolverBodyData body[bodies]={};
    PxAlignedTransform frames[bodies];
    PxgSolverTxIData tx[bodies]={};
    PxU32 remap[bodies]={};
    for(unsigned j=0;j<bodies;++j)
    {
        remap[j]=j;
        const float x=float(j);
        frames[j]=PxAlignedTransform(make_float4(.0625f*x,.03125f*x,-.125f*x,0));
        body[j].initialLinVelXYZ_invMassW=make_float4(0,0,0,j%4?.125f*x:0.f);
        tx[j].sqrtInvInertia=j==0?PxMat33(PxZero):PxMat33(
            PxVec3(.0625f*x,.015625f,.03125f),PxVec3(.015625f,.5f,-.0078125f),PxVec3(.03125f,-.0078125f,1.f));
    }
    PxTransform links[bodies];
    PxSpatialMatrix matrices[bodies]={};
    for(unsigned j=0;j<bodies;++j)
    {
        links[j]=PxTransform(PxVec3(frames[j].p.x,frames[j].p.y,frames[j].p.z));
        // Symmetric positive definite in linear/angular order. The
        // response matrix returns angular first, then linear.
        if(j) for(unsigned col=0;col<6;++col) for(unsigned row=0;row<6;++row)
            matrices[j].column[col][(row+3)%6]=col==row?.125f*float(j+row+1):
                .0009765625f*float(1+((col+row+j)%7));
    }
    std::vector<Out> rows;
    for(const auto& r:records)
    {
        if(!r.scale.w || r.flags.z) continue;
        unsigned i=unsigned(rows.size()),j=i%bodies;
        PxgParticlePrimitiveContact c={};
        c.normal_pen=PxVec4(r.contact.x,r.contact.y,r.contact.z,r.contact.w);
        c.rigidId=articulated?PxNodeIndex(5u,j).getInd():PxNodeIndex(j?j:PX_INVALID_NODE).getInd();
        c.particleId=PxEncodeParticleIndex(0,i);
        contacts.push_back(c);
        auto p=r.prediction;
        p.w=(i%11==0)?0.f:(1+i%7)*.25f;
        points.push_back(p);
        Out o={};
        o.pivot=frames[j].p;
        o.pivot.w=articulated?1.f:body[j].initialLinVelXYZ_invMassW.w;
        for(unsigned k=0;k<3;++k)
        {
            auto v=tx[j].sqrtInvInertia[k];
            float4 value=make_float4(v.x,v.y,v.z,0);
            if(k==0) o.m0=value;
            if(k==1) o.m1=value;
            if(k==2) o.m2=value;
        }
        o.point=p; o.contact=r.contact; o.node=c.rigidId; o.id=c.particleId;
        rows.push_back(o);
    }
    PxU32 n=unsigned(rows.size());
    PxgParticleSystem particles={};
    particles.mSortedPositions_InvMass=upload(points.data(),n);
    PxgPrePrepDesc pre={};
    if(articulated) remap[5]=0;
    pre.solverBodyIndices=upload(remap,bodies);
    PxgConstraintPrepareDesc prep={};
    prep.body2WorldPool=upload(frames,bodies);
    prep.solverBodyDataPool=upload(body,bodies);
    prep.solverBodyTxIDataPool=upload(tx,bodies);
    PxgSolverSharedDesc<IterativeSolveData> shared={};
    PxgArticulation articulation={};
    articulation.linkBody2Worlds=upload(links,bodies);
    articulation.spatialResponseMatrixW=upload(matrices,bodies);
    PxgBodySim sims[bodies]={};
    sims[5].articulationRemapId=0;
    shared.mBodySimBufferDeviceData=upload(sims,bodies);
    shared.articulations=upload(&articulation);
    if(n!=11340) return 5;
    std::vector<float4> displacement(n);
    std::vector<PxU32> phases(n);
    for(unsigned i=0;i<n;++i)
    {
        displacement[i]=make_float4(float(int(i%9)-4)/64.f,float(int(i%5)-2)/128.f,
                                    float(int(i%13)-6)/256.f,points[i].w);
        phases[i]=0x400000u|(i%2);
    }
    PxU16 handles[]={1,0};
    PxsParticleMaterialData mat[]={{.5f,0,.0625f,0,2.f},{.25f,0,0,0,1.f}};
    particles.mSortedPhaseArray=upload(phases.data(),n);
    particles.mSortedDeltaP=upload(displacement.data(),n);
    particles.mPhaseGroupToMaterialHandle=upload(handles,2);
    particles.mParticleMaterials=upload(mat,2);
    particles.mParticleMaterialStride=sizeof(mat[0]);
    particles.mData.mRestOffset=.125f;
    float4 velocities[4*bodies]={},packed[3*bodies]={},zero[3*bodies]={};
    for(unsigned j=1;j<bodies;++j)
    {
        float x=float(j)/16.f;
        velocities[j]=make_float4(x,-x,.5f*x,0);
        velocities[j+bodies]=make_float4(-x,.25f*x,x,0);
        velocities[j+2*bodies]=make_float4(.03125f*x,-.015625f*x,.0078125f*x,0);
        velocities[j+3*bodies]=make_float4(-.03125f*x,.015625f*x,.0078125f*x,0);
        packed[j]=make_float4(x,-x,.5f*x,-x);
        packed[j+bodies]=make_float4(.25f*x,x,.03125f*x,-.015625f*x);
        packed[j+2*bodies]=make_float4(.0078125f*x,-.03125f*x,.015625f*x,.0078125f*x);
    }
    PxgSolverCoreDesc core={};
    core.numSolverBodies=bodies;
    core.outArtiVelocity=core.outSolverVelocity=upload(velocities,4*bodies);
    auto* coreD=upload(&core);
    PxgArticulationCoreDesc ac={};
    ac.mMaxLinksPerArticulation=bodies;
    ac.nbArticulations=1;
    auto* acD=upload(&ac);
    auto* systems=upload(&particles);
    auto* pairs=upload(contacts.data(),n);
    auto* total=upload(&n);
    auto* preD=upload(&pre);auto* prepD=upload(&prep);auto* sharedD=upload(&shared);
    std::vector<PxgParticlePrimitiveConstraintBlock> blocks((n+31)/32+1);
    std::vector<float2> forces(n+1);
    std::vector<float4> delta(2*n+1);
    auto* b=upload(blocks.data(),blocks.size());
    auto* a=upload(forces.data(),forces.size());
    auto* d=upload(delta.data(),delta.size());
    std::vector<Out> pgs;
    for(int mode=0;mode<2;++mode)
    {
        ck(cudaMemset(b,0xcd,sizeof(*b)*blocks.size()));
        ck(cudaMemset(a,0xcd,sizeof(*a)*forces.size()));
        ck(cudaMemset(d,0xcd,sizeof(*d)*delta.size()));
        ps_contactPrepareLaunch<<<(n+255)/256,256>>>(systems,pairs,total,b,preD,prepD,a,.016f,mode!=0,d,sharedD);
        ck(cudaGetLastError());
        ck(cudaMemcpy(blocks.data(),b,sizeof(*b)*blocks.size(),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(forces.data(),a,sizeof(*a)*forces.size(),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(delta.data(),d,sizeof(*d)*delta.size(),cudaMemcpyDeviceToHost));
        auto check=[](const void* p,size_t bytes,unsigned char value){
            for(size_t i=0;i<bytes;++i) if(((const unsigned char*)p)[i]!=value) return false;
            return true;
        };
        if(!check(forces.data(),sizeof(*a)*n,0)||!check(delta.data(),sizeof(*d)*2*n,0)||
           !check(&forces[n],sizeof(*a),0xcd)||!check(&delta[2*n],sizeof(*d),0xcd)||
           !check(&blocks.back(),sizeof(*b),0xcd)) return 3;
        for(unsigned i=0;i<n;++i)
        {
            auto& row=rows[i];
            const auto& block=blocks[i/32];
            unsigned lane=i%32;
            if(row.node!=block.rigidId[lane]||row.id!=block.particleId[lane]) return 4;
            row.n=block.normal_errorW[lane];row.ra=block.raXn_velMultiplierW[lane];
            row.t=block.fricTan0_invMass0[lane];row.rf0=block.raXnF0_velMultiplierW[lane];row.rf1=block.raXnF1_velMultiplierW[lane];
            for(auto v:{row.n,row.ra,row.t,row.rf0,row.rf1})
                if(!std::isfinite(v.x)||!std::isfinite(v.y)||!std::isfinite(v.z)||!std::isfinite(v.w)) return 6;
        }
        if(!mode) pgs=rows;
        else if(std::memcmp(pgs.data(),rows.data(),sizeof(Out)*n)) return 7;
    }
    if(fwrite(matrices,sizeof(PxSpatialMatrix),bodies,f)!=bodies || fwrite(rows.data(),sizeof(Out),n,f)!=n ||
       fwrite(velocities,sizeof(velocities),1,f)!=1 || fwrite(displacement.data(),16,n,f)!=n) return 8;
    std::vector<float4> particle(n),rigid(2*n);
    std::vector<float2> left(n),right(n);
    auto* dp=upload(particle.data(),n);
    auto* ar=upload(right.data(),n);
    // Drive the original two-pass segmented accumulation independently
    // of velocity history, so both per-row solves still see the same input.
    constexpr unsigned grid=PxgParticleSystemKernelGridDim::ACCUMULATE_DELTA;
    constexpr unsigned blockSize=PxgParticleSystemKernelBlockDim::ACCUMULATE_DELTA;
    std::vector<PxU64> keys(n),blockIds(grid);
    std::vector<float4> sorted(2*n),blockSum(2*grid);
    auto* sortedD=upload(sorted.data(),2*n);
    auto* blockSumD=upload(blockSum.data(),2*grid);
    auto* blockIdsD=upload(blockIds.data(),grid);
    unsigned position=0;
    for(unsigned j=0;j<bodies;++j)
        for(unsigned i=j;i<n;i+=bodies) keys[position++]=rows[i].node;
    auto* keysD=upload(keys.data(),n);
    std::vector<PxgArticulationBlockLinkData> linkData(bodies);
    std::vector<PxgArticulationBlockData> joint(1);
    ac.mArticulationBlocks=upload(joint.data());
    ac.mArticulationLinkBlocks=upload(linkData.data(),bodies);
    ck(cudaMemcpy(acD,&ac,sizeof(ac),cudaMemcpyHostToDevice));
    auto reduction=shared;
    reduction.iterativeData.solverBodyVelPool=upload(zero,3*bodies);
    auto* reductionD=upload(&reduction);
    for(unsigned mode=0;mode<2;++mode)
    {
        shared.iterativeData.solverBodyVelPool=upload(mode?packed:zero,3*bodies);
        ck(cudaMemcpy(sharedD,&shared,sizeof(shared),cudaMemcpyHostToDevice));
        ck(cudaMemset(a,0,8*n));
        ck(cudaMemset(ar,0,8*n));
        ck(cudaMemset(dp,0,16*n));
        ck(cudaMemset(d,0,32*n));
        for(unsigned iter=0;iter<2;++iter)
        {
            bool velocity=iter!=0;
            float coeff=mode?.7f:.875f;
            if(!mode)
            {
                ps_solvePCOutputParticleDeltaVLaunch<<<(n+255)/256,256>>>(systems,pairs,b,total,preD,coreD,
                    sharedD,dp,a,.015625f,coeff,velocity,acD);
                ck(cudaGetLastError());
                ps_solvePCOutputRigidDeltaVLaunch<<<(n+255)/256,256>>>(systems,pairs,b,total,preD,coreD,
                    sharedD,d,ar,.015625f,coeff,velocity,acD);
                ck(cudaGetLastError());
            }
            else
            {
                ps_solvePCOutputParticleDeltaVTGSLaunch<<<(n+255)/256,256>>>(systems,pairs,b,total,preD,coreD,
                    sharedD,dp,a,.015625f,coeff,velocity,acD);
                ck(cudaGetLastError());
                ps_solvePCOutputRigidDeltaVTGSLaunch<<<(n+255)/256,256>>>(systems,pairs,b,total,preD,coreD,
                    sharedD,d,ar,.015625f,coeff,velocity,acD);
                ck(cudaGetLastError());
            }
            ck(cudaMemcpy(left.data(),a,8*n,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(right.data(),ar,8*n,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(particle.data(),dp,16*n,cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(rigid.data(),d,32*n,cudaMemcpyDeviceToHost));
            if(fwrite(left.data(),8,n,f)!=n || fwrite(right.data(),8,n,f)!=n ||
               fwrite(particle.data(),16,n,f)!=n || fwrite(rigid.data(),32,n,f)!=n) return 9;
            position=0;
            for(unsigned j=0;j<bodies;++j)
                for(unsigned i=j;i<n;i+=bodies)
                {
                    sorted[position]=rigid[i];
                    sorted[position+n]=rigid[i+n];
                    ++position;
                }
            ck(cudaMemcpy(sortedD,sorted.data(),32*n,cudaMemcpyHostToDevice));
            ck(cudaMemset(ac.mArticulationBlocks,0,sizeof(joint[0])));
            ck(cudaMemset(ac.mArticulationLinkBlocks,0,sizeof(linkData[0])*bodies));
            ck(cudaMemset(reduction.iterativeData.solverBodyVelPool,0,sizeof(zero)));
            accumulateDeltaVRigidFirstLaunch<<<grid,blockSize>>>(keysD,total,sortedD,blockSumD,blockIdsD);
            ck(cudaGetLastError());
            accumulateDeltaVRigidSecondLaunch<<<grid,blockSize>>>(keysD,total,sortedD,blockSumD,blockIdsD,
                preD,coreD,acD,reductionD,mode!=0);
            ck(cudaGetLastError());
            float4 reduced[3*bodies];
            ck(cudaMemcpy(reduced,reduction.iterativeData.solverBodyVelPool,sizeof(reduced),cudaMemcpyDeviceToHost));
            ck(cudaMemcpy(linkData.data(),ac.mArticulationLinkBlocks,sizeof(linkData[0])*bodies,cudaMemcpyDeviceToHost));
            for(unsigned j=0;j<bodies;++j)
            {
                auto v=reduced[j],w=reduced[j+bodies];
                float result[]={v.x,v.y,v.z,mode?v.w:w.x,mode?w.x:w.y,mode?w.y:w.z};
                if(articulated)
                {
                    auto impulse=loadSpatialVector(linkData[j].mScratchImpulse,0);
                    auto incoming=loadSpatialVector(linkData[j].mSolverSpatialImpulse,0);
                    if(impulse.top!=incoming.top || impulse.bottom!=incoming.bottom) return 10;
                    for(unsigned k=0;k<3;++k)
                    {
                        result[k]=impulse.top[k];
                        result[k+3]=impulse.bottom[k];
                    }
                }
                for(float x:result) if(!std::isfinite(x)) return 11;
                if(fwrite(result,sizeof(result),1,f)!=1) return 12;
            }
        }
    }
    for(void* ptr:allocations) ck(cudaFree(ptr));
    allocations.clear();
    std::printf("%u %s rows, PGS=TGS preparation, two solves each, zero impulses and guards passed\n",
                n,articulated?"link":"rigid");
    return 0;
}
int main(int argc,char** argv)
{
    if(argc!=3) return 1;
    FILE* f=std::fopen(argv[1],"rb"); if(!f) return 1;
    constexpr char input[]="PhysX-4f5f4773/Primitives/2",output[]="PhysX-4f5f4773/Constraints/2";
    char header[sizeof(input)]={};
    std::vector<Record> records(65568);
    if(fread(header,1,sizeof(input),f)!=sizeof(input) || std::memcmp(header,input,sizeof(input)) ||
       fread(records.data(),sizeof(Record),records.size(),f)!=records.size()) return 1;
    fclose(f);
    f=std::fopen(argv[2],"wb");
    if(!f || fwrite(output,1,sizeof(output),f)!=sizeof(output)) return 1;
    int status=run(false,records,f);
    if(!status) status=run(true,records,f);
    return fclose(f)?1:status;
}
