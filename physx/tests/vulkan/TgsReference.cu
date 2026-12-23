// SPDX-License-Identifier: Apache-2.0
// Link the unmodified solverMultiBlockTGS.cu object from the pinned CUDA build.
#include "PxgCommonDefines.h"
#include "PxRigidBody.h"
#include "PxgSolverBody.h"
#include "PxgIslandContext.h"
#include "PxgSolverCoreDesc.h"
#include "PxgBodySim.h"
#include "PxgSolverConstraintDesc.h"
#include "PxgConstraintBlock.h"
#include "PxgConstraintPrep.h"
#include "PxgFrictionPatch.h"
#include "constraintPrepShared.cuh"
#include "TgsFrameCases.h"
#include <cstdio>
#include <cstdlib>

using namespace physx;
bool writeSdfTriangles(FILE* file);
bool writeArticulations(FILE* file);
extern "C" __global__ void computeAverageSolverBodyVelocityTGS(
    const PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveDataTGS>*);
using Shared = PxgSolverSharedDesc<IterativeSolveDataTGS>;
extern "C" __global__ void initializeSolverVelocitiesTGS(const PxgSolverCoreDesc*,const Shared*);
extern "C" __global__ void applyTGSSubstepGravity(const PxgSolverCoreDesc*,const Shared*,PxVec3);
extern "C" __global__ void propagateAverageSolverBodyVelocityTGS(const PxgSolverCoreDesc*,const Shared*,bool,bool);
extern "C" __global__ void writeBackBodiesTGS(const PxgSolverCoreDesc*,const Shared*,PxU32);
namespace physx { struct PxgArticulationCoreDesc; }
extern "C" __global__ void markActiveSlabTGS(const PxgSolverCoreDesc*,const Shared*,PxU32,PxU32,float,float,const PxgArticulationCoreDesc*);
extern "C" __global__ void solveBlockUnified(PxgSolverCoreDesc*,const Shared*,PxU32,PxU32,bool,float,float,const PxgArticulationCoreDesc*);
extern "C" __global__ void accurate_solveBlockUnified(PxgSolverCoreDesc*,const Shared*,PxU32,PxU32,bool,float,float,const PxgArticulationCoreDesc*);

#define CUDA_CALL(call) do { auto e=(call); if(e!=cudaSuccess){ \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); std::exit(4); } } while(0)

template<class T> static T* upload(const T* data, size_t count=1)
{
    T* d;
    CUDA_CALL(cudaMalloc(&d,count*sizeof(T)));
    CUDA_CALL(cudaMemcpy(d,data,count*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}

#include "TgsStaticReference.cuh"
static float4 vec(regression::Vec v) { return make_float4(v.x,v.y,v.z,v.w); }
static PxVec3 xyz(regression::Vec v) { return PxVec3(v.x,v.y,v.z); }

static void setupBodies(regression::BodyCase& c,PxgSolverCoreDesc& core,Shared& shared,regression::PrepCase* raw,
                        const regression::ContactCase* contacts)
{
    const PxU32 n=c.p.start+c.p.bodies;
    std::vector<float4> initial(2*n),motion(2*n);
    std::vector<PxgSolverBodyData> data(n);
    std::vector<PxgBodySim> sim(n);
    std::vector<PxgSolverTxIData> tx(n);
    for(PxU32 i=0;i<n;++i)
    {
        const auto& b=c.bodies[i];
        initial[i]=vec(b.linear);
        initial[i+n]=vec(b.angular);
        motion[i]=vec(b.motionLinear);
        motion[i+n]=vec(b.motionAngular);
        data[i].islandNodeIndex=PxNodeIndex(i);
        if(!raw && contacts && !contacts->jointInputs.empty())
        {
            const auto& f=contacts->jointFrames[i];
            data[i].initialLinVelXYZ_invMassW=vec(f.linearMass);
            data[i].initialAngVelXYZ_penBiasClamp=vec(f.angularClamp);
            if(f.kinematic) data[i].flags|=PxRigidBodyFlag::eKINEMATIC;
        }
        if(raw)
        {
            const auto& f=raw->frames[i];
            if(i<c.p.start) data[i].body2World=PxAlignedTransform(vec(f.position),PxAlignedQuat(vec(f.rotation)));
            data[i].initialLinVelXYZ_invMassW=vec(f.linearMass);
            data[i].initialAngVelXYZ_penBiasClamp=vec(f.angularClamp);
            data[i].maxImpulse=f.maxImpulse;
            data[i].offsetSlop=f.slop;
            if(f.kinematic) data[i].flags|=PxRigidBodyFlag::eKINEMATIC;
        }
        sim[i].lockFlags=PxU16(b.locks);
        sim[i].disableGravity=PxU16(b.disableGravity);
        sim[i].externalLinearAcceleration=vec(b.externalLinear);
        sim[i].externalAngularAcceleration=vec(b.externalAngular);
        sim[i].sleepAngVelAccXYZ_accelScaleW.w=b.deltaScale.w;
        tx[i].sqrtInvInertia=PxMat33(xyz(b.inertia0),xyz(b.inertia1),xyz(b.inertia2));
        const auto& q=b.rotation;
        tx[i].deltaBody2World=PxTransform(xyz(b.deltaScale),PxQuat(q.x,q.y,q.z,q.w));
    }
    core.numSolverBodies=n;
    core.outSolverVelocity=upload(initial.data(),2*n);
    core.motionVelocityArray=upload(motion.data(),2*n);
    core.solverBodyDataPool=upload(data.data(),n);
    core.mBodySimBufferDeviceData=upload(sim.data(),n);
    core.solverBodyTxIDataPool=upload(tx.data(),n);
    shared.stepDt=c.accelerationStep.w;
    shared.invDtF32=c.invDt;
}

static void readBodies(regression::BodyCase& c,const PxgSolverCoreDesc& core)
{
    const PxU32 n=core.numSolverBodies;
    std::vector<float4> motion(2*n);
    std::vector<PxgSolverTxIData> tx(n);
    CUDA_CALL(cudaMemcpy(motion.data(),core.motionVelocityArray,2*n*sizeof(float4),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(tx.data(),core.solverBodyTxIDataPool,n*sizeof(tx[0]),cudaMemcpyDeviceToHost));
    for(PxU32 i=0;i<n;++i)
    {
        auto& b=c.bodies[i];
        auto& t=tx[i].deltaBody2World;
        b.rotation={t.q.x,t.q.y,t.q.z,t.q.w};
        b.deltaScale={t.p.x,t.p.y,t.p.z,b.deltaScale.w};
        b.motionLinear={motion[i].x,motion[i].y,motion[i].z,motion[i].w};
        b.motionAngular={motion[i+n].x,motion[i+n].y,motion[i+n].z,motion[i+n].w};
    }
    CUDA_CALL(cudaFree(core.outSolverVelocity));
    CUDA_CALL(cudaFree(core.motionVelocityArray));
    CUDA_CALL(cudaFree(core.solverBodyDataPool));
    CUDA_CALL(cudaFree(core.mBodySimBufferDeviceData));
    CUDA_CALL(cudaFree(core.solverBodyTxIDataPool));
}

#include "TgsJointReference.cuh"

// Transpose the common per-patch test input into the unmodified CUDA SoA types.
// Only the linked SDK kernels compute active masks, impulses and velocities.
struct UpstreamContacts
{
    CudaJoints joints;
    std::vector<PxgBlockConstraintBatch> batches;
    std::vector<PxgTGSBlockSolverContactHeader> headers;
    std::vector<PxgTGSBlockSolverFrictionHeader> friction;
    std::vector<PxgTGSBlockSolverContactPoint> normals;
    std::vector<PxgTGSBlockSolverContactFriction> tangents;
    void prepare(const regression::ContactCase& c,PxgSolverCoreDesc& core,Shared& shared,const CudaStatic& statics)
    {
        const unsigned count=unsigned(c.patches.size()/32);
        batches.resize(count);
        headers.resize(count);
        friction.resize(count);
        for(unsigned i=0;i<count;++i)
        {
            auto& b=batches[i];
            auto& h=headers[i];
            auto& f=friction[i];
            b.constraintType=PxgSolverConstraintDesc::eCONTACT;
            b.mConstraintBatchIndex=i;
            if(i>=core.numBatches) b.mask=statics.masks[i-core.numBatches];
            b.startConstraintIndex=unsigned(normals.size());
            b.blockContactIndex=b.startConstraintIndex;
            b.startFrictionIndex=unsigned(tangents.size());
            for(unsigned j=0;j<32;++j)
            {
                const auto& in=c.patches[i*32+j];
                if(in.bodyA==0xffffffffu) break;
                b.mDescStride++;
                b.bodyAIndex[j]=in.bodyA;
                b.bodyBIndex[j]=in.bodyB;
                b.remappedBodyAIndex[j]=in.outA;
                b.remappedBodyBIndex[j]=in.outB;
                b.slabId[j]=in.slab;
                if(c.jointBatch(i)) continue;
                h.invMass0_1_angDom0_1[j]=vec(in.mass);
                h.normal_staticFriction[j]=vec(in.normal);
                h.numNormalConstr[j]=in.normalCount;
                h.flags[j]=in.flags;
                h.maxPenBias[j]=in.bias.x;
                h.restitutionXdt[j]=in.bias.y;
                h.biasCoefficient[j]=in.bias.z;
                f.numFrictionConstr[j]=in.frictionCount;
                f.frictionNormals[0][j]=vec(in.tangent0);
                f.frictionNormals[1][j]=vec(in.tangent1);
                f.dynamicFriction[j]=in.tangent0.w;
                f.torsionalFrictionScale[j]=in.tangent1.w;
                f.biasCoefficient[j]=in.bias.w;
                f.broken[j]=in.broken;
                if(normals.size()<b.startConstraintIndex+in.normalCount) normals.resize(b.startConstraintIndex+in.normalCount);
                if(tangents.size()<b.startFrictionIndex+in.frictionCount) tangents.resize(b.startFrictionIndex+in.frictionCount);
                for(unsigned k=0;k<in.normalCount;++k)
                {
                    const auto& r=c.rows[in.firstRow+k];
                    auto& row=normals[b.startConstraintIndex+k];
                    row.raXn_extraCoeff[j]=vec(r.ra);
                    row.rbXn_targetVelW[j]=vec(r.rb);
                    row.resp0[j]=r.responseA;
                    row.resp1[j]=r.responseB;
                    row.appliedForce[j]=r.impulse;
                    row.separation[j]=r.separation;
                    row.maxImpulse[j]=r.maxImpulse;
                    row.biasCoefficient[j]=r.bias;
                }
                for(unsigned k=0;k<in.frictionCount;++k)
                {
                    const auto& r=c.rows[in.firstRow+in.normalCount+k];
                    auto& row=tangents[b.startFrictionIndex+k];
                    row.raXn_error[j]=vec(r.ra);
                    row.rbXn_targetVelW[j]=vec(r.rb);
                    row.resp0[j]=r.responseA;
                    row.resp1[j]=r.responseB;
                    row.appliedForce[j]=r.impulse;
                }
            }
        }
        auto& d=shared.iterativeData;
        if(!c.ends.empty()) core.constraintsPerPartition=upload(c.ends.data(),c.ends.size());
        joints.prepare(c,batches,core,d);
        if(normals.empty()) normals.resize(1);
        if(tangents.empty()) tangents.resize(1);
        d.blockConstraintBatch=upload(batches.data(),count);
        d.blockContactHeaders=upload(headers.data(),count);
        d.blockFrictionHeaders=upload(friction.data(),count);
        d.blockContactPoints=upload(normals.data(),normals.size());
        d.blockFrictions=upload(tangents.data(),tangents.size());
    }

    void solve(regression::ContactCase& c,PxgSolverCoreDesc* core,Shared* shared,unsigned step,const IterativeSolveDataTGS& data)
    {
        if(c.ends.empty())
        {
            CUDA_CALL(cudaMemcpy(c.marked.data()+step*c.active.size(),data.solverEncodedReferenceCount,c.active.size()*4,cudaMemcpyDeviceToHost));
            return;
        }
        float elapsed=0.f;
        for(unsigned i=0;i<step && i<c.positions;++i) elapsed+=c.accelerationStep.w;
        const float minPen=step>=c.positions ? 0.f : -PX_MAX_F32;
        const unsigned last=unsigned(c.ends.size()-1);
        // Both upstream kernels use SOLVE_BLOCK_PARTITION (64) launch bounds.
        markActiveSlabTGS<<<(c.ends.back()+1)/2,dim3(32,2)>>>(core,shared,0,last,minPen,elapsed,nullptr);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(c.marked.data()+step*c.active.size(),data.solverEncodedReferenceCount,c.active.size()*4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<=last;++i)
        {
            const unsigned n=c.ends[i]-(i ? c.ends[i-1] : 0);
            if(c.preciseCone)
                accurate_solveBlockUnified<<<(n+1)/2,dim3(32,2)>>>(core,shared,0,i,true,elapsed,minPen,nullptr);
            else
                solveBlockUnified<<<(n+1)/2,dim3(32,2)>>>(core,shared,0,i,true,elapsed,minPen,nullptr);
            CUDA_CALL(cudaGetLastError());
        }
    }
    void sample(regression::ContactCase& c,unsigned step,const IterativeSolveDataTGS& data)
    {
        if(c.jointBatch(0))
        {
            for(unsigned i=0;i<4;++i)
                CUDA_CALL(cudaMemcpy(&c.history[step*4+i],data.blockJointConstraintRowsCon[i].appliedForce,4,cudaMemcpyDeviceToHost));
            return;
        }
        CUDA_CALL(cudaMemcpy(&c.history[step*4],data.blockContactPoints[0].appliedForce,4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<3;++i)
            CUDA_CALL(cudaMemcpy(&c.history[step*4+1+i],data.blockFrictions[i].appliedForce,4,cudaMemcpyDeviceToHost));
    }

    void read(regression::ContactCase& c,PxgSolverCoreDesc& core,Shared& shared)
    {
        auto& d=shared.iterativeData;
        CUDA_CALL(cudaMemcpy(headers.data(),d.blockContactHeaders,headers.size()*sizeof(headers[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(normals.data(),d.blockContactPoints,normals.size()*sizeof(normals[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(friction.data(),d.blockFrictionHeaders,friction.size()*sizeof(friction[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(tangents.data(),d.blockFrictions,tangents.size()*sizeof(tangents[0]),cudaMemcpyDeviceToHost));
        joints.read(c,batches,core,d);
        for(unsigned i=0;i<batches.size();++i)
        {
            if(c.jointBatch(i)) continue;
            const auto& b=batches[i];
            for(unsigned j=0;j<b.mDescStride;++j)
            {
                auto& out=c.patches[i*32+j];
                out.normalCount=headers[i].numNormalConstr[j];
                out.frictionCount=friction[i].numFrictionConstr[j];
                out.broken=friction[i].broken[j];
                for(unsigned k=0;k<out.normalCount;++k)
                    c.rows[out.firstRow+k].impulse=normals[b.startConstraintIndex+k].appliedForce[j];
                for(unsigned k=0;k<out.frictionCount;++k)
                    c.rows[out.firstRow+out.normalCount+k].impulse=tangents[b.startFrictionIndex+k].appliedForce[j];
            }
        }
        CUDA_CALL(cudaFree(core.constraintsPerPartition));
        CUDA_CALL(cudaFree(d.blockConstraintBatch));
        CUDA_CALL(cudaFree(d.blockContactHeaders));
        CUDA_CALL(cudaFree(d.blockFrictionHeaders));
        CUDA_CALL(cudaFree(d.blockContactPoints));
        CUDA_CALL(cudaFree(d.blockFrictions));
    }
};

#include "TgsPrepReference.cuh"
#include "DirectRigidReference.cuh"
#include "RigidShapeReference.cuh"
#include "TgsFrameReference.cuh"
#include "PrimitiveReference.cuh"
#include "MeshReference.cuh"
#include "TgsRoutingReference.cuh"

static void run(regression::Case& c,regression::BodyCase* body=nullptr,bool velocity=false,FILE* file=nullptr,
                regression::ContactCase* contacts=nullptr,regression::PrepCase* raw=nullptr,
                regression::FrameCase* frame=nullptr)
{
    const auto& p=c.p;
    static_assert(sizeof(PxgSolverReferences)==4 && sizeof(regression::Vec)==sizeof(float4),"layout");
    PxgIslandContext island={};
    island.mBodyStartIndex=p.start;
    island.mBodyCount=p.bodies;
    island.mArticulationCount=p.articulations;
    if(contacts) island.mNumPartitions=unsigned(contacts->ends.size());
    CudaStatic statics;
    if(raw)
    {
        statics.pack(*raw);
        island.mBatchCount=p.averageBase/192;
        island.mStaticRigidBatchCount=PxU32(statics.masks.size());
    }
    PxgSolverCoreDesc core={};
    core.numSlabs=p.slabs;
    core.numBatches=p.averageBase/192;
    core.numArticBatches=0;
    core.accumulatedBodyDeltaVOffset=p.outputBase;
    core.solverBodyReferences=reinterpret_cast<PxgSolverReferences*>(upload(c.refs.data(),c.refs.size()));
    if(raw && !raw->links.empty()) checkRouting(*raw,core.solverBodyReferences);
    // A second view restricts conclude and writeback to the joint batches.
    // Synthetic contact rows have no corresponding SDK friction cache.
    const unsigned joints=contacts ? contacts->jointBatches : 0;
    PxgIslandContext views[]={island,{}};
    views[1].mBatchCount=joints;
    if(joints) views[1].mBatchStartIndex=contacts->jointFirst;
    core.islandContextPool=upload(views,joints ? 2 : 1);
    PxgSolverSharedDesc<IterativeSolveDataTGS> shared={};
    auto& data=shared.iterativeData;
    data.solverBodyVelPool=reinterpret_cast<float4*>(upload(c.velocities.data(),c.velocities.size()));
    data.solverEncodedReferenceCount=upload(c.active.data(),c.active.size());
    if(body) setupBodies(*body,core,shared,frame ? frame : raw,contacts);
    CudaFrame frameDriver;
    if(frame) frameDriver.gather(*frame,core,shared);
    UpstreamContacts solver;
    if(contacts) solver.prepare(*contacts,core,shared,statics);
    if(contacts && !contacts->jointInputs.empty())
    {
        shared.dt=1.f/contacts->invDt;
        shared.stepInvDtF32=1.f/shared.stepDt;
        shared.lengthScale=contacts->jointScale;
    }
    if(raw) statics.setup(*raw,core,shared);
    CudaPrep prep;
    if(raw) prep.setup(*raw,solver,core,shared);
    auto* deviceCore=upload(&core);
    auto* deviceShared=upload(&shared);
    if(contacts && !contacts->jointInputs.empty())
        solver.joints.generate(*contacts,solver.batches,core,data,deviceShared,raw ? nullptr : file);
    const unsigned grid=((p.bodies+p.start)*p.lanes+127)/128;
    const unsigned avgGrid=(p.bodies*p.lanes+127)/128;
    if(body)
    {
        if(raw)
        {
            contactConstraintBlockPrepareParallelLaunchTGS<<<unsigned((solver.batches.size()+1)/2),64>>>(prep.device,deviceShared);
            CUDA_CALL(cudaGetLastError());
        }
        initializeSolverVelocitiesTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared);
        const unsigned positions=contacts ? contacts->positions : regression::positionSteps;
        const unsigned velocities=contacts ? contacts->velocitiesCount : unsigned(velocity);
        for(unsigned step=0;step<positions;++step)
        {
            if(frame ? frame->substepForces : (!contacts || contacts->substepForces))
                applyTGSSubstepGravity<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,xyz(body->accelerationStep));
            if(step==0 && !frame)
            {
                CUDA_CALL(cudaMemcpy(c.velocities.data(),data.solverBodyVelPool,c.velocities.size()*16,cudaMemcpyDeviceToHost));
                if(std::fwrite(c.velocities.data(),16,c.velocities.size(),file)!=c.velocities.size()) std::exit(5);
                if(!velocity)
                    computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
            }
            if(contacts)
            {
                solver.solve(*contacts,deviceCore,deviceShared,step,data);
                computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
                statics.solve(*contacts,deviceCore,deviceShared,step);
                solver.sample(*contacts,step,data);
            }
            propagateAverageSolverBodyVelocityTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,false,step+1==positions);
        }
        writeBackBodiesTGS<<<(p.bodies+127)/128,128>>>(deviceCore,deviceShared,0);
        if(joints) concludeBlocksTGS<<<(joints+7)/8,256>>>(deviceCore,deviceShared,1);
        for(unsigned i=0;i<velocities;++i)
        {
            if(contacts) solver.solve(*contacts,deviceCore,deviceShared,positions+i,data);
            computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
            if(contacts)
            {
                statics.solve(*contacts,deviceCore,deviceShared,positions+i);
                solver.sample(*contacts,positions+i,data);
            }
            propagateAverageSolverBodyVelocityTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,true,false);
        }
    }
    else computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
    if(raw) writebackBlocksTGS<<<unsigned((solver.batches.size()+7)/8),256>>>(deviceCore,deviceShared,0);
    else if(joints) writebackBlocksTGS<<<(joints+7)/8,256>>>(deviceCore,deviceShared,1);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
    if(frame) frameDriver.finish(*frame,core,deviceCore,deviceShared);
    if(body) readBodies(*body,core);
    if(contacts) solver.read(*contacts,core,shared);
    if(raw) prep.read(*raw,solver,core,shared);
    if(raw) statics.unpack(*raw,core,shared);
    CUDA_CALL(cudaMemcpy(c.velocities.data(),data.solverBodyVelPool,c.velocities.size()*16,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(c.active.data(),data.solverEncodedReferenceCount,c.active.size()*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(deviceCore));
    CUDA_CALL(cudaFree(deviceShared));
    CUDA_CALL(cudaFree(core.solverBodyReferences));
    CUDA_CALL(cudaFree(core.islandContextPool));
    CUDA_CALL(cudaFree(data.solverBodyVelPool));
    CUDA_CALL(cudaFree(data.solverEncodedReferenceCount));
}


#include "TgsD6Reference.cuh"
int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    FILE* file=std::fopen(argv[1],"wb");
    if(!file) return 3;
    if(std::fwrite(regression::referenceFormat,sizeof(regression::referenceFormat),1,file)!=1) return 5;
    if(!writeDirectRigid(file) || !writeRigidShapes(file) || !writeD6(file)) return 5;
    unsigned cases=0;
    for(auto n:regression::sizes)
        for(auto s:regression::partitions)
        {
            regression::Case c(n,s);
            run(c);
            if(std::fwrite(c.velocities.data(),16,c.velocities.size(),file)!=c.velocities.size() ||
               std::fwrite(c.active.data(),4,c.active.size(),file)!=c.active.size()) return 5;
            ++cases;
        }
    std::printf("Upstream computeAverageSolverBodyVelocityTGS: %u cases\n",cases);
    cases=0;
    if(!regression::visitBodies([&](regression::BodyCase& c,bool velocity) {
        run(c,&c,velocity,file);
        ++cases;
        return std::fwrite(c.velocities.data(),16,c.velocities.size(),file)==c.velocities.size() &&
               std::fwrite(c.active.data(),4,c.active.size(),file)==c.active.size() &&
               std::fwrite(c.bodies.data(),sizeof(c.bodies[0]),c.bodies.size(),file)==c.bodies.size();
    })) return 5;
    std::printf("Upstream TGS body pipeline: %u cases\n",cases);
    cases=0;
    auto writeContacts=[&](regression::ContactCase& c,regression::PrepCase* raw) {
        run(c,&c,true,file,&c,raw);
        ++cases;
        const auto packed=c.pack();
        return std::fwrite(c.history.data(),4,c.history.size(),file)==c.history.size() &&
               std::fwrite(c.velocities.data(),16,c.velocities.size(),file)==c.velocities.size() &&
               std::fwrite(c.active.data(),4,c.active.size(),file)==c.active.size() &&
               std::fwrite(c.bodies.data(),sizeof(c.bodies[0]),c.bodies.size(),file)==c.bodies.size() &&
               std::fwrite(c.marked.data(),4,c.marked.size(),file)==c.marked.size() &&
               std::fwrite(packed.data(),1,packed.size(),file)==packed.size();
    };
    if(!regression::visitContacts([&](regression::ContactCase& c) { return writeContacts(c,nullptr); })) return 5;
    std::printf("Upstream markActiveSlabTGS + solveBlockUnified: %u cases\n",cases);
    cases=0;
    if(!regression::visitJoints([&](regression::ContactCase& c) {
        if(c.jointBatches==c.ends.back()) return writeContacts(c,nullptr);
        auto control=c;
        control.preciseCone=true;
        return writeContacts(c,nullptr) && writeContacts(control,nullptr);
    })) return 5;
    std::printf("Upstream 1D joint solve, conclude and writeback including precise cone controls: %u runs\n",cases);
    cases=0;
    if(!regression::visitJointPrep([&](regression::ContactCase& c) { return writeContacts(c,nullptr); })) return 5;
    std::printf("Upstream jointConstraintBlockPrepareParallelLaunchTGS and solve: %u cases\n",cases);
    cases=0;
    if(!regression::visitPrep([&](regression::PrepCase& c) {
        return writeContacts(c,&c) &&
               std::fwrite(c.cache.data(),sizeof(c.cache[0]),c.cache.size(),file)==c.cache.size() &&
               std::fwrite(c.report.data(),4,c.report.size(),file)==c.report.size();
    },true)) return 5;
    std::printf("Upstream contact preparation + solver + writeback: %u cases\n",cases);
    cases=0;
    if(!regression::visitStatic([&](regression::StaticCase& c) {
        return writeContacts(c,&c) &&
               std::fwrite(c.cache.data(),sizeof(c.cache[0]),c.cache.size(),file)==c.cache.size() &&
               std::fwrite(c.report.data(),4,c.report.size(),file)==c.report.size();
    },true)) return 5;
    std::printf("Upstream solveStaticBlockTGS + propagateStaticSolverBodyVelocitiesTGS: %u cases\n",cases);
    cases=0;
    if(!regression::visitStaticJoints([&](regression::StaticCase& c) {
        return writeContacts(c,&c) &&
               std::fwrite(c.cache.data(),sizeof(c.cache[0]),c.cache.size(),file)==c.cache.size() &&
               std::fwrite(c.report.data(),4,c.report.size(),file)==c.report.size();
    })) return 5;
    std::printf("Upstream mixed static joints and contacts: %u cases\n",cases);
    cases=0;
    std::vector<physx::vk::PrimitiveContact> previousManagers;
    if(!regression::visitFrames([&](regression::FrameCase& c) {
        if(c.historyStep)
        {
            regression::primitive::Case np;
            np.platform(c,false);
            if(c.step>1) np.results=previousManagers;
            cudaPrimitives(np);
            previousManagers=np.results;
            if(std::fwrite(np.results.data(),sizeof(np.results[0]),np.results.size(),file)!=np.results.size()) return false;
            unsigned force=c.mode==3 ? 1 : 0;
            for(auto& m:c.manifolds)
            {
                const auto& h=np.results[m.manager];
                if(h.count!=(c.mode==4 ? 2u : 1u) || h.flags) return false;
                m.writeback=force;
                force+=h.count;
                m.count=c.patches[m.manager].normalCount=h.count;
                m.normalRestitution=h.normalRestitution;
                m.material={0,h.staticFriction,h.dynamicFriction,h.damping};
                for(unsigned j=0;j<h.count;++j)
                    c.points[m.firstPoint+j]={h.points[j],{0,0,0,PX_MAX_F32}};
            }
        }
        run(c,&c,true,file,c.mode?&c:nullptr,c.mode?&c:nullptr,&c);
        const auto scene=c.scene();
        if(std::fwrite(scene.data(),1,scene.size(),file)!=scene.size() ||
           std::fwrite(c.frames.data(),sizeof(c.frames[0]),c.frames.size(),file)!=c.frames.size()) return false;
        for(const auto& b:c.bodies)
            if(std::fwrite(&b.linear,16,1,file)!=1 || std::fwrite(&b.angular,16,1,file)!=1) return false;
        if(c.historyStep && std::fwrite(c.cache.data(),sizeof(c.cache[0]),c.cache.size(),file)!=c.cache.size()) return false;
        ++cases;
        return c.report.empty() || std::fwrite(c.report.data(),4,c.report.size(),file)==c.report.size();
    },true)) return 5;
    std::printf("Upstream TGS pre/post integration: %u frames\n",cases);
    if(!writePrimitives(file)) return 5;
    if(!regression::mesh::writeMesh(file,false) || !regression::mesh::writeMesh(file,true)) return 7;
    if(!writeSdfTriangles(file)) return 8;
    if(!writeArticulations(file)) return 9;
    return std::fclose(file)!=0;
}
