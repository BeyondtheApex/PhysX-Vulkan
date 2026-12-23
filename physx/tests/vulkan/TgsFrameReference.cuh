// SPDX-License-Identifier: Apache-2.0
#pragma once
extern "C" __global__ void preIntegrationLaunchTGS(PxU32,PxU32,float,PxVec3,PxgSolverBodyData*,
    PxgSolverBodySleepData*,PxgSolverTxIData*,const PxgBodySim*,const PxNodeIndex*,PxAlignedTransform*,float4*,PxU32*,bool);
extern "C" __global__ void initStaticKinematics(PxU32,PxU32,PxgSolverBodyData*,PxgSolverTxIData*,
    PxAlignedTransform*,float4*,PxNodeIndex*,PxU32*);
extern "C" __global__ void integrateCoreParallelLaunchTGS(PxU32,const PxgSolverCoreDesc*,const Shared*,
    const PxU32*,const PxU32*,const PxU32*);

struct CudaFrame
{
    PxU32 *map=nullptr,*islands=nullptr,*touches=nullptr,*interactions=nullptr;
    PxNodeIndex* indices=nullptr;
    void gather(regression::FrameCase& c,PxgSolverCoreDesc& core,Shared& shared)
    {
        using Sim=regression::FrameCase::Sim;
        static_assert(sizeof(PxgBodySim)==sizeof(Sim) && offsetof(PxgBodySim,lockFlags)==offsetof(Sim,locks) &&
                      offsetof(PxgBodySim,body2World)==offsetof(Sim,rotation) &&
                      offsetof(PxgBodySim,internalFlags)==offsetof(Sim,flags) &&
                      offsetof(PxgBodySim,externalAngularAcceleration)==offsetof(Sim,externalAngular),"PxgBodySim layout");
        const unsigned n=core.numSolverBodies,capacity=unsigned(c.nodes.size());
        std::vector<PxNodeIndex> order(n);
        std::vector<unsigned> ids(capacity),counts(capacity),hits(capacity),solver(capacity,0xffffffffu);
        for(unsigned i=1;i<n;++i) order[i]=PxNodeIndex(c.slots[i].node);
        for(unsigned i=0;i<capacity;++i)
        {
            ids[i]=capacity-i-1;
            counts[i]=c.nodes[i].interactions;
            hits[ids[i]]=c.nodes[i].staticTouches;
        }
        indices=upload(order.data(),n);
        map=upload(solver.data(),capacity);
        islands=upload(ids.data(),capacity);
        touches=upload(hits.data(),capacity);
        interactions=upload(counts.data(),capacity);
        CUDA_CALL(cudaFree(core.mBodySimBufferDeviceData));
        core.mBodySimBufferDeviceData=reinterpret_cast<PxgBodySim*>(upload(c.sims.data(),capacity));
        CUDA_CALL(cudaMalloc(&core.outBody2World,n*sizeof(PxAlignedTransform)));
        CUDA_CALL(cudaMalloc(&core.solverBodySleepDataPool,n*sizeof(PxgSolverBodySleepData)));
        CUDA_CALL(cudaMalloc(&core.mBodySimPrevVelocitiesBufferDeviceData,capacity*sizeof(PxgBodySimVelocities)));
        CUDA_CALL(cudaMemset(core.mBodySimPrevVelocitiesBufferDeviceData,0,capacity*sizeof(PxgBodySimVelocities)));
        if(c.direct)
        {
            regression::DirectCase input;
            for(unsigned i=0;i<c.p.bodies;++i) input.ids[i]=c.slots[i+c.p.start].node;
            auto* nodes=upload(input.ids,c.p.bodies);
            auto* data=upload(&input.writes);
            PxgUpdateActorDataDesc desc{};
            desc.mBodySimBufferDeviceData=core.mBodySimBufferDeviceData;
            auto* update=upload(&desc);
            scatterDirect(data,nodes,update,core.mBodySimPrevVelocitiesBufferDeviceData,c.p.bodies);
            CUDA_CALL(cudaFree(data)); CUDA_CALL(cudaFree(nodes)); CUDA_CALL(cudaFree(update));
        }
        core.enableStabilization=c.stabilize;
        shared.dt=1.0f/c.invDt;
        preIntegrationLaunchTGS<<<(c.p.bodies+127)/128,128>>>(c.p.start,n,shared.dt,xyz(c.accelerationStep),
            core.solverBodyDataPool,core.solverBodySleepDataPool,core.solverBodyTxIDataPool,core.mBodySimBufferDeviceData,
            indices,core.outBody2World,core.outSolverVelocity,map,c.substepForces);
        CUDA_CALL(cudaGetLastError());
        initStaticKinematics<<<(c.p.start+127)/128,128>>>(c.p.start,n,core.solverBodyDataPool,core.solverBodyTxIDataPool,
            core.outBody2World,core.outSolverVelocity,indices,map);
        CUDA_CALL(cudaGetLastError());
        std::vector<float4> initial(n*2);
        CUDA_CALL(cudaMemcpy(initial.data(),core.outSolverVelocity,n*2*sizeof(float4),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<n;++i)
        {
            c.bodies[i].linear=unpack(initial[i]);
            c.bodies[i].angular=unpack(initial[n+i]);
        }
    }
    void finish(regression::FrameCase& c,PxgSolverCoreDesc& core,PxgSolverCoreDesc* d,Shared* shared)
    {
        integrateCoreParallelLaunchTGS<<<(c.p.bodies+127)/128,128>>>(c.p.start,d,shared,islands,touches,interactions);
        CUDA_CALL(cudaGetLastError());
        const unsigned n=core.numSolverBodies,capacity=unsigned(c.nodes.size());
        if(c.direct)
        {
            PxgRigidBodyAcceleration* accel;
            const auto bytes=capacity*sizeof(regression::DirectCase::Pair);
            CUDA_CALL(cudaMalloc(&accel,bytes));
            CUDA_CALL(cudaMemset(accel,0,bytes));
            computeRigidBodyAccelerations<<<(capacity+127)/128,128>>>(accel,core.mBodySimBufferDeviceData,
                core.mBodySimPrevVelocitiesBufferDeviceData,capacity,c.invDt);
            CUDA_CALL(cudaGetLastError());
            std::vector<regression::DirectCase::Pair> results(capacity);
            CUDA_CALL(cudaMemcpy(results.data(),accel,bytes,cudaMemcpyDeviceToHost));
            CUDA_CALL(cudaFree(accel));
            for(unsigned i=0;i<capacity;++i)
            {
                c.nodes[i].linearAcceleration=results[i].linear;
                c.nodes[i].angularAcceleration=results[i].angular;
            }
        }
        std::vector<unsigned> inverse(capacity);
        std::vector<PxgSolverBodyData> prep(n);
        std::vector<PxgSolverTxIData> tx(n);
        std::vector<PxgSolverBodySleepData> sleep(n);
        std::vector<PxgBodySimVelocities> previous(capacity);
        CUDA_CALL(cudaMemcpy(c.sims.data(),core.mBodySimBufferDeviceData,capacity*sizeof(PxgBodySim),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(inverse.data(),map,capacity*4,cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(sleep.data(),core.solverBodySleepDataPool,n*sizeof(sleep[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(prep.data(),core.solverBodyDataPool,n*sizeof(prep[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(tx.data(),core.solverBodyTxIDataPool,n*sizeof(tx[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(previous.data(),core.mBodySimPrevVelocitiesBufferDeviceData,capacity*sizeof(previous[0]),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<capacity;++i)
        {
            c.nodes[i].solverIndex=inverse[i];
            if(c.direct) continue;
            c.nodes[i].previousLinear=unpack(previous[i].linearVelocity);
            c.nodes[i].previousAngular=unpack(previous[i].angularVelocity);
        }
        for(unsigned i=c.p.start;i<n;++i)
        {
            const auto& v=prep[i];
            auto& slot=c.slots[i];
            if(v.islandNodeIndex.index()!=slot.node) std::exit(7);
            slot.bodyFlags=v.flags;
            slot.reportThreshold=v.reportThreshold;
            slot.wakeCounter=sleep[i].wakeCounter;
            slot.sleepFlags=sleep[i].internalFlags;
            auto& f=c.frames[i];
            f.linearMass=unpack(v.initialLinVelXYZ_invMassW);
            f.angularClamp=unpack(v.initialAngVelXYZ_penBiasClamp);
            f.position=unpack(v.body2World.p);
            f.rotation=unpack(v.body2World.q.q);
            f.maxImpulse=v.maxImpulse;
            f.slop=v.offsetSlop;
            auto column=[](const PxVec3& x) {return regression::Vec{x.x,x.y,x.z,0};};
            f.inertia0=column(tx[i].sqrtInvInertia.column0);
            f.inertia1=column(tx[i].sqrtInvInertia.column1);
            f.inertia2=column(tx[i].sqrtInvInertia.column2);
        }
        CUDA_CALL(cudaFree(map));
        CUDA_CALL(cudaFree(indices));
        CUDA_CALL(cudaFree(islands));
        CUDA_CALL(cudaFree(touches));
        CUDA_CALL(cudaFree(interactions));
        CUDA_CALL(cudaFree(core.solverBodySleepDataPool));
        CUDA_CALL(cudaFree(core.mBodySimPrevVelocitiesBufferDeviceData));
        CUDA_CALL(cudaFree(core.outBody2World));
    }
};
