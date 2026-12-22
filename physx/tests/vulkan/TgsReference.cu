// SPDX-License-Identifier: Apache-2.0
// Link the unmodified solverMultiBlockTGS.cu object from the pinned CUDA build.
#include "PxgCommonDefines.h"
#include "PxgSolverBody.h"
#include "PxgIslandContext.h"
#include "PxgSolverCoreDesc.h"
#include "PxgBodySim.h"
#include "TgsCases.h"
#include <cstdio>
#include <cstdlib>

using namespace physx;
extern "C" __global__ void computeAverageSolverBodyVelocityTGS(
    const PxgSolverCoreDesc*, const PxgSolverSharedDesc<IterativeSolveDataTGS>*);
using Shared = PxgSolverSharedDesc<IterativeSolveDataTGS>;
extern "C" __global__ void initializeSolverVelocitiesTGS(const PxgSolverCoreDesc*,const Shared*);
extern "C" __global__ void applyTGSSubstepGravity(const PxgSolverCoreDesc*,const Shared*,PxVec3);
extern "C" __global__ void propagateAverageSolverBodyVelocityTGS(const PxgSolverCoreDesc*,const Shared*,bool,bool);
extern "C" __global__ void writeBackBodiesTGS(const PxgSolverCoreDesc*,const Shared*,PxU32);

#define CUDA_CALL(call) do { auto e=(call); if(e!=cudaSuccess){ \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(e)); std::exit(4); } } while(0)

template<class T> static T* upload(const T* data, size_t count=1)
{
    T* d;
    CUDA_CALL(cudaMalloc(&d,count*sizeof(T)));
    CUDA_CALL(cudaMemcpy(d,data,count*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}

static float4 vec(regression::Vec v) { return make_float4(v.x,v.y,v.z,v.w); }
static PxVec3 xyz(regression::Vec v) { return PxVec3(v.x,v.y,v.z); }

static void setupBodies(regression::BodyCase& c,PxgSolverCoreDesc& core,Shared& shared)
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

static void run(regression::Case& c,regression::BodyCase* body=nullptr,bool velocity=false,FILE* file=nullptr)
{
    const auto& p=c.p;
    static_assert(sizeof(PxgSolverReferences)==4 && sizeof(regression::Vec)==sizeof(float4),"layout");
    PxgIslandContext island={};
    island.mBodyStartIndex=p.start;
    island.mBodyCount=p.bodies;
    island.mArticulationCount=p.articulations;
    PxgSolverCoreDesc core={};
    core.numSlabs=p.slabs;
    core.numBatches=p.averageBase/192;
    core.numArticBatches=0;
    core.accumulatedBodyDeltaVOffset=p.outputBase;
    core.solverBodyReferences=reinterpret_cast<PxgSolverReferences*>(upload(c.refs.data(),c.refs.size()));
    core.islandContextPool=upload(&island);
    PxgSolverSharedDesc<IterativeSolveDataTGS> shared={};
    auto& data=shared.iterativeData;
    data.solverBodyVelPool=reinterpret_cast<float4*>(upload(c.velocities.data(),c.velocities.size()));
    data.solverEncodedReferenceCount=upload(c.active.data(),c.active.size());
    if(body) setupBodies(*body,core,shared);
    auto* deviceCore=upload(&core);
    auto* deviceShared=upload(&shared);
    const unsigned grid=((p.bodies+p.start)*p.lanes+127)/128;
    const unsigned avgGrid=(p.bodies*p.lanes+127)/128;
    if(body)
    {
        initializeSolverVelocitiesTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared);
        for(unsigned step=0;step<regression::positionSteps;++step)
        {
            applyTGSSubstepGravity<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,xyz(body->accelerationStep));
            if(step==0)
            {
                CUDA_CALL(cudaMemcpy(c.velocities.data(),data.solverBodyVelPool,c.velocities.size()*16,cudaMemcpyDeviceToHost));
                if(std::fwrite(c.velocities.data(),16,c.velocities.size(),file)!=c.velocities.size()) std::exit(5);
                if(!velocity)
                    computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
            }
            propagateAverageSolverBodyVelocityTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,false,step+1==regression::positionSteps);
        }
        writeBackBodiesTGS<<<(p.bodies+127)/128,128>>>(deviceCore,deviceShared,0);
        if(velocity)
        {
            computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
            propagateAverageSolverBodyVelocityTGS<<<grid,dim3(32,4)>>>(deviceCore,deviceShared,true,false);
        }
    }
    else computeAverageSolverBodyVelocityTGS<<<avgGrid,dim3(32,4)>>>(deviceCore,deviceShared);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaDeviceSynchronize());
    if(body) readBodies(*body,core);
    CUDA_CALL(cudaMemcpy(c.velocities.data(),data.solverBodyVelPool,c.velocities.size()*16,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(c.active.data(),data.solverEncodedReferenceCount,c.active.size()*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(deviceCore));
    CUDA_CALL(cudaFree(deviceShared));
    CUDA_CALL(cudaFree(core.solverBodyReferences));
    CUDA_CALL(cudaFree(core.islandContextPool));
    CUDA_CALL(cudaFree(data.solverBodyVelPool));
    CUDA_CALL(cudaFree(data.solverEncodedReferenceCount));
}

int main(int argc,char** argv)
{
    if(argc!=2) return 2;
    FILE* file=std::fopen(argv[1],"wb");
    if(!file) return 3;
    if(std::fwrite(regression::referenceFormat,sizeof(regression::referenceFormat),1,file)!=1) return 5;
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
    return std::fclose(file)!=0;
}
