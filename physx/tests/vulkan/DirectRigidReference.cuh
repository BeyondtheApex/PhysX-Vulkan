// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxgSimulationCoreDesc.h"
#include "DirectRigidCases.h"

namespace physx { struct PxgRigidBodyAcceleration; }
extern "C" {
__global__ void getRigidDynamicGlobalPose(PxTransform*,const PxU32*,const PxgBodySim*,PxU32);
__global__ void getRigidDynamicLinearVelocity(PxVec3*,const PxU32*,const PxgBodySim*,PxU32);
__global__ void getRigidDynamicAngularVelocity(PxVec3*,const PxU32*,const PxgBodySim*,PxU32);
__global__ void getRigidDynamicLinearAcceleration(PxVec3*,const PxU32*,const PxgRigidBodyAcceleration*,PxU32);
__global__ void getRigidDynamicAngularAcceleration(PxVec3*,const PxU32*,const PxgRigidBodyAcceleration*,PxU32);
__global__ void setRigidDynamicGlobalPose(const PxTransform*,const PxU32*,const PxgUpdateActorDataDesc*,PxU32,PxU32);
__global__ void setRigidDynamicLinearVelocity(const PxVec3*,const PxU32*,const PxgUpdateActorDataDesc*,PxgBodySimVelocities*,PxU32);
__global__ void setRigidDynamicAngularVelocity(const PxVec3*,const PxU32*,const PxgUpdateActorDataDesc*,PxgBodySimVelocities*,PxU32);
__global__ void setRigidDynamicForce(const PxVec3*,const PxU32*,const PxgUpdateActorDataDesc*,PxU32);
__global__ void setRigidDynamicTorque(const PxVec3*,const PxU32*,const PxgUpdateActorDataDesc*,PxU32);
}

extern "C" __global__ void computeRigidBodyAccelerations(PxgRigidBodyAcceleration*,const PxgBodySim*,
    const PxgBodySimVelocities*,PxU32,float);

static void scatterDirect(regression::DirectCase::Data* data,const PxU32* ids,const PxgUpdateActorDataDesc* d,
                          PxgBodySimVelocities* history,unsigned n)
{
    const unsigned blocks=(n+127)/128,stride=regression::DirectCase::count;
    auto* pose=reinterpret_cast<PxTransform*>(data->pose);
    auto* vecs=reinterpret_cast<PxVec3*>(data->vectors);
    setRigidDynamicGlobalPose<<<blocks,128>>>(pose,ids,d,n,0);
    setRigidDynamicLinearVelocity<<<blocks,128>>>(vecs,ids,d,history,n);
    setRigidDynamicAngularVelocity<<<blocks,128>>>(vecs+stride,ids,d,history,n);
    setRigidDynamicForce<<<blocks,128>>>(vecs+2*stride,ids,d,n);
    setRigidDynamicTorque<<<blocks,128>>>(vecs+3*stride,ids,d,n);
    CUDA_CALL(cudaGetLastError());
}

static bool writeDirectRigid(FILE* file)
{
    using C=regression::DirectCase;
    constexpr unsigned n=C::count,blocks=(n+127)/128;
    static_assert(sizeof(PxTransform)==28 && sizeof(PxVec3)==12 && sizeof(PxgBodySimVelocities)==sizeof(C::Pair),"direct ABI");
    C c;
    auto* bodies=reinterpret_cast<PxgBodySim*>(upload(c.bodies,C::capacity));
    auto* history=reinterpret_cast<PxgBodySimVelocities*>(upload(c.previous,C::capacity));
    auto* accel=reinterpret_cast<PxgRigidBodyAcceleration*>(upload(c.acceleration,C::capacity));
    auto* ids=upload(c.ids,n);
    PxgUpdateActorDataDesc desc{};
    desc.mBodySimBufferDeviceData=bodies;
    auto* d=upload(&desc);
    auto* data=upload(&c.writes);
    auto* pose=reinterpret_cast<PxTransform*>(data->pose);
    auto* vecs=reinterpret_cast<PxVec3*>(data->vectors);
    auto read=[&](C::Data& result)
    {
        getRigidDynamicGlobalPose<<<blocks,128>>>(pose,ids,bodies,n);
        getRigidDynamicLinearVelocity<<<blocks,128>>>(vecs,ids,bodies,n);
        getRigidDynamicAngularVelocity<<<blocks,128>>>(vecs+n,ids,bodies,n);
        getRigidDynamicLinearAcceleration<<<blocks,128>>>(vecs+2*n,ids,accel,n);
        getRigidDynamicAngularAcceleration<<<blocks,128>>>(vecs+3*n,ids,accel,n);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(&result,data,sizeof(result),cudaMemcpyDeviceToHost));
    };
    read(c.before);
    CUDA_CALL(cudaMemcpy(data,&c.writes,sizeof(c.writes),cudaMemcpyHostToDevice));
    scatterDirect(data,ids,d,history,n);
    read(c.after);
    CUDA_CALL(cudaMemcpy(c.bodies,bodies,sizeof(c.bodies),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(c.previous,history,sizeof(c.previous),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(data)); CUDA_CALL(cudaFree(d)); CUDA_CALL(cudaFree(ids));
    CUDA_CALL(cudaFree(accel)); CUDA_CALL(cudaFree(history)); CUDA_CALL(cudaFree(bodies));
    return std::fwrite(&c,sizeof(c),1,file)==1;
}
