// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxgD6JointData.h"
extern "C" __global__ void constraint1DPrePrepLaunch(PxgPrePrepDesc*,PxgSolverSharedDesc<IterativeSolveData>*);

// Exercise 3^6 motion masks with four independent frame/drive/limit sets.
// Record inputs as well as outputs so replay needs no CUDA headers or trig.
static bool writeD6(FILE* file)
{
    constexpr unsigned count=729*4;
    static_assert(sizeof(PxgD6JointData)==sizeof(vk::TgsD6Input::data),"D6 reference ABI");
    std::vector<PxgD6JointData> constants(count);
    std::vector<PxgConstraintPrePrep> pre(count);
    std::vector<PxgSolverBodyData> bodies(2*count);
    std::vector<vk::TgsPrepBody> frames(2*count);
    std::vector<PxU32> indices(2*count);
    for(unsigned i=0;i<count;i++) {
        const unsigned variant=i/729;
        auto& c=constants[i];
        std::memset(&c,0,sizeof(c));
        c.invMassScale.lin0X_ang0Y_lin1Z_ang1W=make_float4(1,0.25f,0.5f,1);
        c.c2b[0]=PxTransform32(PxVec3(0,-0.125f,0),PxQuat(0.125f,PxVec3(0,0,1)));
        c.c2b[1]=PxTransform32(PxVec3(0.25f,0,0),PxQuat(-0.125f,PxVec3(1,0,0)));
        for(unsigned k=0,m=i%729;k<6;k++,m/=3) {
            if(m%3==0) c.locked|=1u<<k;
            if(m%3==1) c.limited|=1u<<k;
            if(m%3!=0 && variant!=0) c.driving|=1u<<k;
            c.drive[k]=PxgD6JointDrive(variant==2 ? 0.f : 8.f,2.f,4.f+k,bool(k%2));
            if(k%3) c.drive[k].flags|=PxgD6JointDriveFlag::eOUTPUT_FORCE;
        }
        if(variant>=2 && !(c.locked&56)) c.driving=(c.driving&7)|64;
        c.drivePosition=PxTransform(PxVec3(0.25f,0,-0.125f),PxQuat(0.5f,PxVec3(0,0.6f,0.8f)));
        c.driveAngularVelocity=PxVec3(1,2,-0.5f);
        c.driveLinearVelocity=PxVec3(-0.25f,0.125f,0.5f);
        c.mUseDistanceLimit=c.mUseNewLinearLimits=true;
        c.mUseConeLimit=variant!=2;
        c.mUsePyramidLimits=variant!=0;
        c.distanceLimit.value=0.5f;
        c.distanceMinDist=1e-6f;
        c.twistLimit.lower=-0.4f;
        c.twistLimit.upper=0.3f;
        c.swingLimit.yAngle=0.3f;
        c.swingLimit.zAngle=0.45f;
        c.pyramidSwingLimit.yAngleMin=-0.125f;
        c.pyramidSwingLimit.yAngleMax=0.375f;
        c.pyramidSwingLimit.zAngleMin=-0.375f;
        c.pyramidSwingLimit.zAngleMax=0.25f;
        for(auto* lim:{&c.linearLimitX,&c.linearLimitY,&c.linearLimitZ}) {
            lim->lower=-0.125f;
            lim->upper=0.25f;
        }
        PxgJointLimitParameters* limits[]={&c.distanceLimit,&c.linearLimitX,&c.linearLimitY,&c.linearLimitZ,
                                         &c.twistLimit,&c.swingLimit,&c.pyramidSwingLimit};
        for(auto* lim:limits) {
            if(variant==2) { lim->stiffness=8; lim->damping=1; }
            else { lim->restitution=0.25f; lim->bounceThreshold=0.5f; }
        }
        for(unsigned k=0;k<2;k++) {
            unsigned id=i*2+k;
            auto& f=frames[id];
            const float t=float(i%43+1)/64;
            PxQuat q(k ? t : -0.5f*t,k ? PxVec3(0,0.6f,0.8f) : PxVec3(1,0,0));
            if(k && variant==3) q=-q;
            f.rotation={q.x,q.y,q.z,q.w};
            f.position=k ? vk::TgsVector{t,-0.25f,t*2,0} : vk::TgsVector{0.125f,t,-0.5f,0};
            bodies[id].body2World=PxAlignedTransform(vec(f.position),PxAlignedQuat(vec(f.rotation)));
            indices[id]=id;
        }
        pre[i].mNodeIndexA=PxNodeIndex(i*2);
        pre[i].mNodeIndexB=PxNodeIndex(i*2+1);
        pre[i].mFlags=1024u|(variant==3 ? 512u : 0u)|(i%113==0 ? 4096u : 0u);
        pre[i].mLinBreakForce=123;
        pre[i].mAngBreakForce=456;
    }
    PxgPrePrepDesc desc={};
    desc.nbD6RigidJoints=count;
    desc.rigidJointData=upload(constants.data(),count);
    desc.rigidConstraintPrePrep=upload(pre.data(),count);
    desc.mSolverBodyData=upload(bodies.data(),bodies.size());
    desc.solverBodyIndices=upload(indices.data(),indices.size());
    std::vector<PxgConstraintData> out(count);
    std::vector<Px1DConstraint> rows(count*20);
    desc.constraintData=upload(out.data(),count);
    desc.constraintRows=upload(rows.data(),rows.size());
    auto* device=upload(&desc);
    constraint1DPrePrepLaunch<<<(count+127)/128,128>>>(device,nullptr);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(out.data(),desc.constraintData,count*sizeof(out[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(rows.data(),desc.constraintRows,rows.size()*sizeof(rows[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(device));
    CUDA_CALL(cudaFree(desc.constraintData));
    CUDA_CALL(cudaFree(desc.constraintRows));
    CUDA_CALL(cudaFree(desc.solverBodyIndices));
    CUDA_CALL(cudaFree(desc.mSolverBodyData));
    CUDA_CALL(cudaFree(const_cast<PxgD6JointData*>(desc.rigidJointData)));
    CUDA_CALL(cudaFree(const_cast<PxgConstraintPrePrep*>(desc.rigidConstraintPrePrep)));
    if(std::fwrite(frames.data(),sizeof(frames[0]),frames.size(),file)!=frames.size()) return false;
    unsigned n=0;
    for(unsigned i=0;i<count;i++) {
        const auto& h=out[i];
        const auto& r=h.mNumRows_Flags_StartIndex;
        vk::TgsJointInput job={};
        std::memcpy(&job.anchorA,&h.mRaWorld_linBreakForceW,16);
        std::memcpy(&job.anchorB,&h.mRbWorld_angBreakForceW,16);
        std::memcpy(&job.scales,&h.mInvMassScale,16);
        job.count=r.x;
        job.flags=r.y;
        job.first=r.z;
        if(r.x>20 || r.y!=pre[i].mFlags || r.z!=i*20 ||
           std::fwrite(&constants[i],sizeof(constants[i]),1,file)!=1 ||
           std::fwrite(&job,sizeof(job),1,file)!=1 ||
           std::fwrite(&rows[i*20],sizeof(rows[0]),r.x,file)!=r.x) return false;
        n+=r.x;
    }
    std::printf("Upstream constraint1DPrePrepLaunch: %u D6 joints, %u rows\n",count,n);
    return n>0;
}
