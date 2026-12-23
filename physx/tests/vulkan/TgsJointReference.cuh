// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxgSolverConstraintBlock1D.h"
#include "PxgConstraintWriteBack.h"
extern "C" __global__ void concludeBlocksTGS(const PxgSolverCoreDesc*,const Shared*,PxU32);
extern "C" __global__ void jointConstraintBlockPrepareParallelLaunchTGS(PxgConstraintPrepareDesc*,Shared*);

// Layout conversion only. markActiveSlabTGS, solveBlockUnified, concludeBlocksTGS
// and writebackBlocksTGS all come from the unmodified upstream CUDA object.
struct CudaJoints
{
    using H=vk::TgsJointHeader;
    using R=vk::TgsJointRow;
    using B=vk::TgsJointBasis;
    std::vector<PxgTGSBlockSolverConstraint1DHeader> heads;
    std::vector<PxgTGSBlockSolverConstraint1DCon> rows;
    std::vector<PxgConstraintWriteback> reports;

    void prepare(const regression::ContactCase& c,std::vector<PxgBlockConstraintBatch>& batches,
                 PxgSolverCoreDesc& core,IterativeSolveDataTGS& data)
    {
        if(!c.jointBatches) return;
        heads.resize(c.jointBatches);
        reports.resize(heads.size()*32);
        for(unsigned i=0;i<c.jointBatches;i++)
        {
            auto& batch=batches[c.jointFirst+i];
            batch.mConstraintBatchIndex=i;
            batch.constraintType=PxgSolverConstraintDesc::eCONSTRAINT_1D;
            batch.mStartPartitionIndex=i*32;
            batch.startConstraintIndex=unsigned(rows.size());
            auto& h=heads[i];
            for(unsigned j=0;j<batch.mDescStride;j++)
            {
                const unsigned index=i*32+j;
                H in;
                std::memcpy(&in,&c.patches[c.jointFirst*32+index],sizeof(in));
                const auto* base=reinterpret_cast<const char*>(&c.rows[in.firstRow]);
                B basis;
                std::memcpy(&basis,base,sizeof(basis));
                h.rowCounts_breakable_orthoAxisCount[j]=make_uchar4(in.count,in.flags&H::Breakable,in.axisCount,0);
                h.rAWorld_invMass0D0[j]=vec(in.anchorA);
                h.rBWorld_invMass1D1[j]=vec(in.anchorB);
                h.invInertiaScale0[j]=in.scales.x;
                h.invInertiaScale1[j]=in.scales.y;
                h.linBreakImpulse[j]=in.scales.z;
                h.angBreakImpulse[j]=in.scales.w;
                h.writeBackOffset[j]=index;
                for(unsigned k=0;k<3;k++)
                {
                    h.angOrthoAxis0_recipResponseW[k][j]=vec(basis.a[k]);
                    h.angOrthoAxis1_ErrorW[k][j]=vec(basis.b[k]);
                }
                if(rows.size()<batch.startConstraintIndex+in.count) rows.resize(batch.startConstraintIndex+in.count);
                for(unsigned k=0;k<in.count;k++)
                {
                    auto& dst=rows[batch.startConstraintIndex+k];
                    R r;
                    std::memcpy(&r,base+sizeof(B)+k*sizeof(R),sizeof(r));
                    dst.lin0XYZ_initBiasOrCoeff0[j]=vec(r.linearA);
                    dst.lin1XYZ_biasScaleOrCoeff1[j]=vec(r.linearB);
                    dst.ang0XYZ_velMultiplierOrCoeff2[j]=vec(r.angularA);
                    dst.ang1XYZ_velTargetOrCoeff3[j]=vec(r.angularB);
                    dst.minImpulse[j]=r.lower;
                    dst.maxImpulse[j]=r.upper;
                    dst.maxBias[j]=r.maxBias;
                    dst.angularErrorScale[j]=r.angularErrorScale;
                    dst.flags[j]=r.flags;
                    dst.appliedForce[j]=r.impulse;
                }
            }
        }
        core.constraintWriteBack=upload(reports.data(),reports.size());
        data.blockJointConstraintHeaders=upload(heads.data(),heads.size());
        data.blockJointConstraintRowsCon=upload(rows.data(),rows.size());
    }

    void generate(regression::ContactCase& c,const std::vector<PxgBlockConstraintBatch>& batches,
                  PxgSolverCoreDesc& core,IterativeSolveDataTGS& data,Shared* shared,FILE* file)
    {
        const unsigned n=c.jointBatches;
        std::vector<PxgBlockConstraint1DData> inputs(n);
        std::vector<PxgBlockConstraint1DVelocities> velocity(n*H::MaxRows);
        std::vector<PxgBlockConstraint1DParameters> params(n*H::MaxRows);
        std::vector<PxgSolverConstraintManagerConstants> constants(n*32);
        std::vector<unsigned> order(n),ids(n*32);
        for(unsigned i=0;i<n;i++)
        {
            order[i]=c.jointFirst+i;
            for(unsigned j=0;j<batches[c.jointFirst+i].mDescStride;j++)
            {
                const unsigned lane=32*i+j;
                H h;
                std::memcpy(&h,&c.patches[c.jointFirst*32+lane],sizeof(h));
                const auto& job=c.jointInputs[h.broken];
                ids[lane]=h.broken;
                constants[h.broken].mConstraintWriteBackIndex=lane;
                inputs[i].mNumRows[j]=job.count;
                inputs[i].mFlags[j]=job.flags;
                inputs[i].mInvMassScale[j].lin0X_ang0Y_lin1Z_ang1W=vec(job.scales);
                inputs[i].mRAWorld_linBreakForce[j]=vec(job.anchorA);
                inputs[i].mRBWorld_AngBreakForce[j]=vec(job.anchorB);
                for(unsigned k=0;k<job.count;k++)
                {
                    const auto& row=c.jointSource[job.first+k];
                    auto& v=velocity[i*H::MaxRows+k];
                    auto& p=params[i*H::MaxRows+k];
                    std::memcpy(&v.linear0XYZ_geometricErrorW[j],&row.linear0,16);
                    std::memcpy(&v.angular0XYZ_velocityTargetW[j],&row.angular0,16);
                    std::memcpy(&v.linear1XYZ_minImpulseW[j],&row.linear1,16);
                    std::memcpy(&v.angular1XYZ_maxImpulseW[j],&row.angular1,16);
                    p.flags[j]=row.flags;
                    p.solveHint[j]=row.solveHint;
                    p.mods.spring.stiffness[j]=row.mods.spring.stiffness;
                    p.mods.spring.damping[j]=row.mods.spring.damping;
                }
            }
        }
        PxgConstraintPrepareDesc desc={};
        desc.jointConstraintBatchIndices=upload(order.data(),n);
        if(c.ends.empty() || c.jointFirst) desc.numStatic1dConstraintBatches=n;
        else desc.num1dConstraintBatches=n;
        desc.constraintUniqueIndices=upload(ids.data(),ids.size());
        desc.solverConstantData=upload(constants.data(),constants.size());
        desc.blockJointPrepPool=upload(inputs.data(),n);
        desc.blockJointPrepPool0=upload(velocity.data(),velocity.size());
        desc.blockJointPrepPool1=upload(params.data(),params.size());
        desc.solverBodyDataPool=core.solverBodyDataPool;
        desc.solverBodyTxIDataPool=core.solverBodyTxIDataPool;
        desc.biasCoefficients.joint=c.jointBias;
        auto* device=upload(&desc);
        jointConstraintBlockPrepareParallelLaunchTGS<<<(n+1)/2,64>>>(device,shared);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(heads.data(),data.blockJointConstraintHeaders,heads.size()*sizeof(heads[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(rows.data(),data.blockJointConstraintRowsCon,rows.size()*sizeof(rows[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaFree(device));
        CUDA_CALL(cudaFree(desc.jointConstraintBatchIndices));
        CUDA_CALL(cudaFree(desc.constraintUniqueIndices));
        CUDA_CALL(cudaFree(desc.solverConstantData));
        CUDA_CALL(cudaFree(desc.blockJointPrepPool));
        CUDA_CALL(cudaFree(desc.blockJointPrepPool0));
        CUDA_CALL(cudaFree(desc.blockJointPrepPool1));
        for(unsigned i=0;i<n;i++)
        for(unsigned j=0;j<batches[c.jointFirst+i].mDescStride;j++)
        {
            auto unpack=[](float4 v) { return regression::Vec{v.x,v.y,v.z,v.w}; };
            const auto& h=heads[i];
            const auto meta=h.rowCounts_breakable_orthoAxisCount[j];
            H out;
            std::memcpy(&out,&c.patches[32*(c.jointFirst+i)+j],sizeof(out));
            if(meta.x!=out.count || h.writeBackOffset[j]!=32*i+j) std::exit(5);
            out.flags=H::Joint|unsigned(meta.y);
            out.broken=0;
            out.axisCount=meta.z;
            out.anchorA=unpack(h.rAWorld_invMass0D0[j]);
            out.anchorB=unpack(h.rBWorld_invMass1D1[j]);
            out.scales={h.invInertiaScale0[j],h.invInertiaScale1[j],h.linBreakImpulse[j],h.angBreakImpulse[j]};
            std::memcpy(&c.patches[32*(c.jointFirst+i)+j],&out,sizeof(out));
            auto* address=reinterpret_cast<char*>(&c.rows[out.firstRow]);
            B basis={};
            for(unsigned k=0;k<3;k++)
            {
                basis.a[k]=unpack(h.angOrthoAxis0_recipResponseW[k][j]);
                basis.b[k]=unpack(h.angOrthoAxis1_ErrorW[k][j]);
            }
            std::memcpy(address,&basis,sizeof(basis));
            for(unsigned k=0;k<out.count;k++)
            {
                const auto& v=rows[batches[c.jointFirst+i].startConstraintIndex+k];
                R r={};
                r.linearA=unpack(v.lin0XYZ_initBiasOrCoeff0[j]);
                r.linearB=unpack(v.lin1XYZ_biasScaleOrCoeff1[j]);
                r.angularA=unpack(v.ang0XYZ_velMultiplierOrCoeff2[j]);
                r.angularB=unpack(v.ang1XYZ_velTargetOrCoeff3[j]);
                r.lower=v.minImpulse[j];
                r.upper=v.maxImpulse[j];
                r.maxBias=v.maxBias[j];
                r.angularErrorScale=v.angularErrorScale[j];
                r.flags=v.flags[j];
                r.impulse=v.appliedForce[j];
                std::memcpy(address+sizeof(B)+k*sizeof(R),&r,sizeof(r));
            }
        }
        if(!file) return; // Static mixed batches are repacked to body order by CudaStatic.
        auto bytes=c.pack();
        if(std::fwrite(bytes.data(),1,bytes.size(),file)!=bytes.size()) std::exit(5);
    }

    void read(regression::ContactCase& c,const std::vector<PxgBlockConstraintBatch>& batches,
              PxgSolverCoreDesc& core,IterativeSolveDataTGS& data)
    {
        if(!c.jointBatches) return;
        CUDA_CALL(cudaMemcpy(rows.data(),data.blockJointConstraintRowsCon,rows.size()*sizeof(rows[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(reports.data(),core.constraintWriteBack,reports.size()*sizeof(reports[0]),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<c.jointBatches;i++)
        for(unsigned j=0;j<batches[c.jointFirst+i].mDescStride;j++)
        {
            const unsigned index=32*i+j;
            H out;
            std::memcpy(&out,&c.patches[c.jointFirst*32+index],sizeof(out));
            const auto& result=reports[index];
            std::memcpy(&out.linearImpulse,&result.linearImpulse_broken,16);
            std::memcpy(&out.angularImpulse,&result.angularImpulse,16);
            unsigned bits;
            std::memcpy(&bits,&out.linearImpulse.w,4);
            out.broken=bits>>31;
            out.linearImpulse.w=0;
            std::memcpy(&c.patches[c.jointFirst*32+index],&out,sizeof(out));
            auto* base=reinterpret_cast<char*>(&c.rows[out.firstRow]);
            for(unsigned k=0;k<out.count;k++)
            {
                auto* addr=base+sizeof(B)+k*sizeof(R);
                R r;
                std::memcpy(&r,addr,sizeof(r));
                auto& src=rows[batches[c.jointFirst+i].startConstraintIndex+k];
                r.linearA.w=src.lin0XYZ_initBiasOrCoeff0[j].w;
                r.linearB.w=src.lin1XYZ_biasScaleOrCoeff1[j].w;
                r.angularA.w=src.ang0XYZ_velMultiplierOrCoeff2[j].w;
                r.angularB.w=src.ang1XYZ_velTargetOrCoeff3[j].w;
                r.impulse=src.appliedForce[j];
                std::memcpy(addr,&r,sizeof(r));
            }
        }
        CUDA_CALL(cudaFree(data.blockJointConstraintHeaders));
        CUDA_CALL(cudaFree(data.blockJointConstraintRowsCon));
        CUDA_CALL(cudaFree(core.constraintWriteBack));
    }
};
