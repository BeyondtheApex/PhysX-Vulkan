// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxgSolverConstraintBlock1D.h"
#include "PxgConstraintWriteBack.h"
extern "C" __global__ void concludeBlocksTGS(const PxgSolverCoreDesc*,const Shared*,PxU32);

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
            auto& batch=batches[i];
            batch.constraintType=PxgSolverConstraintDesc::eCONSTRAINT_1D;
            batch.startConstraintIndex=unsigned(rows.size());
            auto& h=heads[i];
            for(unsigned j=0;j<batch.mDescStride;j++)
            {
                const unsigned index=i*32+j;
                H in;
                std::memcpy(&in,&c.patches[index],sizeof(in));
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

    void read(regression::ContactCase& c,const std::vector<PxgBlockConstraintBatch>& batches,
              PxgSolverCoreDesc& core,IterativeSolveDataTGS& data)
    {
        if(!c.jointBatches) return;
        CUDA_CALL(cudaMemcpy(rows.data(),data.blockJointConstraintRowsCon,rows.size()*sizeof(rows[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(reports.data(),core.constraintWriteBack,reports.size()*sizeof(reports[0]),cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<c.jointBatches;i++)
        for(unsigned j=0;j<batches[i].mDescStride;j++)
        {
            const unsigned index=32*i+j;
            H out;
            std::memcpy(&out,&c.patches[index],sizeof(out));
            const auto& result=reports[index];
            std::memcpy(&out.linearImpulse,&result.linearImpulse_broken,16);
            std::memcpy(&out.angularImpulse,&result.angularImpulse,16);
            unsigned bits;
            std::memcpy(&bits,&out.linearImpulse.w,4);
            out.broken=bits>>31;
            out.linearImpulse.w=0;
            std::memcpy(&c.patches[index],&out,sizeof(out));
            auto* base=reinterpret_cast<char*>(&c.rows[out.firstRow]);
            for(unsigned k=0;k<out.count;k++)
            {
                auto* addr=base+sizeof(B)+k*sizeof(R);
                R r;
                std::memcpy(&r,addr,sizeof(r));
                auto& src=rows[batches[i].startConstraintIndex+k];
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
