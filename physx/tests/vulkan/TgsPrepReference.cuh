// SPDX-License-Identifier: Apache-2.0
#pragma once
// The upstream CUDA objects prepare all solver rows, perform the iterations
// and write back contact reports. The driver only converts storage layouts.
extern "C" __global__ void contactConstraintBlockPrepareParallelLaunchTGS(PxgConstraintPrepareDesc*,Shared*);
extern "C" __global__ void writebackBlocksTGS(PxgSolverCoreDesc*,const Shared*,PxU32);

static regression::Vec unpack(float4 v) { return {v.x,v.y,v.z,v.w}; }

struct CudaPrep
{
    PxgConstraintPrepareDesc desc={};
    PxgConstraintPrepareDesc* device=nullptr;
    void setup(regression::PrepCase& c,UpstreamContacts& solver,PxgSolverCoreDesc& core,Shared& shared)
    {
        static_assert(sizeof(PxgFrictionPatchGPU)==52,"report layout");
        const unsigned count=unsigned(solver.batches.size());
        const unsigned previous=c.previousCount/32;
        std::vector<PxgBlockFrictionPatch> old(previous),current(count);
        std::vector<PxgBlockFrictionAnchorPatch> anchors(previous),fresh(count);
        std::vector<PxgBlockFrictionIndex> indices(count*64),next(count*32);
        std::vector<PxgBlockWorkUnit> units(count);
        std::vector<PxgBlockContactData> inputs(count);
        std::vector<PxgBlockContactPoint> points(solver.normals.size());
        std::vector<PxU32> ids;
        std::vector<PxAlignedTransform> poses(c.frames.size());
        for(unsigned i=0;i<c.frames.size();++i)
        {
            const auto& f=c.frames[i];
            poses[i]=PxAlignedTransform(vec(f.position),PxAlignedQuat(vec(f.rotation)));
        }
        for(unsigned i=0;i<c.previousCount;++i)
        {
            const auto& f=c.cache[i];
            auto& patch=old[i/32];
            auto& local=anchors[i/32];
            unsigned j=i%32;
            patch.anchorCount[j]=f.count;
            patch.broken[j]=f.broken;
            patch.body0Normal[j]=vec(f.normalA);
            patch.body1Normal[j]=vec(f.normalB);
            for(unsigned k=0;k<2;++k)
            {
                local.body0Anchors[k][j]=vec(f.localA[k]);
                local.body1Anchors[k][j]=vec(f.localB[k]);
            }
        }
        for(unsigned i=0;i<count;++i)
        {
            if(c.jointBatch(i)) continue;
            ids.push_back(i);
            auto& u=units[i];
            auto& input=inputs[i];
            const auto& b=solver.batches[i];
            for(unsigned j=0;j<b.mDescStride;++j)
            {
                unsigned edge=i*32+j;
                const auto& m=c.manifolds[edge];
                u.mEdgeIndex[j]=edge;
                u.mPatchIndex[j]=0;
                u.mFrictionPatchIndex[j]=m.patchIndex;
                u.mWriteback[j]=m.writeback;
                u.mTorsionalFrictionData[j]=make_float2(m.torsionRadius,m.minRadius);
                input.normal_restitutionW[j]=vec(m.normalRestitution);
                input.damping[j]=m.material.w;
                input.mInvMassScale[j].lin0X_ang0Y_lin1Z_ang1W=vec(m.scales);
                auto& mat=input.contactData[j];
                mat.restDistance=m.material.x;
                mat.staticFriction=m.material.y;
                mat.dynamicFriction=m.material.z;
                mat.mNumContacts=PxU8(m.count);
                mat.mSolverFlags=PxU8(m.flags);
                mat.prevFrictionPatchCount=PxU8(m.previousCount);
                for(unsigned k=0;k<m.previousCount;++k)
                    indices[edge+count*32*k].mPatchIndex_threadIdxLow=c.indices[m.firstPrevious+k];
                for(unsigned k=0;k<m.count;++k)
                {
                    auto& pt=points[b.blockContactIndex+k];
                    const auto& src=c.points[m.firstPoint+k];
                    pt.point_separationW[j]=vec(src.positionSeparation);
                    pt.targetVel_maxImpulseW[j]=vec(src.targetImpulse);
                }
            }
        }
        desc.contactConstraintBatchIndices=upload(ids.data(),ids.size());
        desc.solverBodyDataPool=core.solverBodyDataPool;
        desc.solverBodyTxIDataPool=core.solverBodyTxIDataPool;
        desc.blockWorkUnit=upload(units.data(),count);
        desc.blockCurrentFrictionIndices=upload(next.data(),next.size());
        desc.blockContactCurrentPrepPool=upload(inputs.data(),count);
        desc.blockContactPoints=upload(points.data(),points.size());
        desc.blockCurrentAnchorPatches=upload(fresh.data(),count);
        desc.body2WorldPool=core.outBody2World ? core.outBody2World : upload(poses.data(),poses.size());
        desc.numContactBatches=core.numBatches;
        desc.numStaticContactBatches=unsigned(ids.size())-core.numBatches;
        desc.totalCurrentEdges=desc.totalPreviousEdges=count*32;
        desc.bounceThresholdF32=c.bounce;
        desc.frictionOffsetThreshold=c.offset;
        desc.correlationDistance=c.correlation;
        desc.biasCoefficients.rigidContact=c.bias;
        shared.blockCurrentFrictionPatches=upload(current.data(),count);
        if(previous)
        {
            desc.blockPreviousFrictionIndices=upload(indices.data(),indices.size());
            desc.blockPreviousAnchorPatches=upload(anchors.data(),previous);
            shared.blockPreviousFrictionPatches=upload(old.data(),previous);
        }
        shared.dt=1.f/c.invDt;
        shared.stepInvDtF32=c.invDt*float(c.positions);
        core.forceBuffer=upload(c.report.data(),c.points.size());
        core.frictionPatches=reinterpret_cast<PxFrictionPatch*>(upload(c.report.data()+c.points.size(),c.report.size()-c.points.size()));
        device=upload(&desc);
    }

    void read(regression::PrepCase& c,UpstreamContacts& solver,PxgSolverCoreDesc& core,Shared& shared)
    {
        const size_t count=solver.batches.size();
        std::vector<PxgBlockFrictionPatch> current(count);
        std::vector<PxgBlockFrictionAnchorPatch> local(count);
        CUDA_CALL(cudaMemcpy(current.data(),shared.blockCurrentFrictionPatches,count*sizeof(current[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(local.data(),desc.blockCurrentAnchorPatches,count*sizeof(local[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(c.report.data(),core.forceBuffer,c.points.size()*4,cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(c.report.data()+c.points.size(),core.frictionPatches,(c.report.size()-c.points.size())*4,cudaMemcpyDeviceToHost));
        for(unsigned i=0;i<count;++i)
        {
            if(c.jointBatch(i)) continue;
            const auto& b=solver.batches[i];
            const auto& h=solver.headers[i];
            const auto& f=solver.friction[i];
            for(unsigned j=0;j<b.mDescStride;++j)
            {
                const auto& patch=current[i];
                auto& cache=c.cache[c.previousCount+32*i+j];
                cache.count=patch.anchorCount[j];
                cache.broken=patch.broken[j];
                cache.patchIndex=patch.patchIndex[j];
                cache.writeback=h.forceWritebackOffset[j];
                cache.normalA=unpack(patch.body0Normal[j]);
                cache.normalB=unpack(patch.body1Normal[j]);
                cache.id0=h.numNormalConstr[j] ? patch.contactID[0][j] : 255;
                cache.id1=h.numNormalConstr[j] ? patch.contactID[1][j] : 255;
                for(unsigned k=0;k<2;++k)
                {
                    cache.localA[k]=unpack(local[i].body0Anchors[k][j]);
                    cache.localB[k]=unpack(local[i].body1Anchors[k][j]);
                    cache.world[k]=unpack(patch.anchorPoints[k][j]);
                }
                auto& out=c.patches[32*i+j];
                out.normalCount=h.numNormalConstr[j];
                out.frictionCount=f.numFrictionConstr[j];
                out.mass=unpack(h.invMass0_1_angDom0_1[j]);
                out.normal=unpack(h.normal_staticFriction[j]);
                out.tangent0=unpack(f.frictionNormals[0][j]);
                out.tangent1=unpack(f.frictionNormals[1][j]);
                out.tangent0.w=f.dynamicFriction[j];
                out.tangent1.w=f.torsionalFrictionScale[j];
                out.bias={h.maxPenBias[j],h.restitutionXdt[j],h.biasCoefficient[j],f.biasCoefficient[j]};
                for(unsigned k=0;k<out.normalCount;++k)
                {
                    auto& r=c.rows[out.firstRow+k];
                    const auto& row=solver.normals[b.startConstraintIndex+k];
                    r.ra=unpack(row.raXn_extraCoeff[j]);
                    r.rb=unpack(row.rbXn_targetVelW[j]);
                    r.responseA=row.resp0[j];
                    r.responseB=row.resp1[j];
                    r.separation=row.separation[j];
                    r.maxImpulse=row.maxImpulse[j];
                    r.bias=row.biasCoefficient[j];
                }
                for(unsigned k=0;k<out.frictionCount;++k)
                {
                    auto& r=c.rows[out.firstRow+out.normalCount+k];
                    const auto& row=solver.tangents[b.startFrictionIndex+k];
                    r.ra=unpack(row.raXn_error[j]);
                    r.rb=unpack(row.rbXn_targetVelW[j]);
                    r.responseA=row.resp0[j];
                    r.responseB=row.resp1[j];
                }
            }
        }
        CUDA_CALL(cudaFree(device));
        CUDA_CALL(cudaFree(desc.contactConstraintBatchIndices));
        CUDA_CALL(cudaFree(desc.blockWorkUnit));
        CUDA_CALL(cudaFree(desc.blockCurrentFrictionIndices));
        CUDA_CALL(cudaFree(desc.blockContactCurrentPrepPool));
        CUDA_CALL(cudaFree(desc.blockContactPoints));
        CUDA_CALL(cudaFree(desc.blockCurrentAnchorPatches));
        if(!core.outBody2World) CUDA_CALL(cudaFree(desc.body2WorldPool));
        CUDA_CALL(cudaFree(shared.blockCurrentFrictionPatches));
        CUDA_CALL(cudaFree(desc.blockPreviousFrictionIndices));
        CUDA_CALL(cudaFree(desc.blockPreviousAnchorPatches));
        CUDA_CALL(cudaFree(shared.blockPreviousFrictionPatches));
        CUDA_CALL(cudaFree(core.forceBuffer));
        CUDA_CALL(cudaFree(core.frictionPatches));
    }
};
