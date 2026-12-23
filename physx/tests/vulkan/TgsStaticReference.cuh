// SPDX-License-Identifier: Apache-2.0
#pragma once

extern "C" __global__ void solveStaticBlockTGS(PxgSolverCoreDesc*,const Shared*,PxU32,PxU32,PxU32,PxReal,PxReal);
extern "C" __global__ void propagateStaticSolverBodyVelocitiesTGS(const PxgSolverCoreDesc*,const Shared*,PxU32,PxU32,PxU32);

// Only convert layouts. All impulses and per-slab outputs come from the
// actual solveStaticBlockTGS and propagateStaticSolverBodyVelocitiesTGS.
struct CudaStatic
{
    unsigned width=0,slabs=0;
    std::vector<unsigned> starts,jointStarts,masks,source;
    unsigned dynamic=0;
    void pack(regression::PrepCase& c)
    {
        if(!c.staticWidth) return;
        dynamic=c.p.averageBase/192;
        width=c.staticWidth;
        if(c.staticJointCounts.empty()) c.staticJointCounts.resize(c.p.bodies);
        starts.resize(c.p.bodies);
        jointStarts.resize(c.p.bodies);
        std::vector<unsigned> cursor(c.p.bodies);
        unsigned index=dynamic*32;
        for(unsigned i=0;i<c.p.bodies;++i)
        {
            cursor[i]=index;
            index+=c.staticCounts[i]+c.staticJointCounts[i];
        }
        source.resize(index);
        for(unsigned i=0;i<dynamic*32;++i) source[i]=i;
        auto packList=[&](const std::vector<unsigned>& counts,std::vector<unsigned>& offsets)
        {
            for(unsigned base=0;base<c.p.bodies;base+=32)
            {
                const unsigned end=std::min(base+32,c.p.bodies);
                unsigned count=0;
                for(unsigned i=base;i<end;++i)
                {
                    offsets[i]=dynamic+unsigned(masks.size());
                    count=std::max(count,counts[i]);
                }
                slabs=std::max(slabs,(count+width-1)/width);
                for(unsigned j=0;j<count;++j)
                {
                    unsigned mask=0,lane=0;
                    for(unsigned i=base;i<end;++i) if(j<counts[i])
                    {
                        mask|=1u<<(i-base);
                        source[cursor[i]+j]=(dynamic+unsigned(masks.size()))*32+lane++;
                    }
                    masks.push_back(mask);
                }
            }
        };
        packList(c.staticJointCounts,jointStarts);
        c.jointFirst=dynamic;
        c.jointBatches=unsigned(masks.size());
        for(unsigned i=0;i<c.p.bodies;++i) cursor[i]+=c.staticJointCounts[i];
        packList(c.staticCounts,starts);
        auto oldPatches=c.patches;
        auto oldManifolds=c.manifolds;
        const size_t lanes=(dynamic+masks.size())*32;
        c.patches.assign(lanes,{});
        c.manifolds.assign(lanes,{});
        for(auto& h:c.patches) h.bodyA=0xffffffffu;
        for(unsigned i=0;i<source.size();++i)
        {
            c.patches[source[i]]=oldPatches[i];
            c.manifolds[source[i]]=oldManifolds[i];
        }
        c.cache.resize(c.previousCount+lanes);
    }
    void setup(const regression::PrepCase& c,PxgSolverCoreDesc& core,Shared& shared)
    {
        if(!width) return;
        const unsigned n=c.p.bodies;
        core.mRigidStaticContactCounts=upload(c.staticCounts.data(),n);
        core.mRigidStaticContactStartIndices=upload(starts.data(),n);
        core.mRigidStaticJointCounts=upload(c.staticJointCounts.data(),n);
        core.mRigidStaticJointStartIndices=upload(jointStarts.data(),n);
        CUDA_CALL(cudaMalloc(&shared.iterativeData.tempStaticBodyOutputs,size_t(slabs)*(n+c.p.start)*2*sizeof(float4)));
    }
    void solve(const regression::ContactCase& c,PxgSolverCoreDesc* core,Shared* shared,unsigned step)
    {
        if(!width) return;
        float elapsed=0;
        for(unsigned i=0;i<step && i<c.positions;++i) elapsed+=c.accelerationStep.w;
        const unsigned grid=((c.p.bodies+63)/64)*slabs;
        solveStaticBlockTGS<<<grid,64>>>(core,shared,0,slabs,width,elapsed,step>=c.positions ? 0.f : -PX_MAX_F32);
        CUDA_CALL(cudaGetLastError());
        propagateStaticSolverBodyVelocitiesTGS<<<grid,64>>>(core,shared,0,slabs,width);
        CUDA_CALL(cudaGetLastError());
    }
    void unpack(regression::PrepCase& c,PxgSolverCoreDesc& core,Shared& shared)
    {
        if(!width) return;
        const auto patches=c.patches;
        const auto cache=c.cache;
        for(unsigned i=dynamic*32;i<source.size();++i)
        {
            c.patches[i]=patches[source[i]];
            c.cache[c.previousCount+i]=cache[c.previousCount+source[i]];
        }
        c.patches.resize(source.size());
        c.cache.resize(c.previousCount+source.size());
        CUDA_CALL(cudaFree(core.mRigidStaticContactCounts));
        CUDA_CALL(cudaFree(core.mRigidStaticContactStartIndices));
        CUDA_CALL(cudaFree(core.mRigidStaticJointCounts));
        CUDA_CALL(cudaFree(core.mRigidStaticJointStartIndices));
        CUDA_CALL(cudaFree(shared.iterativeData.tempStaticBodyOutputs));
    }
};
