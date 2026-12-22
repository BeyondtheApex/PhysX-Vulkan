// SPDX-License-Identifier: Apache-2.0
#pragma once

// Run the pinned device function used by constraintBlockPrePrepLaunch.
// Its inputs are circular links, not the candidate's scatter or routing tables.
__global__ void remap(const regression::PrepCase::Link* links,unsigned count,const unsigned* starts,
                      const unsigned* joints,PxgSolverReferences* refs,unsigned* out,
                      regression::Parameters p,unsigned width)
{
    const unsigned i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>=count) return;
    const auto link=links[i];
    PartitionIndexData next={};
    next.mPartitionIndex=PxU16(link.successor);
    next.mPartitionEntryIndex=link.entry;
    next.mCType=PxgEdgeType::eCONTACT_MANAGER;
    out[i]=computeRemapIndexRigidBody(link.second!=0,starts,nullptr,joints,nullptr,next,refs,
        link.current,width,p.bodies,link.body,p.start,p.averageBase/192,0,3,p.slabs,p.outputBase);
}

static void checkRouting(const regression::PrepCase& c,PxgSolverReferences* refs)
{
    auto* links=upload(c.links.data(),c.links.size());
    auto* starts=upload(c.starts.data(),c.starts.size());
    std::vector<unsigned> zero(c.starts.size()),dst(c.links.size()),heads(c.refs.size());
    auto* joints=upload(zero.data(),zero.size());
    auto* out=upload(dst.data(),dst.size());
    CUDA_CALL(cudaMemset(refs,0xff,heads.size()*4));
    remap<<<unsigned((dst.size()+127)/128),128>>>(links,unsigned(dst.size()),starts,joints,refs,out,c.p,unsigned(c.ends.size()));
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(dst.data(),out,dst.size()*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(heads.data(),refs,heads.size()*4,cudaMemcpyDeviceToHost));
    if(heads!=c.refs)
    {
        std::fprintf(stderr,"CUDA remap scatter table mismatch\n");
        std::exit(6);
    }
    for(size_t i=0;i<c.links.size();++i)
    {
        unsigned j=c.links[i].endpoint;
        const auto& h=c.patches[j/2];
        if(dst[i]!=(j%2 ? h.outB : h.outA))
        {
            std::fprintf(stderr,"CUDA remap mismatch on endpoint %u\n",j);
            std::exit(6);
        }
    }
    CUDA_CALL(cudaFree(links));
    CUDA_CALL(cudaFree(starts));
    CUDA_CALL(cudaFree(joints));
    CUDA_CALL(cudaFree(out));
}
