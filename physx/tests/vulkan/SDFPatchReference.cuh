// SPDX-License-Identifier: Apache-2.0
// The tested device helpers and Patch layout come from the pinned
// convexMeshMidphase.cu translation unit.
#pragma nv_diagnostic push
#pragma nv_diag_suppress 20054
__global__ __launch_bounds__(1024,1) void reduceReference(const vk::SdfHit* hits,const unsigned* indices,
    const uint2* batches,unsigned* counts,PatchReference* result,float bias)
{
    __shared__ Patch patches[MAX_MESH_MESH_PATCHES2];
    __shared__ PxVec4 points[33*MESH_MESH_CONTACT_LIMIT];
    __shared__ unsigned counters[32];
    __shared__ float minSep[32];
    __shared__ bool keep;
    const unsigned lane=threadIdx.x,manager=blockIdx.x;
    uint2 range=batches[manager];
    if(!lane) keep=false;
    unsigned count=0;
    __syncthreads();
    for(unsigned batch=range.x;batch<range.y;++batch)
    {
        unsigned index=indices[1024*batch+lane];
        Contact c;
        if(index!=PX_MAX_U32)
        {
            const auto& hit=hits[index].contact;
            c.pos=hit.point;
            c.separation=hit.separation;
            c.normal=hit.normal;
            c.candidateContact=true;
        }
        int left=threadBlockCountAndBroadcast(c.candidateContact,counters);
        __syncthreads();
        for(unsigned p=0;p<count && left>0;++p)
            tryToAssignContactToExistingPatch(patches,p,c,keep,bias,counters,minSep,left,points);
        createNewPatches(patches,c,keep,bias,counters,left,points,minSep,count);
        __syncthreads();
    }
    if(!lane) counts[manager]=count;
    if(lane<count)
    {
        const Patch& p=patches[lane];
        auto& dst=result[manager*128+lane];
        dst.normal=PxVec4(p.Normal,p.Deepest);
        dst.count=p.PointCount;
        for(unsigned i=0;i<p.PointCount;++i) dst.points[i]=p.KeepPoints[i];
    }
}
#pragma nv_diagnostic pop

static bool patchReference(FILE* file,const vk::SdfFrame* frames,unsigned n,
                           const std::vector<vk::SdfHit>& hits,float bias)
{
    std::vector<unsigned> slots,counts(n);
    std::vector<uint2> batches(n);
    std::vector<PatchReference> result(128*n);
    for(unsigned i=0;i<n;++i)
    {
        const auto& dirs=frames[i].directions;
        auto& range=batches[i];
        range.x=unsigned(slots.size()/1024);
        unsigned prevPair=PX_MAX_U32,prevDepth=0,prevGroup=0;
        for(unsigned k=0;k<hits.size();++k)
        {
            const auto& hit=hits[k];
            if(hit.pair-dirs.first>=dirs.count) continue;
            const unsigned depth=hit.sub>>26,group=hit.ordinal()/1024;
            if(hit.pair!=prevPair || depth!=prevDepth || group!=prevGroup)
            {
                slots.resize(slots.size()+1024,PX_MAX_U32);
                prevPair=hit.pair;
                prevDepth=depth;
                prevGroup=group;
            }
            auto& index=slots[slots.size()-1024+hit.ordinal()%1024];
            if(index!=PX_MAX_U32) return false;
            index=k;
        }
        range.y=unsigned(slots.size()/1024);
    }
    auto* input=copy(hits.data(),unsigned(hits.size()));
    auto* ids=copy(slots.data(),unsigned(slots.size()));
    auto* ranges=copy(batches.data(),n);
    auto* lengths=copy(counts.data(),n);
    PatchReference* output;
    SDF_CUDA(cudaMalloc(&output,sizeof(*output)*result.size()));
    SDF_CUDA(cudaMemset(output,0,sizeof(*output)*result.size()));
    reduceReference<<<n,1024>>>(input,ids,ranges,lengths,output,bias);
    SDF_CUDA(cudaGetLastError());
    SDF_CUDA(cudaMemcpy(counts.data(),lengths,n*sizeof(*lengths),cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaMemcpy(result.data(),output,sizeof(*output)*result.size(),cudaMemcpyDeviceToHost));
    bool ok=true;

    SDF_CUDA(cudaFree(ranges));
    SDF_CUDA(cudaFree(ids));
    SDF_CUDA(cudaFree(input));
    unsigned total=0,points=0;
    for(unsigned i=0;i<n;++i)
    {
        if(counts[i]>128 || std::fwrite(&counts[i],sizeof(unsigned),1,file)!=1 ||
           std::fwrite(result.data()+128*i,sizeof(*output),counts[i],file)!=counts[i]) { ok=false; break; }
        total+=counts[i];
        for(unsigned j=0;j<counts[i];++j) points+=result[i*128+j].count;
    }
    std::printf("CUDA SDF patches: %u managers, %zu hits, %u patches, %u retained points\n",n,hits.size(),total,points);
    ok=ok && contactReference(file,frames,n,output,lengths);
    SDF_CUDA(cudaFree(output));
    SDF_CUDA(cudaFree(lengths));
    return ok;
}
