// SPDX-License-Identifier: Apache-2.0
// Included in the CUDA reference driver, inside regression::sdf.
struct DeviceMesh : Field
{
    float4* vertices=nullptr;
    uint4* indices=nullptr;
    void upload(const Gu::TriangleMesh& m)
    {
        if(m.getSDF()) init(m.getSdfDataFast());
        mesh.sdfDims.w=unsigned(m.getPreferSDFProjection());
        mesh.numVerts=m.getNbVertices();
        mesh.numTris=m.getNbTriangles();
        std::vector<float4> v(mesh.numVerts);
        std::vector<uint4> ids(mesh.numTris);
        for(unsigned i=0;i<mesh.numVerts;++i)
        {
            auto& p=m.getVerticesFast()[i];
            v[i]=make_float4(p.x,p.y,p.z,0);
        }
        for(unsigned i=0;i<mesh.numTris;++i)
        {
            auto& t=ids[i];
            Gu::getVertexRefs(i,t.x,t.y,t.z,m.mGRB_triIndices,m.has16BitIndices());
            t.w=m.mGRB_faceRemap[i];
        }
        mesh.trimeshVerts=vertices=copy(v.data(),mesh.numVerts);
        mesh.indices=indices=copy(ids.data(),mesh.numTris);
    }
    ~DeviceMesh()
    {
        if(indices) SDF_CUDA(cudaFree(indices));
        if(vertices) SDF_CUDA(cudaFree(vertices));
    }
};
struct MeshInput
{
    MeshCases::Manager link;
    unsigned first,root;
};
__global__ void meshInputs(const PxgTriangleMesh* table,const MeshCases::Instance* shapes,
                           const MeshInput* batch,vk::SdfFrame* frames,vk::SdfPair* pairs,vk::SdfTriangle* roots)
{
    const auto in=batch[blockIdx.x];
    const auto l=in.link;
    const auto& x=table[l.x];
    const auto& y=table[l.y];
    const bool flip=x.mTexObject && (!y.mTexObject || (!x.sdfDims.w && y.sdfDims.w) ||
                    (x.sdfDims.w==y.sdfDims.w && y.numVerts<x.numVerts));
    const unsigned a=flip ? l.y : l.x,b=flip ? l.x : l.y;
    const auto t=shapes[b].pose.transformInv(shapes[a].pose);
    const bool both=table[a].mTexObject!=0;
    unsigned first=in.root;
    for(unsigned d=0;d<1u+both;++d)
    {
        const unsigned from=d ? b : a,to=d ? a : b;
        const auto& mesh=table[from];
        const auto& scale=shapes[from].scale;
        const auto& target=shapes[to].scale;
        if(!threadIdx.x)
            pairs[in.first+d]={target.scale,shapes[a].margin+shapes[b].margin,target.rotation,t.q,t.p,
                               to,d ? 3u : unsigned(!both),l.id,{first,mesh.numTris}};
        for(unsigned k=threadIdx.x;k<mesh.numTris;k+=blockDim.x)
        {
            auto& r=roots[first+k];
            auto inds=mesh.indices[k];
            if(!d) getTriangleVertices(mesh,scale,t,k,0,r.a,r.b,r.c);
            else
            {
                r.a=vertex2Shape(PxLoad3(mesh.trimeshVerts[inds.x]),scale.scale,scale.rotation);
                r.b=vertex2Shape(PxLoad3(mesh.trimeshVerts[inds.y]),scale.scale,scale.rotation);
                r.c=vertex2Shape(PxLoad3(mesh.trimeshVerts[inds.z]),scale.scale,scale.rotation);
            }
            r.face=inds.w;
            r.sub=0;
            r.pair=in.first+d;
        }
        first+=mesh.numTris;
    }
    if(!threadIdx.x)
        frames[blockIdx.x]={shapes[b].pose.q,shapes[b].pose.p,unsigned(flip),l.id,shapes[l.x].material,
                            shapes[l.y].material,l.seed,{in.first,1u+both},{in.root,first-in.root}};
}
// One real CUDA warp per pair, with the upstream implementation operating
// directly on corners of the cooked BV32 root bounds.
__global__ void classifyMesh(const MeshCases::Probe* input,const PxBounds3* bounds,vk::SdfOverlap* result)
{
    __shared__ __align__(16) char memory[sizeof(schlock::GjkCachedData)];
    __shared__ __align__(16) char out[sizeof(schlock::GjkOutput)];
    __shared__ __align__(16) char data[17*sizeof(PxVec3)];
    auto& cache=*reinterpret_cast<schlock::GjkCachedData*>(memory);
    auto& gjk=*reinterpret_cast<schlock::GjkOutput*>(out);
    PxVec3* corners=reinterpret_cast<PxVec3*>(data);
    unsigned lane=threadIdx.x;
    const auto& job=input[blockIdx.x];
    const auto transform=job.b.pose.transformInv(job.a.pose);
    if(lane==0) cache.size=0;
    if(lane<16)
    {
        const auto& box=bounds[lane<8 ? job.x : job.y];
        const auto& scale=lane<8 ? job.a.scale : job.b.scale;
        PxVec3 p(lane&1 ? box.minimum.x : box.maximum.x,
                 lane&2 ? box.minimum.y : box.maximum.y,
                 lane&4 ? box.minimum.z : box.maximum.z);
        p=vertex2Shape(p,scale.scale,scale.rotation);
        corners[lane]=lane<8 ? transform.transform(p) : p;
    }
    __syncwarp();
    PxVec3 dir=transform.p.magnitudeSquared()>0 ? transform.p.getNormalized() : PxVec3(0,1,0);
    const auto state=squawk::gjk(corners,8,corners+8,8,dir,job.a.margin+job.b.margin,
                                 1.f-0.000225f,gjk,cache);
    if(lane==0) result[blockIdx.x]={unsigned(state),gjk.lowerBound,gjk.upperBound,0};
}
static bool overlapReference(FILE* file,const MeshCases& data,bool empty)
{
    PxBounds3 boxes[MeshCases::objects];
    for(unsigned i=0;i<MeshCases::objects;++i) boxes[i]=data.rootBounds(i);
    auto jobs=data.probes(empty);
    unsigned n=unsigned(jobs.size());
    std::vector<vk::SdfOverlap> out(n);
    auto* input=copy(jobs.data(),n);
    auto* bounds=copy(boxes,MeshCases::objects);
    auto* result=copy(out.data(),n);
    classifyMesh<<<n,32>>>(input,bounds,result);
    SDF_CUDA(cudaGetLastError());
    SDF_CUDA(cudaMemcpy(out.data(),result,sizeof(*result)*n,cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaFree(result));
    SDF_CUDA(cudaFree(bounds));
    SDF_CUDA(cudaFree(input));
    unsigned counts[3]={};
    for(auto& r:out)
    {
        if(r.state>2) return false;
        ++counts[r.state];
    }
    std::printf("CUDA BV32 GJK: %u distant, %u close, %u overlapping\n",counts[0],counts[1],counts[2]);
    return (empty ? counts[0]==n : counts[0] && counts[1] && counts[2]) &&
           std::fwrite(out.data(),sizeof(out[0]),n,file)==n;
}
static bool meshReference(FILE* file)
{
    MeshCases data;
    if(!data.cook()) return false;
    DeviceMesh gpu[MeshCases::objects];
    PxgTriangleMesh table[MeshCases::objects];
    for(unsigned i=0;i<MeshCases::objects;++i)
    {
        gpu[i].upload(*data.mesh[i]);
        table[i]=gpu[i].mesh;
    }
    auto* device=copy(table,MeshCases::objects);
    MeshInput jobs[MeshCases::managers];
    unsigned n=0,k=0;
    for(unsigned i=0;i<MeshCases::managers;++i)
    {
        auto l=data.links[i];
        jobs[i]={l,n,k};
        if(table[l.x].mTexObject) { ++n; k+=table[l.y].numTris; }
        if(table[l.y].mTexObject) { ++n; k+=table[l.x].numTris; }
    }
    auto* batch=copy(jobs,MeshCases::managers);
    const unsigned counts[]={n,k,MeshCases::managers};
    bool ok=true;
    for(unsigned step=0;step<2 && ok;++step)
    {
        data.frame(step);
        auto* shapes=copy(data.shapes,MeshCases::objects);
        std::vector<vk::SdfPair> pairs(n);
        std::vector<vk::SdfTriangle> roots(k);
        vk::SdfFrame frames[MeshCases::managers];
        vk::SdfFrame* f;
        vk::SdfPair* p;
        vk::SdfTriangle* r;
        SDF_CUDA(cudaMalloc(&f,sizeof(frames)));
        SDF_CUDA(cudaMalloc(&p,n*sizeof(*p)));
        SDF_CUDA(cudaMalloc(&r,k*sizeof(*r)));
        meshInputs<<<MeshCases::managers,64>>>(device,shapes,batch,f,p,r);
        SDF_CUDA(cudaGetLastError());
        SDF_CUDA(cudaMemcpy(frames,f,sizeof(frames),cudaMemcpyDeviceToHost));
        SDF_CUDA(cudaMemcpy(pairs.data(),p,n*sizeof(*p),cudaMemcpyDeviceToHost));
        SDF_CUDA(cudaMemcpy(roots.data(),r,k*sizeof(*r),cudaMemcpyDeviceToHost));
        ok=std::fwrite(counts,sizeof(counts),1,file)==1 && std::fwrite(pairs.data(),sizeof(*p),n,file)==n &&
           std::fwrite(frames,sizeof(frames),1,file)==1 && std::fwrite(roots.data(),sizeof(*r),k,file)==k &&
           recordTree(file,{},p,roots,8+step,device,frames);
        SDF_CUDA(cudaFree(shapes));
        SDF_CUDA(cudaFree(f));
        SDF_CUDA(cudaFree(p));
        SDF_CUDA(cudaFree(r));
    }
    SDF_CUDA(cudaFree(batch));
    SDF_CUDA(cudaFree(device));
    return ok && overlapReference(file,data,false) && overlapReference(file,data,true);
}
