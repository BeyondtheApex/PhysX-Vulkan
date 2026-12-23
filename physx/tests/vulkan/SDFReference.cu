// SPDX-License-Identifier: Apache-2.0
// Compile the pinned device routines with the SDK's fast math settings.
// Include the actual mesh kernel to call its device-only patch reducers.
// Keep the SDK object linked separately for the existing midphase oracle.
#define reduceContactsSingleWarp sdfReduceContactsSingleWarp
#define doTriangleTriangleCollision sdfDoTriangleTriangleCollision
#define initNarrowphaseKernels4 sdfInitKernels
#define midphaseGeneratePairs sdfMidphaseGeneratePairs
#define evaluatePointDistancesSDFBatch sdfEvaluatePointDistances
#define triangleTriangleCollision sdfTriangleTriangleCollision
#define triangleTriangleOverlaps sdfTriangleTriangleOverlaps
#include "convexMeshMidphase.cu"
#undef triangleTriangleOverlaps
#undef triangleTriangleCollision
#undef evaluatePointDistancesSDFBatch
#undef midphaseGeneratePairs
#undef initNarrowphaseKernels4
#undef doTriangleTriangleCollision
#undef reduceContactsSingleWarp
#include "SDFPatchCases.h"
#include "SDFContactCases.h"
#include <cstring>
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <cstdio>
#include <cstdlib>

namespace regression { namespace sdf {
#define SDF_CUDA(call) do { auto rc=(call); if(rc!=cudaSuccess) { \
    std::fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(rc)); std::exit(8); } } while(0)
__global__ void evaluate(PxgTriangleMesh mesh,const vk::SdfTriangle* jobs,const vk::SdfPair* pairs,vk::SdfCandidate* out,unsigned n,
                         const PxgTriangleMesh* table)
{
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    vk::SdfTriangle t=jobs[i];
    const auto& p=pairs[t.pair];
    auto& r=out[i];
    SparseSDFTexture s;
    s.initialize(table ? table[p.slot] : mesh);
    if(p.mode==vk::SdfPair::eREVERSE_LOCAL)
    {
        auto inverse=PxTransform(p.offset,p.toB).getInverse();
        t.a=inverse.transform(t.a);
        t.b=inverse.transform(t.b);
        t.c=inverse.transform(t.c);
    }
    if(t.sub) Gu::getSubTriangleEncoded(t.a,t.b,t.c,t.sub);
    const float scale=PxMin(p.scale.x,PxMin(p.scale.y,p.scale.z));
    const float tolerance=p.distance/scale;
    const PxVec3 center=(t.a+t.b+t.c)*(1.f/3.f);
    const float radius=PxSqrt(PxMax((t.a-center).magnitudeSquared(),PxMax((t.b-center).magnitudeSquared(),
                               (t.c-center).magnitudeSquared())))/scale;
    if(!(PxSdfDistance(s,shape2Vertex(center,p.scale,p.rotation))<radius+tolerance)) return;
    r.flags=vk::SdfCandidate::eNEAR;
    if(p.mode==vk::SdfPair::eREVERSE_LOCAL)
    {
        PxTransform frame(p.offset,p.toB);
        t.a=frame.transformInv(jobs[i].a);
        t.b=frame.transformInv(jobs[i].b);
        t.c=frame.transformInv(jobs[i].c);
    }
    const PxVec3 a=shape2Vertex(t.a,p.scale,p.rotation);
    const PxVec3 b=shape2Vertex(t.b,p.scale,p.rotation);
    const PxVec3 c=shape2Vertex(t.c,p.scale,p.rotation);
    if(p.mode==1 && (t.sub>>26)<8 && triangleRadiusSquared(a,b,c)*256.f>sdfRadiusSquared(s))
        r.flags|=vk::SdfCandidate::eREFINE;
    PxVec3 dir,point;
    float sep=doTriangleSDFCollision(s,a,b,c,point,dir,tolerance);
    if(!(sep<tolerance)) return;
    // The displacement used by the CUDA writer degenerates on the
    // isosurface. Check the limiting direction independently with CUDA's
    // gradient sampler. The public scene trace keeps the unmodified SDK.
    if(sep==0.f && dir.isZero()) dir=PxVolumeGrad(s,point).getNormalized();
    dir=vertex2ShapeNormalVector(dir,p.scale,p.rotation);
    float m=dir.magnitudeSquared();
    if(p.mode==1)
    {
        const PxVec3 n=(b-a).cross(c-a);
        const float sign=-PxSign((0.5f*(s.sdfBoxHigher+s.sdfBoxLower)-a).dot(n));
        PxVec3 d=sign*vertex2ShapeNormalVector(n,p.scale,p.rotation);
        if(d.magnitudeSquared()>1.e-8f) { d.normalize(); dir=d*PxSqrt(m); }
    }
    if(m>0) { m=1.f/PxSqrt(m); sep*=m; dir*=m; }
    if(!(sep<p.distance)) return;
    r.flags|=vk::SdfCandidate::eHIT;
    r.point=vertex2Shape(point,p.scale,p.rotation);
    if(p.mode>=2) r.point=p.toB.rotate(r.point)+p.offset;
    r.normal=p.mode>=2 ? p.toB.rotate(dir) : -dir;
    r.separation=sep;
}

struct Texture
{
    cudaArray_t data=nullptr;
    cudaTextureObject_t id=0;
    void init(const void* src,unsigned x,unsigned y,unsigned z,unsigned bytes)
    {
        auto desc=bytes==4 ? cudaCreateChannelDesc<float>() : bytes==2 ?
            cudaCreateChannelDesc<unsigned short>() : cudaCreateChannelDesc<unsigned char>();
        auto size=make_cudaExtent(x,y,z);
        SDF_CUDA(cudaMalloc3DArray(&data,&desc,size));
        cudaMemcpy3DParms cp={};
        cp.srcPtr=make_cudaPitchedPtr(const_cast<void*>(src),size_t(x)*bytes,x,y);
        cp.dstArray=data;
        cp.extent=size;
        cp.kind=cudaMemcpyHostToDevice;
        SDF_CUDA(cudaMemcpy3D(&cp));
        cudaResourceDesc resource={};
        resource.resType=cudaResourceTypeArray;
        resource.res.array.array=data;
        cudaTextureDesc sampling={};
        sampling.filterMode=cudaFilterModeLinear;
        sampling.readMode=bytes==4 ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
        for(auto& mode:sampling.addressMode) mode=cudaAddressModeClamp;
        SDF_CUDA(cudaCreateTextureObject(&id,&resource,&sampling,nullptr));
    }
    ~Texture()
    {
        if(id) SDF_CUDA(cudaDestroyTextureObject(id));
        if(data) SDF_CUDA(cudaFreeArray(data));
    }
};
template<typename T> T* copy(const T* src,unsigned n)
{
    T* result;
    SDF_CUDA(cudaMalloc(&result,sizeof(T)*n));
    SDF_CUDA(cudaMemcpy(result,src,sizeof(T)*n,cudaMemcpyHostToDevice));
    return result;
}
#include "SDFContactReference.cuh"
#include "SDFPatchReference.cuh"
// The replay oracle enumerates every child with the pinned subdivision
// helpers. It does not inherit the fixed size of CUDA's shared work list.
static bool recordTree(FILE* file,PxgTriangleMesh mesh,const vk::SdfPair* pairs,std::vector<vk::SdfTriangle>& input,
                       unsigned mode,const PxgTriangleMesh* table=nullptr,const vk::SdfFrame* frames=nullptr)
{
    std::vector<vk::SdfHit> all;
    std::vector<unsigned> roots(input.size());
    for(unsigned i=0;i<roots.size();++i) roots[i]=i;
    unsigned total=0,hits=0,peak=0;
    for(unsigned level=0;level<9;++level)
    {
        const auto n=unsigned(input.size());
        std::vector<vk::SdfCandidate> candidates(n);
        if(n)
        {
            auto* jobs=copy(input.data(),n);
            auto* output=copy(candidates.data(),n);
            evaluate<<<(n+127)/128,128>>>(mesh,jobs,pairs,output,n,table);
            SDF_CUDA(cudaGetLastError());
            SDF_CUDA(cudaMemcpy(candidates.data(),output,sizeof(*output)*n,cudaMemcpyDeviceToHost));
            SDF_CUDA(cudaFree(output));
            SDF_CUDA(cudaFree(jobs));
        }
        total+=n;
        peak=PxMax(peak,n);
        std::vector<vk::SdfTriangle> next;
        std::vector<unsigned> nextRoots;
        std::vector<vk::SdfHit> accepted;
        unsigned nearCount=0,base=0;
        for(unsigned i=0;i<n;++i)
        {
            const auto& r=candidates[i];
            const auto& t=input[i];
            if(frames && (!i || input[i-1].pair!=t.pair)) base=nearCount;
            if(r.flags&vk::SdfCandidate::eNEAR) ++nearCount;
            if(r.flags&vk::SdfCandidate::eHIT)
            {
                accepted.push_back({roots[i],t.sub,t.face,t.pair,r});
                accepted.back().setOrdinal(nearCount-base-1);
            }
            if(r.flags&vk::SdfCandidate::eREFINE)
            {
                if(level>=8) return false;
                for(unsigned child=0;child<4;++child)
                {
                    next.push_back(t);
                    next.back().sub=Gu::elevateSubdivisionId(t.sub,child);
                    nextRoots.push_back(roots[i]);
                }
            }
        }
        const unsigned counts[]={n,nearCount,unsigned(accepted.size()),unsigned(next.size())};
        if(std::fwrite(counts,sizeof(counts),1,file)!=1 ||
           (!accepted.empty() && std::fwrite(accepted.data(),sizeof(vk::SdfHit),accepted.size(),file)!=accepted.size()))
            return false;
        if(frames) all.insert(all.end(),accepted.begin(),accepted.end());
        hits+=unsigned(accepted.size());
        input.swap(next);
        roots.swap(nextRoots);
    }
    std::printf("SDF tree %u: %u jobs, %u hits, peak %u\n",mode,total,hits,peak);
    return input.empty() && (!frames || patchReference(file,frames,MeshCases::managers,all,1.e-5f));
}
struct Field
{
    Texture coarse,fine;
    PxgTriangleMesh mesh={};
    PxU32* starts=nullptr;
    void init(const Gu::SDF& s)
    {
        const auto& d=s.mDims;
        const unsigned b=s.mSubgridSize;
        coarse.init(s.mSdf,b ? d.x/b+1 : d.x,b ? d.y/b+1 : d.y,b ? d.z/b+1 : d.z,4);
        mesh.mTexObject=coarse.id;
        mesh.meshLower=s.mMeshLower;
        mesh.spacing=s.mSpacing;
        mesh.subgridSize=b;
        mesh.sdfDims=make_uint4(d.x,d.y,d.z,1);
        if(b)
        {
            auto& t=s.mSdfSubgrids3DTexBlockDim;
            fine.init(s.mSubgridSdf,t.x*(b+1),t.y*(b+1),t.z*(b+1),s.mBytesPerSparsePixel);
            mesh.mTexObjectSparse=fine.id;
            mesh.subgridsMinSdfValue=s.mSubgridsMinSdfValue;
            mesh.subgridsMaxSdfValue=s.mSubgridsMaxSdfValue;
            mesh.subgridStarts=starts=copy(s.mSubgridStartSlots,s.mNumStartSlots);
        }
    }
    ~Field() { if(starts) SDF_CUDA(cudaFree(starts)); }
};
static bool record(FILE* file,unsigned mode,bool skew)
{
    auto* cooked=static_cast<Gu::TriangleMesh*>(scenesdf::cook(mode,skew,*PxGetStandaloneInsertionCallback()));
    if(!cooked || !cooked->getSDF()) return false;
    const Gu::SDF& s=cooked->getSdfDataFast();
    Field field;
    field.init(s);
    const auto& mesh=field.mesh;
    Cases cases(mode);
    auto* jobs=copy(cases.jobs.data(),count);
    auto* pairs=copy(cases.pairs,pairCount);
    std::vector<vk::SdfCandidate> result(count);
    auto* output=copy(result.data(),count);
    evaluate<<<(count+127)/128,128>>>(mesh,jobs,pairs,output,count,nullptr);
    SDF_CUDA(cudaGetLastError());
    SDF_CUDA(cudaMemcpy(result.data(),output,count*sizeof(*output),cudaMemcpyDeviceToHost));
    SDF_CUDA(cudaFree(output));
    SDF_CUDA(cudaFree(jobs));
    queueCases(cases,mode+4*unsigned(skew));
    const bool ok=std::fwrite(result.data(),sizeof(*output),count,file)==count &&
                  recordTree(file,mesh,pairs,cases.jobs,mode+4*unsigned(skew));
    SDF_CUDA(cudaFree(pairs));
    cooked->release();
    return ok;
}
#include "SDFMeshReference.cuh"
struct Errors : PxErrorCallback
{
    void reportError(PxErrorCode::Enum,const char* message,const char*,int) override
    {
        std::fprintf(stderr,"%s\n",message);
        std::exit(8);
    }
};
#undef SDF_CUDA
} }

bool writeSdfTriangles(FILE* file)
{
    using namespace regression::sdf;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return false;
    bool ok=true;
    for(unsigned i=0;i<8 && ok;++i) ok=record(file,i%4,i>=4);
    if(ok) ok=meshReference(file);
    for(unsigned i=0;ok && i<2;++i)
    {
        PatchCases cases(i==1);
        ok=patchReference(file,cases.frames,cases.managers,cases.hits,i ? 1.e-3f : 1.e-5f);
    }
    if(ok)
    {
        ReportCases cases;
        ok=patchReference(file,cases.frames,cases.managers,cases.hits,1.e-5f);
    }
    foundation->release();
    std::printf("Upstream doTriangleSDFCollision: %u inputs\n",count*8);
    return ok;
}
