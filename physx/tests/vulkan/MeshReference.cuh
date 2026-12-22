// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "MeshCases.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxPhysicsVersion.h"
#include "GuTriangleMesh.h"
#include "GuBV32.h"
#include "convexNpCommon.h"

extern "C" __global__ void midphaseGeneratePairs(PxU32,PxReal,const PxgContactManagerInput*,
    const PxsCachedTransform*,const PxBounds3*,const PxReal*,const PxgShape*,ConvexMeshPair*,
    PxgPersistentContactMultiManifold*,PxsContactManagerOutput*,PxU8*,PxU32*,PxU32*,PxU32*,PxU32);

namespace regression { namespace mesh {
struct ReferenceError : PxErrorCallback
{
    void reportError(PxErrorCode::Enum,const char* message,const char*,int) override
    {
        std::fprintf(stderr,"CUDA mesh cook: %s\n",message);
        std::exit(8);
    }
};
// Reproduce the SDK's layOutTriMesh prefix consumed by the midphase.
// No Vulkan acceleration structure or traversal is used to generate the oracle.
static PxU8* meshUpload(const Gu::TriangleMesh& mesh)
{
    const Gu::BV32Tree& tree=*mesh.mGRB_BV32Tree;
    unsigned nv=mesh.getNbVerticesFast(),nt=mesh.getNbTrianglesFast(),nn=tree.mNbPackedNodes;
    std::vector<uint4> raw(1+nn*sizeof(Gu::BV32DataPacked)/16+nv+nt);
    uint4* v=raw.data();
    *v++=make_uint4(nv,nt,0,nn);
    std::memcpy(v,tree.mPackedNodes,nn*sizeof(Gu::BV32DataPacked));
    v+=nn*sizeof(Gu::BV32DataPacked)/16;
    for(unsigned i=0;i<nv;i++) {
        PxVec3 pt=mesh.getVerticesFast()[i];
        *v++=make_uint4(0,0,0,0);
        std::memcpy(v-1,&pt,12);
    }
    for(unsigned i=0;i<nt;i++) {
        PxU32 a,b,c;
        Gu::getVertexRefs(i,a,b,c,mesh.mGRB_triIndices,mesh.has16BitIndices());
        *v++=make_uint4(a,b,c,0);
    }
    return reinterpret_cast<PxU8*>(upload(raw.data(),raw.size()));
}
static bool writeMesh(FILE* file)
{
    PxDefaultAllocator allocator;
    ReferenceError errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return false;
    Gu::TriangleMesh* meshes[3];
    PxU8* gpu[3];
    for(unsigned i=0;i<3;i++) {
        meshes[i]=static_cast<Gu::TriangleMesh*>(cook(i));
        if(!meshes[i] || !meshes[i]->mGRB_BV32Tree || !meshes[i]->mGRB_faceRemap ||
           meshes[i]->has16BitIndices()!=(i!=2)) return false;
        gpu[i]=meshUpload(*meshes[i]);
    }
    std::vector<PxU8> box(computeBoxHullByteSize());
    layOutBoxHull(box.data());
    auto* hull=upload(box.data(),box.size());
    const unsigned n=queries;
    std::vector<PxgContactManagerInput> inputs(n);
    std::vector<PxsCachedTransform> poses(2*n);
    std::vector<PxBounds3> bounds(2*n);
    std::vector<float> offsets(2*n);
    std::vector<PxgShape> shapes(2*n);
    std::vector<ConvexMeshPair> info(n);
    std::vector<PxgPersistentContactMultiManifold> manifolds(n);
    for(unsigned i=0;i<n;i++) {
        const unsigned a=2*i,b=a+1;
        inputs[i]=i%2 ? PxgContactManagerInput{b,a,b,a} : PxgContactManagerInput{a,b,a,b};
        const auto q=query(i);
        const auto& r=q.meshRotation;
        const auto& s=q.scaleRotation;
        poses[a].transform=PxTransform(xyz(q.shapePos));
        poses[b].transform=PxTransform(xyz(q.meshPos),PxQuat(r.x,r.y,r.z,r.w));
        bounds[a]=PxBounds3(xyz(q.minimum),xyz(q.maximum));
        offsets[a]=q.minimum.w;
        offsets[b]=q.maximum.w;
        const PxVec3 e=bounds[a].getExtents();
        shapes[a].type=(i/24)%3==0 ? PxGeometryType::eSPHERE :
                       (i/24)%3==1 ? PxGeometryType::eCAPSULE : PxGeometryType::eBOX;
        shapes[a].scale=PxMeshScale(shapes[a].type==PxGeometryType::eCAPSULE ? PxVec3(0.75f,e.y,e.y) : e,PxQuat(PxIdentity));
        shapes[a].hullOrMeshPtr=reinterpret_cast<size_t>(hull);
        shapes[b].type=PxGeometryType::eTRIANGLEMESH;
        shapes[b].scale=PxMeshScale(xyz(q.scale),PxQuat(s.x,s.y,s.z,s.w));
        shapes[b].hullOrMeshPtr=reinterpret_cast<size_t>(gpu[meshIndex(i)]);
        manifolds[i].clear();
    }
    auto* pairs=upload(inputs.data(),n);
    auto* transform=upload(poses.data(),2*n);
    auto* boxes=upload(bounds.data(),2*n);
    auto* distance=upload(offsets.data(),2*n);
    auto* geom=upload(shapes.data(),2*n);
    auto* meta=upload(info.data(),n);
    auto* pcm=upload(manifolds.data(),n);
    unsigned counts[3]={};
    auto* counters=upload(counts,3);
    constexpr unsigned bytes=32*1024*1024;
    PxU8* stack=nullptr;
    CUDA_CALL(cudaMalloc(&stack,bytes));
    midphaseGeneratePairs<<<(n+MIDPHASE_WARPS_PER_BLOCK-1)/MIDPHASE_WARPS_PER_BLOCK,
        dim3(32,MIDPHASE_WARPS_PER_BLOCK)>>>(n,1.f,pairs,transform,boxes,distance,geom,meta,pcm,nullptr,
                                             stack,counters,counters+1,counters+2,bytes);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(counts,counters,sizeof(counts),cudaMemcpyDeviceToHost));
    if(counts[0]!=counts[1] || !counts[0] || counts[0]>bytes/sizeof(uint4)) return false;
    std::vector<uint4> hits(counts[0]);
    CUDA_CALL(cudaMemcpy(hits.data(),stack,hits.size()*16,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(info.data(),meta,n*sizeof(info[0]),cudaMemcpyDeviceToHost));
    std::sort(hits.begin(),hits.end(),[](const uint4& a,const uint4& b) {
        return a.x==b.x ? a.z<b.z : a.x<b.x;
    });
    std::vector<vk::MeshCandidate> reference;
    unsigned empty=0;
    for(unsigned i=0;i<n;i++) {
        if(info[i].cmIndex!=int(i) || info[i].count<0) return false;
        if(!info[i].count) empty++;
        const Gu::TriangleMesh& mesh=*meshes[meshIndex(i)];
        for(int j=0;j<info[i].count;j++) {
            if(reference.size()>=hits.size()) return false;
            const auto h=hits[reference.size()];
            if(h.x!=i || h.y>=mesh.getNbTrianglesFast() || h.z!=unsigned(j) || h.w!=2*i+1) return false;
            const auto face=mesh.mGRB_faceRemap[h.y];
            const auto* source=mesh.getTrianglesRemap();
            reference.push_back({i,h.y,h.z,h.w,face,mesh.hasPerTriangleMaterials() ?
                PxU32(mesh.getTriangleMaterialIndex(face)) : 0u,source ? source[face] : PX_MAX_U32,0});
        }
    }
    if(!empty || reference.size()!=hits.size()) return false;
    for(void* ptr:std::initializer_list<void*>{pairs,transform,boxes,distance,geom,meta,pcm,counters,stack,hull})
        CUDA_CALL(cudaFree(ptr));
    for(unsigned i=0;i<3;i++) { CUDA_CALL(cudaFree(gpu[i])); meshes[i]->release(); }
    foundation->release();
    std::printf("Upstream midphaseGeneratePairs: %u queries, %u empty, %u triangles\n",n,empty,counts[0]);
    return std::fwrite(counts,sizeof(unsigned),1,file)==1 &&
           std::fwrite(reference.data(),sizeof(reference[0]),reference.size(),file)==reference.size();
}
} }
