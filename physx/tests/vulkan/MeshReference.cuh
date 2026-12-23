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

extern "C" __global__ void sphereTrimeshNarrowphase(const PxgContactManagerInput*,const PxsCachedTransform*,
    const PxReal*,const PxgShape*,SphereMeshPair*,SphereTriNormalAndIndex**,SphereTriContacts**,PxReal**,
    SphereTriIntermediateData**,PxU32**,PxU32**,PxU8*,PxU32*,PxU32*,PxU32*,PxU32,ConvexTriContact*,
    PxU32*,PxU32*,PxU32*,PxU32);
extern "C" __global__ void convexTrimeshNarrowphase(const PxgContactManagerInput*,const PxsCachedTransform*,
    const PxReal*,const PxgShape*,SphereMeshPair*,SphereTriNormalAndIndex**,SphereTriContacts**,PxReal**,
    SphereTriIntermediateData**,PxU32**,PxU32**,PxU8*,PxU32*,PxU32*,PxU32*,PxU32,ConvexTriContact*,
    PxU32*,PxU32*,PxU32*,PxU32);
extern "C" __global__ void convexHeightfieldNarrowphase(const PxgContactManagerInput*,const PxsCachedTransform*,
    const PxReal*,const PxgShape*,SphereMeshPair*,SphereTriNormalAndIndex**,SphereTriContacts**,PxReal**,
    SphereTriIntermediateData**,PxU32**,PxU32**,PxU8*,PxU32*,PxU32*,PxU32*,PxU32,ConvexTriContact*,
    PxU32*,PxU32*,PxU32*,PxU32);

extern "C" __global__ void sortTriangleIndices(ConvexMeshPair*,PxU32**,PxU32);
extern "C" __global__ void convexTrimeshPostProcess(ConvexMeshPair*,ConvexTriNormalAndIndex**,
    ConvexTriIntermediateData**,const PxU32**,PxU32**,PxU8*,PxU32*,PxgShape*);

extern "C" __global__ void convexTrimeshCorrelate(const ConvexMeshPair*,PxReal**,ConvexTriNormalAndIndex**,
    const ConvexTriContacts**,PxgPersistentContactMultiManifold*,PxsContactManagerOutput*,PxU32*,PxU32,PxReal,
    ConvexTriContact*,PxU32*);

extern "C" __global__ void convexTrimeshFinishContacts(const ConvexMeshPair*,const PxsCachedTransform*,
    const PxgShape*,const PxgContactManagerInput*,PxsContactManagerOutput*,const PxgPersistentContactMultiManifold*,
    PxU32,const PxsMaterialData*,PxU8*,PxU8*,PxU8*,bool,PxgPatchAndContactCounters*,PxU32*,PxU32*,
    PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32);

extern "C" __global__ void convexHeightFieldMidphase(PxU32,PxReal,const PxgContactManagerInput*,
    const PxsCachedTransform*,const PxBounds3*,const PxReal*,const PxgShape*,ConvexMeshPair*,
    PxgPersistentContactMultiManifold*,PxsContactManagerOutput*,PxU8*,PxU32*,PxU32*,PxU32*,PxU32);
extern "C" __global__ void sphereHeightfieldNarrowphase(const PxgContactManagerInput*,const PxsCachedTransform*,
    const PxReal*,const PxgShape*,ConvexMeshPair*,ConvexTriNormalAndIndex**,ConvexTriContacts**,PxReal**,
    SphereTriIntermediateData**,PxU32**,PxU32**,PxU8*,PxU32*,PxU32*,PxU32*,PxU32,ConvexTriContact*,
    PxU32*,PxU32*,PxU32*,PxU32);
extern "C" __global__ void convexHeightfieldPostProcess(ConvexMeshPair*,ConvexTriNormalAndIndex**,
    ConvexTriIntermediateData**,const PxU32**,PxU32**,PxU8*,PxU32*,PxgShape*);

namespace regression { namespace mesh {
struct ReferenceError : PxErrorCallback
{
    void reportError(PxErrorCode::Enum,const char* message,const char*,int) override
    {
        std::fprintf(stderr,"CUDA mesh cook: %s\n",message);
        std::exit(8);
    }
};
// Reproduce the SDK's layOutTriMesh prefix through the vertex adjacency lists.
// No Vulkan acceleration structure or traversal is used to generate the oracle.
static PxU8* meshUpload(const Gu::TriangleMesh& mesh)
{
    const Gu::BV32Tree& tree=*mesh.mGRB_BV32Tree;
    unsigned nv=mesh.getNbVerticesFast(),nt=mesh.getNbTrianglesFast(),nn=tree.mNbPackedNodes;
    std::vector<uint4> raw(1+nn*sizeof(Gu::BV32DataPacked)/16+nv+2*nt+(nt*4+nv+1+3)/4);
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
    std::memcpy(v,mesh.mGRB_triAdjacencies,nt*16);
    auto* map=reinterpret_cast<unsigned*>(v+nt);
    std::memcpy(map,mesh.mGRB_faceRemap,nt*4);
    std::memcpy(map+nt,mesh.mAccumulatedTrianglesRef,nv*4);
    map[nt+nv]=mesh.mNbTrianglesReferences;
    std::memcpy(map+nt+nv+1,mesh.mTrianglesReferences,3*nt*4);
    return reinterpret_cast<PxU8*>(upload(raw.data(),raw.size()));
}
static bool finishMesh(const ConvexMeshPair* meta,const PxsCachedTransform* transform,const PxgShape* geom,
    const PxgContactManagerInput* pairs,PxsContactManagerOutput* out,const PxgPersistentContactMultiManifold* pcm,
    std::vector<vk::SphereManifold>& patches,std::vector<vk::SphereReport>& reports)
{
    static_assert(sizeof(PxContactPatch)==64 && sizeof(PxContact)==16,"SDK mesh report format");
    const unsigned n=unsigned(patches.size());
    std::vector<PxsMaterialData> mats(materialCount);
    for(unsigned i=0;i<materialCount;i++) {
        const auto& src=materials[i];
        auto& m=mats[i];
        m.dynamicFriction=src.dynamicFriction;
        m.staticFriction=src.staticFriction;
        m.restitution=src.restitution;
        m.damping=src.damping;
        m.flags=PxMaterialFlags(PxU16(src.flags));
        m.fricCombineMode=PxU8(src.frictionMode);
        m.restCombineMode=PxU8(src.restitutionMode);
        m.dampingCombineMode=PxU8(src.dampingMode);
    }
    std::vector<PxsContactManagerOutput> outputs(n);
    std::vector<PxU8> streams(n*256),points(n*448),forces(n*224);
    std::vector<unsigned> changes(2*n);
    PxgPatchAndContactCounters totals={};
    auto* count=upload(&totals);
    auto* table=upload(mats.data(),mats.size());
    auto* stream=upload(streams.data(),streams.size());
    auto* point=upload(points.data(),points.size());
    auto* force=upload(forces.data(),forces.size());
    auto* flags=upload(changes.data(),changes.size());
    auto* padded=upload(outputs.data(),n);
    CUDA_CALL(cudaMemcpy(padded,out,n*sizeof(outputs[0]),cudaMemcpyDeviceToDevice));
    convexTrimeshFinishContacts<<<(n+1)/2,64>>>(meta,transform,geom,pairs,out,pcm,n,table,point,stream,force,false,
        count,flags,flags+n,stream,point,force,n*256,n*384,n*192);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(&totals,count,sizeof(totals),cudaMemcpyDeviceToHost));
    if(totals.overflowError || totals.patchesBytes>streams.size() || totals.contactsBytes>points.size() ||
       totals.forceAndIndiceBytes>forces.size()) return false;
    CUDA_CALL(cudaMemcpy(outputs.data(),out,n*sizeof(outputs[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(changes.data(),flags,n*8,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(streams.data(),stream,totals.patchesBytes,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(points.data(),point,totals.contactsBytes,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(forces.data(),force,totals.forceAndIndiceBytes,cudaMemcpyDeviceToHost));
    unsigned pc=0,nc=0;
    for(unsigned i=0;i<n;i++) {
        const auto& o=outputs[i];
        auto& dst=patches[i];
        std::memcpy(&dst.state,&o.allflagsStart,4);
        dst.touchChanged=changes[i];
        dst.patchChanged=changes[n+i];
        dst.contacts=o.nbContacts;
        if(o.nbPatches!=dst.patches || dst.contacts>24) return false;
        if(!dst.contacts) continue;
        pc+=dst.patches;
        nc+=dst.contacts;
        const size_t a=uintptr_t(o.contactPatches)-uintptr_t(stream);
        const size_t b=uintptr_t(o.contactPoints)-uintptr_t(point);
        const size_t c=uintptr_t(o.contactForces)-uintptr_t(force);
        if(a>=totals.patchesBytes || a+64*dst.patches>totals.patchesBytes ||
           b>=totals.contactsBytes || b+16*dst.contacts>totals.contactsBytes ||
           c>=totals.forceAndIndiceBytes || c+8*dst.contacts>totals.forceAndIndiceBytes) return false;
        std::memcpy(reports[i].patches,streams.data()+a,64*dst.patches);
        std::memcpy(reports[i].points,points.data()+b,16*dst.contacts);
        std::memcpy(reports[i].forcesAndFaces,forces.data()+c,8*dst.contacts);
    }
    if(pc*64!=totals.patchesBytes || nc*16!=totals.contactsBytes || nc*8!=totals.forceAndIndiceBytes) return false;

    // Run the actual average-enabled kernel from the same previous state.
    // It reserves one slot per patch, but the iterator and solver see
    // exactly the same ordered patches and points. Do not read the extra
    // unwritten points or rely on face offsets from nonzero CUDA lanes.
    CUDA_CALL(cudaMemset(count,0,sizeof(totals)));
    CUDA_CALL(cudaMemset(stream,0,streams.size()));
    CUDA_CALL(cudaMemset(point,0xcd,points.size()));
    convexTrimeshFinishContacts<<<(n+1)/2,64>>>(meta,transform,geom,pairs,padded,pcm,n,table,point,stream,force,true,
        count,flags,flags+n,stream,point,force,n*256,n*448,n*224);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(&totals,count,sizeof(totals),cudaMemcpyDeviceToHost));
    if(totals.overflowError || totals.patchesBytes!=pc*64 || totals.contactsBytes!=(nc+pc)*16 ||
       totals.forceAndIndiceBytes!=(nc+pc)*8) return false;
    CUDA_CALL(cudaMemcpy(outputs.data(),padded,n*sizeof(outputs[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(changes.data(),flags,n*8,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(streams.data(),stream,totals.patchesBytes,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(points.data(),point,totals.contactsBytes,cudaMemcpyDeviceToHost));
    for(unsigned i=0;i<n;i++) {
        const auto& o=outputs[i];
        const auto& dst=patches[i];
        if(o.nbContacts!=dst.contacts+dst.patches || std::memcmp(&dst.state,&o.allflagsStart,4) ||
           dst.touchChanged!=changes[i] || dst.patchChanged!=changes[n+i]) return false;
        if(!o.nbContacts) continue;
        const size_t a=uintptr_t(o.contactPatches)-uintptr_t(stream);
        const size_t b=uintptr_t(o.contactPoints)-uintptr_t(point);
        if(a>totals.patchesBytes || 64*dst.patches>totals.patchesBytes-a ||
           b>totals.contactsBytes || 16u*o.nbContacts>totals.contactsBytes-b ||
           std::memcmp(reports[i].patches,streams.data()+a,64*dst.patches) ||
           std::memcmp(reports[i].points,points.data()+b,16*dst.contacts)) return false;
    }
    for(void* ptr:std::initializer_list<void*>{count,table,stream,point,force,flags,padded}) CUDA_CALL(cudaFree(ptr));
    return true;
}
static bool writeMeshFrame(FILE* file,Kind kind,unsigned frame,Gu::TriangleMesh** meshes,
    PxU8** gpu,PxU8* hull,PxgPersistentContactMultiManifold* pcm,PxsContactManagerOutput* out,
    PxHeightField* field=nullptr,Gu::ConvexMesh* prism=nullptr)
{
    const bool withContacts=kind!=Kind::Candidates,withAnchors=kind>=Kind::Capsule,polytopes=kind>=Kind::Box;
    const unsigned stride=polytopes ? 5u : withAnchors ? 2u : 1u;
    const unsigned n=field ? fieldQueries : queryCount(withContacts);
    std::vector<PxgContactManagerInput> inputs(n);
    std::vector<PxsCachedTransform> poses(2*n);
    std::vector<PxBounds3> bounds(2*n);
    std::vector<float> offsets(2*n);
    std::vector<PxgShape> shapes(2*n);
    std::vector<ConvexMeshPair> info(n);
    std::vector<PxgPersistentContactMultiManifold> manifolds(n);
    for(unsigned i=0;i<n;i++) {
        const unsigned a=2*i,b=a+1;
        const auto q=prism ? prismQuery(i,field!=nullptr,*prism) : polytopes ? boxQuery(i,field!=nullptr) : withAnchors ? capsuleQuery(i,field!=nullptr) : field ? fieldQuery(i) : withContacts ? movingSphere(i,frame) : query(i,false);
        inputs[i]=q.flip ? PxgContactManagerInput{b,a,b,a} : PxgContactManagerInput{a,b,a,b};
        shapes[a].materialIndex=q.sphereMaterial;
        shapes[b].materialIndex=q.meshMaterial;
        if(!q.cacheSlot && withContacts) {
            PxsContactManagerOutput initial={};
            std::memcpy(&initial.allflagsStart,&q.initialState,4);
            CUDA_CALL(cudaMemcpy(out+i,&initial,sizeof(initial),cudaMemcpyHostToDevice));
        }
        if(frame && !q.cacheSlot) {
            manifolds[i].clear();
            CUDA_CALL(cudaMemcpy(pcm+i,&manifolds[i],sizeof(manifolds[i]),cudaMemcpyHostToDevice));
        }
        const auto& t=q.shapeRotation;
        const auto& r=q.meshRotation;
        const auto& s=q.scaleRotation;
        poses[a].transform=PxTransform(xyz(q.shapePos),PxQuat(t.x,t.y,t.z,t.w));
        poses[b].transform=PxTransform(xyz(q.meshPos),PxQuat(r.x,r.y,r.z,r.w));
        bounds[a]=PxBounds3(xyz(q.minimum),xyz(q.maximum));
        offsets[a]=q.minimum.w;
        offsets[b]=q.maximum.w;
        const PxVec3 e=withContacts ? PxVec3(q.shapePos.w) : bounds[a].getExtents();
        shapes[a].type=prism ? PxGeometryType::eCONVEXMESH : polytopes ? PxGeometryType::eBOX : withAnchors ? PxGeometryType::eCAPSULE : withContacts || (i/24)%3==0 ? PxGeometryType::eSPHERE :
                       (i/24)%3==1 ? PxGeometryType::eCAPSULE : PxGeometryType::eBOX;
        shapes[a].scale=PxMeshScale(shapes[a].type==PxGeometryType::eCAPSULE ? PxVec3(withAnchors ? q.meshPos.w : 0.75f,e.y,e.y) : e,PxQuat(PxIdentity));
        if(polytopes) shapes[a].scale=PxMeshScale(PxVec3(q.polyScale[0],q.polyScale[1],q.polyScale[2]),
            PxQuat(q.polyRotation.x,q.polyRotation.y,q.polyRotation.z,q.polyRotation.w));
        shapes[a].hullOrMeshPtr=reinterpret_cast<size_t>(hull);
        shapes[b].type=field ? PxGeometryType::eHEIGHTFIELD : PxGeometryType::eTRIANGLEMESH;
        shapes[b].scale=PxMeshScale(xyz(q.scale),PxQuat(s.x,s.y,s.z,s.w));
        shapes[b].hullOrMeshPtr=reinterpret_cast<size_t>(gpu[field ? 0 : meshIndex(i)]);
    }
    auto* pairs=upload(inputs.data(),n);
    auto* transform=upload(poses.data(),2*n);
    auto* boxes=upload(bounds.data(),2*n);
    auto* distance=upload(offsets.data(),2*n);
    auto* geom=upload(shapes.data(),2*n);
    auto* meta=upload(info.data(),n);
    unsigned counts[3]={};
    auto* counters=upload(counts,3);
    constexpr unsigned bytes=32*1024*1024;
    PxU8* stack=nullptr;
    CUDA_CALL(cudaMalloc(&stack,bytes));
    if(field) convexHeightFieldMidphase<<<(n+MIDPHASE_WARPS_PER_BLOCK-1)/MIDPHASE_WARPS_PER_BLOCK,
        dim3(32,MIDPHASE_WARPS_PER_BLOCK)>>>(n,1.f,pairs,transform,boxes,distance,geom,meta,pcm,out,
                                             stack,counters,counters+1,counters+2,bytes);
    else midphaseGeneratePairs<<<(n+MIDPHASE_WARPS_PER_BLOCK-1)/MIDPHASE_WARPS_PER_BLOCK,
        dim3(32,MIDPHASE_WARPS_PER_BLOCK)>>>(n,1.f,pairs,transform,boxes,distance,geom,meta,pcm,nullptr,
                                             stack,counters,counters+1,counters+2,bytes);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(counts,counters,sizeof(counts),cudaMemcpyDeviceToHost));
    if(counts[0]!=counts[1] || !counts[0] || counts[0]>bytes/sizeof(uint4)) return false;
    std::vector<uint4> hits(counts[0]);
    CUDA_CALL(cudaMemcpy(hits.data(),stack,hits.size()*16,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(info.data(),meta,n*sizeof(info[0]),cudaMemcpyDeviceToHost));
    std::vector<vk::SphereTriangle> results;
    std::vector<vk::SphereManifold> patches(withContacts ? n : 0);
    std::vector<vk::SphereReport> reports(withContacts ? n : 0);
    std::vector<vk::TgsVector> raw(withAnchors ? stride*counts[0] : 0),anchors(withAnchors ? 24*n : 0);
    if(withContacts) {
        const unsigned total=counts[0];
        void** pointers=nullptr;
        void* output[6]={};
        ConvexTriContact* temp=nullptr;
        unsigned totals[3]={};
        auto* more=upload(totals,3);
        CUDA_CALL(cudaMalloc(&pointers,sizeof(output)));
        CUDA_CALL(cudaMalloc(&temp,stride*total*sizeof(*temp)));
        if(polytopes && field) convexHeightfieldNarrowphase<<<(total+1)/2,dim3(32,2)>>>(pairs,transform,distance,geom,meta,
            reinterpret_cast<ConvexTriNormalAndIndex**>(pointers),reinterpret_cast<ConvexTriContacts**>(pointers+1),
            reinterpret_cast<float**>(pointers+2),reinterpret_cast<SphereTriIntermediateData**>(pointers+3),
            reinterpret_cast<unsigned**>(pointers+4),reinterpret_cast<unsigned**>(pointers+5),
            stack,counters+1,counters+2,more,bytes,temp,more+1,more+2,counters,n);
        else if(polytopes) convexTrimeshNarrowphase<<<(total+1)/2,dim3(32,2)>>>(pairs,transform,distance,geom,meta,
            reinterpret_cast<ConvexTriNormalAndIndex**>(pointers),reinterpret_cast<ConvexTriContacts**>(pointers+1),
            reinterpret_cast<float**>(pointers+2),reinterpret_cast<SphereTriIntermediateData**>(pointers+3),
            reinterpret_cast<unsigned**>(pointers+4),reinterpret_cast<unsigned**>(pointers+5),
            stack,counters+1,counters+2,more,bytes,temp,more+1,more+2,counters,n);
        else if(field) sphereHeightfieldNarrowphase<<<(total+63)/64,64>>>(pairs,transform,distance,geom,meta,
            reinterpret_cast<ConvexTriNormalAndIndex**>(pointers),reinterpret_cast<ConvexTriContacts**>(pointers+1),
            reinterpret_cast<float**>(pointers+2),reinterpret_cast<SphereTriIntermediateData**>(pointers+3),
            reinterpret_cast<unsigned**>(pointers+4),reinterpret_cast<unsigned**>(pointers+5),
            stack,counters+1,counters+2,more,bytes,temp,more+1,more+2,counters,n);
        else sphereTrimeshNarrowphase<<<(total+63)/64,64>>>(pairs,transform,distance,geom,meta,
            reinterpret_cast<SphereTriNormalAndIndex**>(pointers),reinterpret_cast<SphereTriContacts**>(pointers+1),
            reinterpret_cast<float**>(pointers+2),reinterpret_cast<SphereTriIntermediateData**>(pointers+3),
            reinterpret_cast<unsigned**>(pointers+4),reinterpret_cast<unsigned**>(pointers+5),
            stack,counters+1,counters+2,more,bytes,temp,more+1,more+2,counters,n);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(totals,more,sizeof(totals),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(output,pointers,sizeof(output),cudaMemcpyDeviceToHost));
        if(withAnchors) {
            if(totals[0]>total || !totals[1] || totals[1]>stride*total || totals[2]>bytes) return false;
        } else if((!frame && (!totals[0] || totals[0]>=totals[1] || totals[1]>=total)) ||
           totals[0]>totals[1] || totals[1]>total || totals[2]>bytes) return false;
        std::vector<SphereTriNormalAndIndex> ni(total);
        std::vector<SphereTriContacts> ind(total);
        std::vector<float> depth(total);
        std::vector<SphereTriIntermediateData> interm(total);
        std::vector<unsigned> ordered(counts[2]),second(totals[0]),features(total),published(total);
        std::vector<ConvexTriContact> contacts(totals[1]);
        CUDA_CALL(cudaMemcpy(ni.data(),output[0],ni.size()*sizeof(ni[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(ind.data(),output[1],ind.size()*sizeof(ind[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(depth.data(),output[2],depth.size()*4,cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(interm.data(),output[3],interm.size()*sizeof(interm[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(ordered.data(),output[4],ordered.size()*4,cudaMemcpyDeviceToHost));
        if(!second.empty()) CUDA_CALL(cudaMemcpy(second.data(),output[5],second.size()*4,cudaMemcpyDeviceToHost));
        if(!contacts.empty()) CUDA_CALL(cudaMemcpy(contacts.data(),temp,contacts.size()*sizeof(*temp),cudaMemcpyDeviceToHost));
        // Deferred IDs refer to the original unordered midphase output, while
        // normals and contacts use the manager-local traversal rank.
        for(unsigned x:second) {
            unsigned idx=x&0x1fffffffu;
            if(idx>=total || hits[idx].x>=n) return false;
            unsigned k=info[hits[idx].x].startIndex+hits[idx].z;
            if(k>=total || published[k]++) return false;
            features[k]=x&0xe0000000u;
        }
        sortTriangleIndices<<<(n+1)/2,dim3(32,2)>>>(meta,reinterpret_cast<unsigned**>(pointers+4),n);
        CUDA_CALL(cudaGetLastError());
        auto* sorted=static_cast<const unsigned*>(output[4]);
        auto** sortedPtr=upload(&sorted);
        if(totals[0] && field) convexHeightfieldPostProcess<<<(totals[0]+63)/64,64>>>(meta,reinterpret_cast<ConvexTriNormalAndIndex**>(pointers),
            reinterpret_cast<ConvexTriIntermediateData**>(pointers+3),sortedPtr,
            reinterpret_cast<unsigned**>(pointers+5),stack,more,geom);
        else if(totals[0]) convexTrimeshPostProcess<<<(totals[0]+63)/64,64>>>(meta,reinterpret_cast<SphereTriNormalAndIndex**>(pointers),
            reinterpret_cast<SphereTriIntermediateData**>(pointers+3),sortedPtr,
            reinterpret_cast<unsigned**>(pointers+5),stack,more,geom);
        CUDA_CALL(cudaGetLastError());
        std::vector<SphereTriNormalAndIndex> filtered(total);
        CUDA_CALL(cudaMemcpy(filtered.data(),output[0],ni.size()*sizeof(ni[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaFree(sortedPtr));
        unsigned count=0,kept=0;
        for(unsigned i=0;i<n;i++) for(int j=0;j<info[i].count;j++) {
            const unsigned k=info[i].startIndex+j,p=info[i].roundedStartIndex+j;
            if(k>=total || p>=ordered.size() || (ordered[p]&0x3fffffffu)!=interm[k].gpuTriIndex) return false;
            const unsigned index=unsigned(ni[k].index);
            const unsigned points=SphereTriNormalAndIndex::getNbContacts(index);
            // The CUDA warp only publishes the feature mask if at least one
            // lane generated a point. A zero-count lane cannot enter postprocessing.
            if(points>stride || ((!withAnchors || points) && bool(index>>31)!=bool(published[k]))) return false;
            for(unsigned l=0;l<points;l++) {
                if(ind[k].index+l>=contacts.size()) return false;
                const float4 pt=contacts[ind[k].index+l].contact_sepW;
                if(withAnchors) raw[stride*results.size()+l]={pt.x,pt.y,pt.z,pt.w};
                else if(pt.x || pt.y || pt.z || pt.w!=depth[k]) return false;
                count++;
            }
            const unsigned finalIndex=unsigned(filtered[k].index);
            kept+=SphereTriNormalAndIndex::getNbContacts(finalIndex);
            results.push_back({pack(ni[k].normal,depth[k]),index,ordered[p],features[k],finalIndex});
        }
        if(count!=contacts.size() || results.size()!=total) return false;
        if(!frame && (!kept || (!withAnchors && kept>=count))) return false;
        if(!frame) std::printf("Upstream %s: %u kept\n",field ? "convexHeightfieldPostProcess" : "convexTrimeshPostProcess",kept);
        if(!frame) std::printf("Upstream %s (%s): %u contacts, %u deferred\n",
            polytopes ? (field ? "convexHeightfieldNarrowphase" : "convexTrimeshNarrowphase") :
            (field ? "sphereHeightfieldNarrowphase" : "sphereTrimeshNarrowphase"),prism ? "hulls" : polytopes ? "boxes" : withAnchors ? "capsules" : "spheres",count,totals[0]);
        auto* contactPtr=static_cast<const ConvexTriContacts*>(output[1]);
        auto** source=upload(&contactPtr);
        convexTrimeshCorrelate<<<(n+1)/2,dim3(32,2)>>>(meta,reinterpret_cast<float**>(pointers+2),
            reinterpret_cast<ConvexTriNormalAndIndex**>(pointers),source,pcm,nullptr,
            reinterpret_cast<unsigned*>(stack),n,1e-5f,temp,more+1);
        CUDA_CALL(cudaGetLastError());
        CUDA_CALL(cudaMemcpy(manifolds.data(),pcm,n*sizeof(manifolds[0]),cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaFree(source));
        unsigned np=0,nc=0,full=0;
        for(unsigned i=0;i<n;i++) {
            const auto& m=manifolds[i];
            auto& dst=patches[i];
            if(m.mNbManifolds>4) return false;
            dst.patches=m.mNbManifolds;
            np+=dst.patches;
            full+=dst.patches==4;
            const auto p=m.mRelativeTransform.p;
            const auto q=m.mRelativeTransform.q.q;
            dst.relativePos={p.x,p.y,p.z,withAnchors && !polytopes ? capsuleQuery(i,field!=nullptr).meshPos.w : 0.f};
            dst.relativeQ={q.x,q.y,q.z,q.w};
            for(unsigned j=0;j<dst.patches;j++) {
                dst.counts[j]=m.mNbContacts[j];
                if(!dst.counts[j] || dst.counts[j]>6) return false;
                nc+=dst.counts[j];
                for(unsigned l=0;l<dst.counts[j];l++) {
                    const auto& c=m.mContacts[j][l];
                    if(withAnchors) anchors[24*i+j*6+l]=pack(c.pointA);
                    else if(!c.pointA.isZero()) return false;
                    dst.points[j*6+l]={pack(c.normal,c.penetration),c.pointB.x,c.pointB.y,c.pointB.z,c.triIndex};
                }
            }
        }
        if(!frame) std::printf("Upstream convexTrimeshCorrelate: %u patches, %u points, %u four-patch pairs\n",np,nc,full);
        CUDA_CALL(cudaFree(temp));
        CUDA_CALL(cudaFree(pointers));
        CUDA_CALL(cudaFree(more));
        if(!finishMesh(meta,transform,geom,pairs,out,pcm,patches,reports)) return false;
    }
    for(void* ptr:std::initializer_list<void*>{pairs,transform,boxes,distance,geom,meta,counters,stack})
        CUDA_CALL(cudaFree(ptr));
    if(frame) {
        std::vector<int> lengths(n);
        unsigned reused=0;
        for(unsigned i=0;i<n;i++) {
            if(info[i].count<-1 || info[i].cmIndex!=int(i)) return false;
            lengths[i]=info[i].count;
            reused+=info[i].count==-1;
        }
        std::printf("CUDA mesh history %u: %u reused, %u candidates\n",frame,reused,counts[0]);
        return std::fwrite(lengths.data(),sizeof(int),n,file)==n &&
               std::fwrite(patches.data(),sizeof(patches[0]),n,file)==n &&
               std::fwrite(reports.data(),sizeof(reports[0]),n,file)==n;
    }
    std::sort(hits.begin(),hits.end(),[](const uint4& a,const uint4& b) {
        return a.x==b.x ? a.z<b.z : a.x<b.x;
    });
    std::vector<vk::MeshCandidate> reference;
    unsigned empty=0;
    for(unsigned i=0;i<n;i++) {
        if(info[i].cmIndex!=int(i) || info[i].count<0) return false;
        if(!info[i].count) empty++;
        for(int j=0;j<info[i].count;j++) {
            if(reference.size()>=hits.size()) return false;
            const auto h=hits[reference.size()];
            if(field) {
                if(h.x!=i || h.y/2>=fieldRows*fieldCols || h.z!=unsigned(j) || h.w!=2*i+1) return false;
                const PxU32 material=field->getTriangleMaterialIndex(h.y);
                if(material==PxHeightFieldMaterial::eHOLE) return false;
                reference.push_back({i,h.y,h.z,h.w,h.y,material,h.y,i});
                continue;
            }
            const Gu::TriangleMesh& mesh=*meshes[meshIndex(i)];
            if(h.x!=i || h.y>=mesh.getNbTrianglesFast() || h.z!=unsigned(j) || h.w!=2*i+1) return false;
            const auto face=mesh.mGRB_faceRemap[h.y];
            const auto* source=mesh.getTrianglesRemap();
            reference.push_back({i,h.y,h.z,h.w,face,mesh.hasPerTriangleMaterials() ?
                PxU32(mesh.getTriangleMaterialIndex(face)) : 0u,source ? source[face] : PX_MAX_U32,i});
        }
    }
    if(!empty || reference.size()!=hits.size()) return false;
    std::printf("Upstream %s: %u queries, %u empty, %u triangles\n",
                field ? "convexHeightFieldMidphase" : "midphaseGeneratePairs",n,empty,counts[0]);
    return std::fwrite(counts,sizeof(unsigned),1,file)==1 &&
           std::fwrite(reference.data(),sizeof(reference[0]),reference.size(),file)==reference.size() &&
           (!withContacts || std::fwrite(results.data(),sizeof(results[0]),results.size(),file)==results.size()) &&
           (!withContacts || std::fwrite(patches.data(),sizeof(patches[0]),n,file)==n) &&
           (!withContacts || std::fwrite(reports.data(),sizeof(reports[0]),n,file)==n) &&
           (!withAnchors || (std::fwrite(raw.data(),sizeof(raw[0]),raw.size(),file)==raw.size() &&
                          std::fwrite(anchors.data(),sizeof(anchors[0]),anchors.size(),file)==anchors.size()));
}
static bool writeMesh(FILE* file,bool spheres)
{
    PxDefaultAllocator allocator;
    ReferenceError errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return false;
    Gu::TriangleMesh* meshes[4];
    PxU8* gpu[4];
    for(unsigned i=0;i<(spheres ? 4u : 3u);i++) {
        meshes[i]=static_cast<Gu::TriangleMesh*>(cook(i));
        if(!meshes[i] || !meshes[i]->mGRB_BV32Tree || !meshes[i]->mGRB_faceRemap ||
           meshes[i]->has16BitIndices()!=(i!=2)) return false;
        gpu[i]=meshUpload(*meshes[i]);
    }
    std::vector<PxU8> box(computeBoxHullByteSize());
    layOutBoxHull(box.data());
    auto* hull=upload(box.data(),box.size());
    const unsigned n=spheres ? fieldQueries : queryCount(false);
    std::vector<PxgPersistentContactMultiManifold> manifolds(n);
    for(auto& m:manifolds) m.clear();
    auto* pcm=upload(manifolds.data(),n);
    std::vector<PxsContactManagerOutput> outputs(n);
    auto* out=upload(outputs.data(),n);
    for(unsigned f=0;f<=(spheres ? historyFrames : 0u);f++)
        if(!writeMeshFrame(file,spheres ? Kind::Sphere : Kind::Candidates,f,meshes,gpu,hull,pcm,out)) return false;
    if(spheres) {
        auto* field=cookField();
        if(!field) return false;
        std::vector<PxU32> packed(fieldRows*fieldCols+2);
        packed[0]=fieldRows;
        packed[1]=fieldCols;
        if(field->saveCells(packed.data()+2,fieldRows*fieldCols*4)!=fieldRows*fieldCols*4) return false;
        auto* deviceField=reinterpret_cast<PxU8*>(upload(packed.data(),packed.size()));
        CUDA_CALL(cudaMemcpy(pcm,manifolds.data(),n*sizeof(manifolds[0]),cudaMemcpyHostToDevice));
        if(!writeMeshFrame(file,Kind::Sphere,0,nullptr,&deviceField,hull,pcm,out,field)) return false;
        auto* prism=cookPrism();
        if(!prism || !prism->isGpuCompatible() || prism->getNbVertices()!=34) return false;
        PxU32 references=0;
        std::vector<PxU8> blob(computeHullByteSize(prism->getHull(),references));
        layOutHull(blob.data(),prism->getHull(),references);
        auto* cooked=upload(blob.data(),blob.size());
        for(Kind kind:{Kind::Capsule,Kind::Box,Kind::Hull}) for(bool hf:{false,true}) {
            CUDA_CALL(cudaMemcpy(pcm,manifolds.data(),n*sizeof(manifolds[0]),cudaMemcpyHostToDevice));
            if(!writeMeshFrame(file,kind,0,meshes,hf ? &deviceField : gpu,kind==Kind::Hull ? cooked : hull,
                               pcm,out,hf ? field : nullptr,kind==Kind::Hull ? prism : nullptr)) return false;
        }
        CUDA_CALL(cudaFree(cooked));
        prism->release();
        CUDA_CALL(cudaFree(deviceField));
        field->release();
    }
    CUDA_CALL(cudaFree(out));
    CUDA_CALL(cudaFree(pcm));
    CUDA_CALL(cudaFree(hull));
    for(unsigned i=0;i<(spheres ? 4u : 3u);i++) { CUDA_CALL(cudaFree(gpu[i])); meshes[i]->release(); }
    foundation->release();
    return true;
}
} }
