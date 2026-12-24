// SPDX-License-Identifier: Apache-2.0
#include "MeshMidphase.h"
#include "ConvexHull.h"
#include "mesh/GuTriangleMesh.h"
#include "mesh/GuTriangleMeshBV4.h"
#include "mesh/GuBV32.h"

namespace physx { namespace vk {
namespace {
struct Params
{
    PxU32 records,pairs,capacity,rowSize;
    PxU32 stage,entries,level,parent,layoutMode;
    float clusterBias;
};
MeshRecord point(const PxVec3& v,PxU32 w)
{
    MeshRecord r;
    PxMemCopy(&r,&v,sizeof(v));
    r.w=w;
    return r;
}
PxU32 groups(PxU32 n) { return n/32+PxU32(n%32!=0); }
}

bool TriangleMeshes::append(const PxConvexMesh& hull,PxU32& base)
{
    ConvexHulls packed;
    if(!packed.collect(&hull)) return false;
    base=size();
    if(packed.size()>PX_MAX_U32/sizeof(MeshRecord)-base || !records.resize(base+packed.size())) return false;
    packed.copyTo(records.begin()+base);
    return true;
}

bool TriangleMeshes::append(const PxHeightField& field,PxU32& base)
{
    // One native sample per word. Keep the tessellation bit and both
    // materials, including holes. The device reconstructs only queried cells.
    static_assert(sizeof(PxHeightFieldSample)==4 && offsetof(PxHeightFieldSample,height)==0 &&
                  offsetof(PxHeightFieldSample,materialIndex0)==2 && offsetof(PxHeightFieldSample,materialIndex1)==3 &&
                  PxHeightFieldMaterial::eHOLE==127,"heightfield sample format");
    const PxU32 rows=field.getNbRows(),cols=field.getNbColumns();
    const PxU64 count=PxU64(rows)*cols;
    // Two triangles per cell, with the high two key bits used for classification.
    if(rows<2 || cols<2 || count>(1u<<29) || field.getFormat()!=PxHeightFieldFormat::eS16_TM) return false;
    const PxU32 n=PxU32(count),blocks=(n+3)/4,first=size();
    if(first>PX_MAX_U32-1-blocks || !records.resize(first+1+blocks)) return false;
    records[first]={0x48460001u,rows,cols,n};
    records[first+blocks]={};
    if(field.saveCells(records.begin()+first+1,n*4)!=n*4) return false;
    base=first;
    return true;
}

// Build a static permutation when packing topology. In Gu's unordered
// BV4 walk a rejected node removes a subsequence without reordering any
// survivors. No queries, transforms or contact decisions are made here.
static bool editRanks(const Gu::TriangleMesh& m,PxArray<PxU32>& rank)
{
    const PxU32 n=m.getNbTrianglesFast();
    if(!rank.reserve(n)) return false;
    rank.resize(n,PX_MAX_U32);
    if(m.getMidphaseID()!=PxMeshMidPhase::eBVH34) return true;
    const auto& tree=static_cast<const Gu::BV4TriangleMesh&>(m).getBV4Tree();
    if(!tree.mNodes)
    {
        for(PxU32 i=0;i<n;i++) rank[i]=i;
        return true;
    }
    // Both swizzled layouts end each four-child slab with four data words.
    const PxU32 stride=tree.mQuantized ? sizeof(Gu::BVDataPackedQ) : sizeof(Gu::BVDataPackedNQ);
    const auto* bytes=reinterpret_cast<const PxU8*>(tree.mNodes);
    PxArray<PxU32> stack;
    if(!stack.reserve(tree.mNbNodes/4+1)) return false;
    stack.pushBack(tree.mInitData);
    PxU32 cursor=0,visited=0;
    while(!stack.empty())
    {
        const PxU32 code=stack.popBack(),base=Gu::getChildOffset(code),type=Gu::getChildType(code);
        if(++visited>tree.mNbNodes/4 || type>2 || (base&3) || base>tree.mNbNodes-4) return false;
        PxU32 data[4];
        PxMemCopy(data,bytes+size_t(base+4)*stride-sizeof(data),sizeof(data));
        for(PxU32 j=type+2;j>0;j--)
        {
            const PxU32 word=data[j-1];
            if(!(word&1))
            {
                if(stack.size()>=tree.mNbNodes/4) return false;
                stack.pushBack(word);
                continue;
            }
            const PxU32 first=word>>5,count=(word>>1)&15;
            if(!count || first>=n || count>n-first) return false;
            for(PxU32 k=first;k<first+count;k++)
            {
                if(rank[k]!=PX_MAX_U32) return false;
                rank[k]=cursor++;
            }
        }
    }
    return cursor==n;
}

bool TriangleMeshes::append(const PxTriangleMesh& mesh,PxU32& base)
{
    const Gu::TriangleMesh& m=static_cast<const Gu::TriangleMesh&>(mesh);
    const Gu::BV32Tree* tree=m.mGRB_BV32Tree;
    const PxU32 nv=m.getNbVerticesFast(),nt=m.getNbTrianglesFast();
    if(!nv || !nt || !tree || !tree->mPackedNodes || !tree->mNbPackedNodes || !m.mGRB_triIndices ||
       !m.mGRB_triAdjacencies || !m.mGRB_faceRemap || !m.getVerticesFast()) return false;
    const PxU32 nn=tree->mNbPackedNodes;
    PxU64 slots=0;
    for(PxU32 i=0;i<nn;i++)
    {
        const PxU32 count=tree->mPackedNodes[i].mNbNodes;
        if(!count || count>32) return false;
        slots+=count;
    }
    const PxU64 required=1+PxU64(nn)+2*slots+nv+3*PxU64(nt)+(3*PxU64(nt)+3)/4;
    if(required+size()>PX_MAX_U32/sizeof(MeshRecord)) return false;
    const PxU32* starts=m.mAccumulatedTrianglesRef;
    const PxU32* refs=m.mTrianglesReferences;
    if(!starts || !refs || starts[0] || m.mNbTrianglesReferences!=3*nt) return false;
    // Validate a rooted tree and an exact partition of triangle ids before
    // appending. In particular, overlapping leaves cannot duplicate contacts.
    PxArray<PxU8> seen;
    PxArray<PxU16> depth;
    if(!seen.reserve(nn+nt) || !depth.reserve(nn)) return false;
    seen.resize(nn+nt,PxU8(0));
    // The SDK's <=32 triangle fast path leaves mDepth uninitialized.
    // Derive it from child links for both cooked and deserialized trees.
    depth.resize(nn,PxU16(0));
    seen[0]=1;
    for(PxU32 i=0;i<nn;i++)
    {
        const Gu::BV32DataPacked& node=tree->mPackedNodes[i];
        if(!seen[i] || depth[i]>=320) return false;
        for(PxU32 j=0;j<node.mNbNodes;j++)
        {
            const PxVec3 lo=node.mMin[j].getXYZ(),hi=node.mMax[j].getXYZ();
            if(!lo.isFinite() || !hi.isFinite() || lo.x>hi.x || lo.y>hi.y || lo.z>hi.z) return false;
            if(node.isLeaf(j))
            {
                const PxU32 start=node.getPrimitiveStartIndex(j),n=node.getNbReferencedPrimitives(j);
                if(!n || n>32 || start>=nt || n>nt-start) return false;
                for(PxU32 k=0;k<n;k++) if(seen[nn+start+k]++) return false;
            }
            else
            {
                const PxU32 child=node.getChildOffset(j);
                if(child<=i || child>=nn || seen[child]++) return false;
                depth[child]=PxU16(depth[i]+1);
            }
        }
    }
    const PxU16* small=m.has16BitIndices() ? static_cast<const PxU16*>(m.mGRB_triIndices) : NULL;
    const PxU32* large=static_cast<const PxU32*>(m.mGRB_triIndices);
    const PxVec3* vertices=m.getVerticesFast();
    for(PxU32 i=0;i<nv;i++)
    {
        const PxU32 end=i+1==nv ? 3*nt : starts[i+1];
        if(!vertices[i].isFinite() || starts[i]>end || end>3*nt) return false;
        for(PxU32 j=starts[i];j<end;j++) if(refs[j]>=nt) return false;
    }
    for(PxU32 i=0;i<nt;i++)
    {
        if(!seen[nn+i] || m.mGRB_faceRemap[i]>=nt) return false;
        for(PxU32 j=3*i;j<3*i+3;j++) if((small ? small[j] : large[j])>=nv) return false;
    }
    PxArray<PxU32> rank;
    if(!editRanks(m,rank)) return false;
    for(PxU32 i=0;i<nt;i++)
    {
        PxU8& unique=seen[nn+m.mGRB_faceRemap[i]];
        if(!unique) return false;
        unique=0;
    }
    const PxU32 pos=size(),verts=1+nn+2*PxU32(slots);
    if(!records.reserve(pos+PxU32(required))) return false;
    records.pushBack({nn,nv,nt,verts});
    PxU32 offset=1+nn;
    for(PxU32 i=0;i<nn;i++)
    {
        const PxU32 count=tree->mPackedNodes[i].mNbNodes;
        records.pushBack({offset,count,0,0});
        offset+=count*2;
    }
    for(PxU32 i=0;i<nn;i++)
    {
        const Gu::BV32DataPacked& node=tree->mPackedNodes[i];
        for(PxU32 j=0;j<node.mNbNodes;j++)
        {
            const PxU32 code=node.isLeaf(j) ? node.mData[j] : (node.getChildOffset(j)<<1);
            // A particle traverses this hierarchy independently. Return
            // links avoid a per-lane stack and preserve the full tree depth.
            if(!node.isLeaf(j))
            {
                MeshRecord& child=records[pos+1+node.getChildOffset(j)];
                child.z=i;
                child.w=j+1;
            }
            records.pushBack(point(node.mMin[j].getXYZ(),code));
            records.pushBack(point(node.mMax[j].getXYZ(),0));
        }
    }
    for(PxU32 i=0;i<nv;i++) records.pushBack(point(vertices[i],starts[i]));
    const PxU16* materials=m.getMaterials();
    const PxU32* remap=m.getFaceRemap();
    const PxU8* adjacency=static_cast<const PxU8*>(m.mGRB_triAdjacencies);
    for(PxU32 i=0;i<nt;i++)
    {
        const PxU32 face=m.mGRB_faceRemap[i];
        const PxU32 j=3*i;
        records.pushBack({small ? PxU32(small[j]) : large[j],small ? PxU32(small[j+1]) : large[j+1],
                          small ? PxU32(small[j+2]) : large[j+2],face});
        MeshRecord adj;
        PxMemCopy(&adj,adjacency+i*16,16);
        records.pushBack(adj);
        records.pushBack({materials ? PxU32(materials[face]) : 0u,remap ? remap[face] : PX_MAX_U32,
                          rank[face]==PX_MAX_U32 ? i : rank[face],0});
    }
    for(PxU32 i=0;i<3*nt;i+=4)
    {
        MeshRecord ref={};
        PxMemCopy(&ref,refs+i,PxMin(4u,3*nt-i)*sizeof(PxU32));
        records.pushBack(ref);
    }
    base=pos;
    return true;
}

VkDeviceSize MeshStream::scratchBytes() const
{
    VkDeviceSize entries=pairs;
    for(PxU32 n=pairs;n>32;) { n=groups(n); entries+=n; }
    return sizeof(MeshStatus)+(entries+PxU32(polytopes)+(withContacts ? capacity : 0))*sizeof(MeshRange);
}
bool MeshMidphase::init()
{
    static const PxU32 code[]={
#include "MeshMidphase.inl"
    };
    static const PxU32 sphereCode[]={
#include "SphereMesh.inl"
    };
    static const PxU32 polyCode[]={
#include "PolyMesh.inl"
    };
    static const PxU32 postCode[]={
#include "MeshPost.inl"
    };
    static const PxU32 mergeCode[]={
#include "SphereMerge.inl"
    };
    static const PxU32 refreshCode[]={
#include "SphereRefresh.inl"
    };
    static const PxU32 reportCode[]={
#include "SphereFinish.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) &&
           sphere.create(sphereCode,sizeof(sphereCode),sizeof(Params),4) &&
           poly.create(polyCode,sizeof(polyCode),sizeof(Params),4) &&
           post.create(postCode,sizeof(postCode),sizeof(Params),4) &&
           merge.create(mergeCode,sizeof(mergeCode),sizeof(Params),4) &&
           refresh.create(refreshCode,sizeof(refreshCode),sizeof(Params),4) &&
           changes.init() && reports.create(reportCode,sizeof(reportCode),sizeof(Params),4);
}
bool MeshMidphase::record(VkCommandBuffer target,const MeshStream& s)
{
    const Buffer* buffers[]={&s.geometry,&s.queries,&s.scratch,&s.candidates};
    const auto& history=s.previous;
    if((s.withAnchors && !s.withContacts) || (s.polytopes && !s.withAnchors)) return false;
    if(history.buffer)
    {
        const auto& prior=*history.buffer;
        if(!s.withContacts || !history.pairs || !prior.handle || history.offset%16 ||
           (history.withAnchors && history.offset<VkDeviceSize(history.pairs)*24*sizeof(TgsVector)) ||
           prior.size>ctx.properties.limits.maxStorageBufferRange || history.offset>prior.size ||
           (history.reportStride && history.reportStride!=sizeof(SphereReport) &&
            history.reportStride!=sizeof(PaddedMeshReport)) ||
           history.pairs>(prior.size-history.offset)/(sizeof(SphereManifold)+history.reportStride)) return false;
        for(const auto* b:buffers) if(b->handle==prior.handle) return false;
    }
    else if(history.pairs || history.offset || history.reportStride || history.withAnchors) return false;
    if(s.materials)
    {
        if(!s.withContacts || !s.materialCount || !s.materials->handle ||
           s.materials->size>ctx.properties.limits.maxStorageBufferRange ||
           s.materials->size<VkDeviceSize(s.materialCount)*sizeof(PrimitiveMaterial) ||
           (history.buffer && history.buffer->handle==s.materials->handle)) return false;
        for(const auto* b:buffers) if(b->handle==s.materials->handle) return false;
    }
    else if(s.materialCount) return false;
    if(s.changes)
    {
        if(!s.withContacts || !s.changes->handle || s.changes->size<ContactChanges::bytes(s.pairs) ||
           s.changes->size>ctx.properties.limits.maxStorageBufferRange ||
           (history.buffer && s.changes->handle==history.buffer->handle) ||
           (s.materials && s.changes->handle==s.materials->handle)) return false;
        for(const auto* b:buffers) if(b->handle==s.changes->handle) return false;
    }
    if(!target || !s.scratch.handle || s.scratch.size<s.scratchBytes()) return false;
    if(s.withContacts && (!PxIsFinite(s.toleranceLength) || s.toleranceLength<=0)) return false;
    if(s.pairs && (!s.records || s.geometry.size<VkDeviceSize(s.records)*16 ||
       s.queries.size<VkDeviceSize(s.pairs)*sizeof(MeshQuery) ||
       s.candidates.size<s.candidateBytes() || (s.withContacts && !s.scratch.indirect))) return false;
    for(PxU32 i=0;i<4;i++)
    {
        if(s.pairs && (!buffers[i]->handle || !buffers[i]->size ||
                       buffers[i]->size>ctx.properties.limits.maxStorageBufferRange)) return false;
        for(PxU32 j=0;j<i;j++)
            if(buffers[i]->handle && buffers[i]->handle==buffers[j]->handle) return false;
    }
    VkMemoryBarrier dep={};
    dep.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    const auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    dep.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    dep.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|copy|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,copy,0,1,&dep,0,NULL,0,NULL);
    vkCmdFillBuffer(target,s.scratch.handle,0,sizeof(MeshStatus),0);
    if(!s.pairs && s.changes) vkCmdFillBuffer(target,s.changes->handle,0,sizeof(ContactChangeHeader),0);
    dep.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,compute|copy,compute,0,1,&dep,0,NULL,0,NULL);
    if(!s.pairs) return true;
    const PxU32 historyBase=PxU32(history.offset/16);
    const Buffer* cacheBuffers[]={history.buffer ? history.buffer : &s.geometry,&s.queries,&s.scratch,&s.candidates};
    const PxU32 pairRows=(s.pairs+65534)/65535,pairWidth=(s.pairs+pairRows-1)/pairRows;
    dep.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    auto report=[&](PxU32 stage)
    {
        reports.bind(target);
        const Params params={s.records,s.pairs,s.capacity,pairWidth,stage,s.materialCount,
            meshReportBytes(s.averagePoint)/16,meshForcesOffset(s.averagePoint)/16,s.mode(),0.f};
        vkCmdPushConstants(target,reports.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,pairWidth,pairRows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    };
    if(s.materials)
    {
        const Buffer* inputs[]={s.materials,&s.queries,&s.scratch,&s.candidates};
        reports.updateBindings(inputs,4);
        report(7);
    }
    if(history.buffer)
    {
        refresh.updateBindings(cacheBuffers,4);
        refresh.bind(target);
        const Params params={s.records,s.pairs,s.capacity,pairWidth,6,history.pairs,PxU32(history.withAnchors),historyBase,s.mode(),0.f};
        vkCmdPushConstants(target,refresh.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,pairWidth,pairRows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    }
    updateBindings(buffers,4);
    bind(target);
    auto dispatch=[&](PxU32 stage,PxU32 n,PxU32 level,PxU32 parent)
    {
        const PxU32 jobs=stage==0 || stage==3 ? n : groups(n);
        const PxU32 rows=(jobs+65534)/65535,width=(jobs+rows-1)/rows;
        const PxU32 entries=stage==0 || stage==3 ? history.pairs : n;
        const Params params={s.records,s.pairs,s.capacity,width,stage,entries,level,parent,s.mode(),1e-3f*s.toleranceLength};
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatch(target,width,rows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
    };
    dispatch(0,s.pairs,2,0);
    PxU32 counts[7]={s.pairs},levels[7]={2},depth=0;
    while(counts[depth]>32)
    {
        const PxU32 next=levels[depth]+counts[depth];
        dispatch(1,counts[depth],levels[depth],next);
        counts[depth+1]=groups(counts[depth]);
        levels[++depth]=next;
    }
    dispatch(1,counts[depth],levels[depth],0);
    while(depth)
    {
        --depth;
        dispatch(2,counts[depth],levels[depth],levels[depth+1]);
    }
    const PxU32 table=s.withContacts ? PxU32(s.scratchBytes()/sizeof(MeshRange))-s.capacity : 0;
    dispatch(3,s.pairs,2,table);
    if(s.withContacts)
    {
        dep.dstAccessMask=VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(target,compute,VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,0,1,&dep,0,NULL,0,NULL);
        sphere.updateBindings(buffers,4);
        sphere.bind(target);
        const Params params={s.records,s.pairs,s.capacity,65535,4,0,table,0,s.mode(),0.f};
        vkCmdPushConstants(target,sphere.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatchIndirect(target,s.scratch.handle,offsetof(MeshStatus,groupsX));
        dep.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        // The hash entries share a buffer with the indirect arguments.
        dep.dstAccessMask|=VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(target,compute,compute|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,0,1,&dep,0,NULL,0,NULL);
        if(s.polytopes)
        {
            poly.updateBindings(buffers,4);
            poly.bind(target);
            vkCmdPushConstants(target,poly.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
            vkCmdDispatchIndirect(target,s.scratch.handle,VkDeviceSize(table-1)*sizeof(MeshRange));
            vkCmdPipelineBarrier(target,compute,compute|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,0,1,&dep,0,NULL,0,NULL);
        }
        post.updateBindings(buffers,4);
        post.bind(target);
        vkCmdPushConstants(target,post.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
        vkCmdDispatchIndirect(target,s.scratch.handle,offsetof(MeshStatus,groupsX));
        dep.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
        merge.updateBindings(cacheBuffers,4);
        merge.bind(target);
        const Params patchParams={s.records,s.pairs,s.capacity,pairWidth,5,history.pairs,table,historyBase,s.mode(),1e-5f*s.toleranceLength};
        vkCmdPushConstants(target,merge.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(patchParams),&patchParams);
        vkCmdDispatch(target,pairWidth,pairRows,1);
        vkCmdPipelineBarrier(target,compute,compute,0,1,&dep,0,NULL,0,NULL);
        if(s.materials) report(8);
        if(s.changes) changes.record(target,s);
    }
    return true;
}
} }
