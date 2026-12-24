// SPDX-License-Identifier: Apache-2.0
#include "SurfaceVolumeContacts.h"
#include "NpDeformableSurface.h"
#include "NpDeformableVolume.h"
#include "GuTetrahedronMesh.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
void barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}
SurfaceVolumeContacts::~SurfaceVolumeContacts()
{
    for(auto& b:batches) b.model.destroy(ctx.device);
    rows.destroy(ctx.device);
    delta.destroy(ctx.device);
    metadata.destroy(ctx.device);
    report.destroy(ctx.device);
}
bool SurfaceVolumeContacts::allocate(Buffer& b,PxU64 bytes,bool host)
{
    if(bytes<=b.size) return true;
    Buffer next;
    if(!next.create(ctx,bytes,host,&b==&rows)) return false;
    b.destroy(ctx.device);
    b=next;
    return true;
}
bool SurfaceVolumeContacts::pack(Batch& batch,const VolumePairs::Body& b)
{
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(b.actor->getCollisionMesh());
    const auto& sim=*static_cast<const Gu::TetrahedronMesh*>(b.actor->getSimulationMesh());
    const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(b.actor->getDeformableVolumeAuxData());
    const auto* ids=sim.getTetrahedrons();
    const auto* materials=sim.getMaterials();
    const auto* ends=aux.mTetsAccumulatedRemapColToSim;
    const auto* entries=aux.mTetsRemapColToSim;
    if(!ids || !mesh.mGRB_tetraSurfaceHint || !aux.matchesCollision(mesh) || !ends ||
       !entries || ends[b.faces-1]!=b.entries) return false;
    // VolumeMapping.slangh expects simulation tetrahedra, a friction
    // value per tetrahedron, then the cooked collision-to-simulation CSR.
    const PxU64 words=5ull*b.tets+b.faces+b.entries;
    if(!allocate(batch.model,4*(words+b.faces),true)) return false;
    auto* ptr=static_cast<PxU32*>(batch.model.mapped);
    for(PxU32 j=0;j<4*b.tets;++j)
    {
        ptr[j]=sim.has16BitIndices()?static_cast<const PxU16*>(ids)[j]:static_cast<const PxU32*>(ids)[j];
        if(ptr[j]>=b.vertices) return false;
    }
    for(PxU32 j=0;j<b.tets;++j)
    {
        const PxU32 index=materials?materials[j]:0;
        if(index>=b.count || !PxIsFinite(b.materials[index].friction) || b.materials[index].friction<0) return false;
        std::memcpy(ptr+4*b.tets+j,&b.materials[index].friction,4);
    }
    for(PxU32 j=0;j<b.faces;++j)
    {
        if(ends[j]>b.entries || (j && ends[j]<ends[j-1])) return false;
        ptr[5*b.tets+j]=ends[j];
        ptr[words+j]=mesh.mGRB_tetraSurfaceHint[j];
    }
    for(PxU32 j=0;j<b.entries;++j)
    {
        if(entries[j]>=b.tets) return false;
        ptr[5*b.tets+b.faces+j]=entries[j];
    }
    return true;
}

bool SurfaceVolumeContacts::prepare(VkCommandBuffer cmd,const SurfaceLinks::Body* ss,PxU32 count,PxU32 n,float step,
                                   Buffer& state,Buffer& status,const VolumePairs::Body* vv,PxU32 nv,
                                   const PxArray<SurfaceVolumePair>& pairs,PxU32 capacity)
{
    vertices=n;
    dt=step;
    PxU32 maxFaces=0,maxFilters=0;
    PxArray<PxArray<VolumeFilterPair>> filters;
    if(!filters.resize(pairs.size())) return false;
    PxU64 possible=0;
    if(batches.size()<nv && !batches.resize(nv,Batch{})) return false;
    for(auto& b:batches) b.active=false;
    for(const auto& pair:pairs)
    {
        const PxU32 v=pair.volume->vulkan().batchIndex,s=pair.surface->vulkan().linkIndex;
        if(v>=nv || vv[v].actor!=pair.volume || s>=count || ss[s].actor!=pair.surface) return false;
        maxFaces=PxMax(maxFaces,vv[v].faces);
        possible=PxMin<PxU64>(capacity,possible+PxU64(vv[v].faces)*pair.surface->vulkan().vertices);
        auto& slice=filters[PxU32(&pair-pairs.begin())];
        if(!collectMixedFilters(*pair.surface,*pair.volume,slice)) return false;
        maxFilters=PxMax(maxFilters,slice.size());
        batches[v].active=true;
    }
    // The global append stream never requires one scene-sized allocation
    // per actor. Per-volume indirect descriptors point into disjoint slices.
    const PxU64 base=1ull+2ull*nv;
    const PxU64 positions=base+5*possible,friction=positions+n,masks=friction+(n+3)/4;
    const PxU64 filterBase=masks+(maxFaces+3ull)/4;
    if(!allocate(rows,16*(filterBase+(maxFilters+1ull)/2)) || !allocate(delta,16ull*(1+2ull*n)) ||
       !allocate(metadata,4ull*n,true) || !allocate(report,16,true)) return false;
    auto* values=static_cast<float*>(metadata.mapped);
    for(PxU32 i=0;i<count;++i)
    {
        const auto& body=ss[i];
        if(!body.contact || body.base>n || body.actor->vulkan().vertices>n-body.base) return false;
        for(PxU32 j=0;j<body.actor->vulkan().vertices;++j) values[body.base+j]=body.contact[2*j];
    }
    static const PxU32 findCode[]={
#include "SurfaceVolumeFind.inl"
    };
    static const PxU32 solveCode[]={
#include "SurfaceVolumeSolve.inl"
    };
    static const PxU32 applyCode[]={
#include "SurfaceLinks.inl"
    };
    struct Apply { PxU32 n,count,row,stage; float dt; };
    if(!apply.pipeline && !apply.create(applyCode,sizeof(applyCode),sizeof(Apply),4)) return false;
    if(queries.size()<nv)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(nv,VK_NULL_HANDLE) || !find.create(findCode,sizeof(findCode),sizeof(Find),4,next.begin(),nv))
            return false;
        queries.swap(next);
    }
    if(sets.size()<3*nv)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(3*nv,VK_NULL_HANDLE) || !solve.create(solveCode,sizeof(solveCode),sizeof(Solve),4,next.begin(),3*nv))
            return false;
        sets.swap(next);
    }
    const Buffer* application[]={&state,&metadata,&delta,&status};
    apply.updateBindings(application,4);
    barrier(cmd);
    vkCmdFillBuffer(cmd,delta.handle,0,16ull*(1+2ull*n),0);
    vkCmdFillBuffer(cmd,rows.handle,0,16,0);
    const VkBufferCopy x={0,16*positions,16ull*n},f={0,16*friction,4ull*n};
    vkCmdCopyBuffer(cmd,state.handle,rows.handle,1,&x);
    vkCmdCopyBuffer(cmd,metadata.handle,rows.handle,1,&f);
    for(PxU32 i=0;i<nv;++i)
    {
        auto& batch=batches[i];
        if(!batch.active) continue;
        const auto& b=vv[i];
        if(!pack(batch,b)) return false;
        const auto& tree=*b.tree;
        const Buffer* inputs[]={&tree.topology(),&tree.boxes(),b.next,&rows};
        find.updateBindings(inputs,4,queries[i]);
        const Buffer* mapping[]={&batch.model,b.next,b.work,&rows};
        const Buffer* response[]={&state,b.work,b.work,&rows};
        const Buffer* scatter[]={&state,b.work,&delta,&rows};
        solve.updateBindings(mapping,4,sets[3*i]);
        solve.updateBindings(response,4,sets[3*i+1]);
        solve.updateBindings(scatter,4,sets[3*i+2]);
        const VkBufferCopy hints={4*(5ull*b.tets+b.faces+b.entries),16*masks,4ull*b.faces};
        barrier(cmd);
        vkCmdCopyBuffer(cmd,batch.model.handle,rows.handle,1,&hints);
        barrier(cmd);
        Find p={b.vertices,b.collision,b.faces,tree.nodeCount(),tree.slotCount(),0,0,0,0,1+2*i,
                PxU32(possible),PxU32(base),PxU32(positions),PxU32(friction),PxU32(masks),0.f,0.f,PxU32(filterBase),0};
        find.bind(cmd,queries[i]);
        auto dispatch=[&](PxU32 num) {
            const PxU32 groups=(num+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
            p.row=width*128;
            vkCmdPushConstants(cmd,find.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(cmd,width,height,1);
            barrier(cmd);
        };
        for(const auto& pair:pairs)
        {
            if(pair.volume!=b.actor) continue;
            const auto& surface=ss[pair.surface->vulkan().linkIndex];
            p.first=surface.base;
            p.count=surface.actor->vulkan().vertices;
            p.distance=b.distance+surface.actor->getShape()->getContactOffset();
            p.thickness=b.actor->getShape()->getRestOffset()+surface.actor->getShape()->getRestOffset();
            if(!PxIsFinite(p.distance) || !PxIsFinite(p.thickness) || p.distance<0.f) return false;
            const auto& slice=filters[PxU32(&pair-pairs.begin())];
            p.maskCount=slice.size();
            // Dispatches consume the same scratch range in order. Avoid a
            // Cartesian mask or one allocation per pair.
            for(PxU32 j=0;j<p.maskCount;)
            {
                const PxU32 chunk=PxMin(8192u,p.maskCount-j);
                vkCmdUpdateBuffer(cmd,rows.handle,16*filterBase+8ull*j,8ull*chunk,slice.begin()+j);
                j+=chunk;
            }
            if(p.maskCount) barrier(cmd);
            dispatch(p.count);
        }
        p.stage=1;
        dispatch(1);
        batch.params={b.vertices,b.tets,b.faces,b.entries,0,n,p.header,p.contacts,0};
        process(cmd,i,0);
        process(cmd,i,1);
    }
    const VkBufferCopy copy={0,0,16};
    vkCmdCopyBuffer(cmd,rows.handle,report.handle,1,&copy);
    barrier(cmd);
    return true;
}

void SurfaceVolumeContacts::process(VkCommandBuffer cmd,PxU32 i,PxU32 stage)
{
    Solve p=batches[i].params;
    p.stage=stage;
    if(stage==3) p.n=vertices;
    solve.bind(cmd,sets[3*i+(stage==0?0:stage==3?2:1)]);
    vkCmdPushConstants(cmd,solve.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatchIndirect(cmd,rows.handle,16ull*(p.header+1));
    barrier(cmd);
}
void SurfaceVolumeContacts::project(VkCommandBuffer cmd)
{
    barrier(cmd);
    for(PxU32 i=0;i<batches.size();++i)
        if(batches[i].active)
        {
            process(cmd,i,2);
            process(cmd,i,3);
        }
    const PxU32 groups=(vertices+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    struct Apply { PxU32 n,count,row,stage; float dt; };
    const Apply p={vertices,0,width*128,2,dt};
    apply.bind(cmd);
    vkCmdPushConstants(cmd,apply.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(cmd,width,height,1);
    barrier(cmd);
}
bool SurfaceVolumeContacts::validate(PxU32& error) const
{
    error=static_cast<const PxU32*>(report.mapped)[0];
    return !error;
}
} }
