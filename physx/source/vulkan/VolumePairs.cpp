// SPDX-License-Identifier: Apache-2.0
#include "VolumePairs.h"
#include "NpDeformableVolume.h"
#include "GuTetrahedronMesh.h"
#include <cstring>
#include <algorithm>
#include <initializer_list>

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
void copy(VkCommandBuffer cmd,const Buffer& from,PxU64 start,const Buffer& to,PxU64 dst,PxU64 bytes)
{
    const VkBufferCopy region={start,dst,bytes};
    vkCmdCopyBuffer(cmd,from.handle,to.handle,1,&region);
}
}

VolumePairs::~VolumePairs()
{
    for(auto* b:{&model,&data,&state,&work,&contacts,&upload}) b->destroy(device);
}
void VolumePairs::complete()
{
    upload.destroy(device);
    dirty=false;
}

// Flatten only cooked indices and material properties on the host. Collision
// positions, inverse masses and all iterative solver fields stay on device.
bool VolumePairs::stage(Body* bodies,PxU32 count)
{
    const PxU64 bytes=model.size+(count==1?0:data.size-16ull*p.m);
    if(upload.handle && upload.size!=bytes) upload.destroy(device);
    if(!upload.handle && !upload.create(ctx,bytes,true)) return false;
    auto* indices=static_cast<PxU32*>(upload.mapped);
    auto* friction=indices+4*p.tets;
    auto* ends=friction+p.tets;
    auto* list=ends+p.collisionTets;
    auto* bases=list+p.entries;
    auto* faces=bases+p.collisionTets;
    auto* rigidMasks=faces+4*p.collisionTets;
    for(PxU32 i=0;i<rigidFilters.size();++i) rigidMasks[i]=rigidFilters[i].face;
    auto* owners=rigidMasks+rigidFilters.size();
    auto* masks=count==1?nullptr:owners+p.m;
    PxU32 cursor=0;
    for(PxU32 k=0;k<count;++k)
    {
        const auto& b=bodies[k];
        const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(b.actor->getCollisionMesh());
        const auto& sim=*static_cast<const Gu::TetrahedronMesh*>(b.actor->getSimulationMesh());
        const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(b.actor->getDeformableVolumeAuxData());
        const auto* ids=sim.getTetrahedrons();
        const auto* slots=sim.getMaterials();
        const auto* offsets=aux.mTetsAccumulatedRemapColToSim;
        if(!ids || !offsets || offsets[b.faces-1]!=b.entries || !aux.mTetsRemapColToSim ||
           !aux.mCollisionSurfaceVertsHint || !aux.mCollisionSurfaceVertToTetRemap ||
           !mesh.mGRB_tetraSurfaceHint || !aux.matchesCollision(mesh)) return false;
        for(PxU32 i=0;i<4*b.tets;++i)
        {
            PxU32 v=sim.has16BitIndices()?static_cast<const PxU16*>(ids)[i]:static_cast<const PxU32*>(ids)[i];
            if(v>=b.vertices) return false;
            indices[4*b.tetBase+i]=b.vertexBase+v;
        }
        for(PxU32 i=0;i<b.tets;++i)
        {
            const PxU32 slot=slots?slots[i]:0;
            if(slot>=b.count || !PxIsFinite(b.materials[slot].friction) || b.materials[slot].friction<0) return false;
            std::memcpy(friction+b.tetBase+i,&b.materials[slot].friction,4);
        }
        const auto* collision=mesh.getGpuTetrahedrons();
        if(!collision) return false;
        for(PxU32 i=0;i<4*b.faces;++i)
        {
            PxU32 v=mesh.has16BitIndices()?static_cast<const PxU16*>(collision)[i]:static_cast<const PxU32*>(collision)[i];
            if(v>=b.collision) return false;
            faces[4*b.faceBase+i]=b.collisionBase+v;
        }
        if(!markStaticFilters(*b.actor,faces+4*b.faceBase)) return false;
        for(PxU32 i=0;i<b.faces;++i)
        {
            if(offsets[i]>b.entries || (i && offsets[i]<offsets[i-1])) return false;
            if(!mesh.mGRB_tetraSurfaceHint[i]) faces[4*(b.faceBase+i)]|=0x40000000u;
            if(masks) masks[b.faceBase+i]=mesh.mGRB_tetraSurfaceHint[i];
            ends[b.faceBase+i]=cursor+offsets[i];
            bases[b.faceBase+i]=b.tetBase;
        }
        for(PxU32 i=0;i<b.entries;++i)
        {
            const auto local=aux.mTetsRemapColToSim[i];
            if(local>=b.tets) return false;
            list[cursor++]=b.tetBase+local;
        }
        if(count==1) continue;
        for(PxU32 i=0;i<b.collision;++i)
        {
            PxU32 owner=PX_MAX_U32;
            if(aux.mCollisionSurfaceVertsHint[i])
            {
                owner=aux.mCollisionSurfaceVertToTetRemap[i];
                if(owner>=b.faces) return false;
                owner+=b.faceBase;
            }
            owners[b.collisionBase+i]=owner;
        }
    }
    if(masks && !filters.empty()) std::memcpy(masks+p.collisionTets,filters.begin(),8ull*filters.size());
    return cursor==p.entries;
}

void VolumePairs::gather(VkCommandBuffer target,Body* bodies,PxU32 count,bool initial)
{
    barrier(target);
    for(PxU32 k=0;k<count;++k)
    {
        const auto& b=bodies[k];
        const PxU64 length=16ull*b.vertices,offset=16ull*b.vertexBase;
        if(initial)
        {
            copy(target,*b.next,2*length,data,16ull*b.collisionBase,16ull*b.collision);
            copy(target,*b.next,2*length,state,32ull*p.n+16ull*b.collisionBase,16ull*b.collision);
        }
        if(initial || !p.tgs) copy(target,*b.next,0,state,offset,length);
        copy(target,*b.work,16,work,16+offset,length);
        if(initial) continue;
        if(!p.tgs) copy(target,*b.next,length,state,16ull*p.n+offset,length);
        // Seed with all contributions from self contact. Cross-body
        // corrections must be averaged in the same pass.
        copy(target,*b.work,16+length,work,16+16ull*p.n+offset,length);
    }
    barrier(target);
}

bool VolumePairs::prepare(VkCommandBuffer target,Body* bodies,PxU32 count,const PxArray<Edge>& edges,
                          PxU32 capacity,const VolumeTime& time,PxArray<VolumeRigid::Shape>& shapes,PxU32 rigidCapacity,VolumeIsland* island)
{
    if(!count || !bodies || (edges.empty() && shapes.empty())) return false;
    PxU64 n=0,t=0,m=0,c=0,entries=0,potential=0;
    for(PxU32 k=0;k<count;++k)
    {
        auto& b=bodies[k];
        dirty|=b.changed;
        b.vertexBase=PxU32(n);
        b.tetBase=PxU32(t);
        b.collisionBase=PxU32(m);
        b.faceBase=PxU32(c);
        b.actor->vulkan().collisionBase=b.collisionBase;
        b.actor->vulkan().faceBase=b.faceBase;
        n+=b.vertices;
        t+=b.tets;
        m+=b.collision;
        c+=b.faces;
        entries+=b.entries;
        if(n>PX_MAX_U32 || t>PX_MAX_U32 || m>0x3fffffffu || c>PX_MAX_U32 || entries>PX_MAX_U32) return false;
    }
    for(const auto& edge:edges)
    {
        if(edge.a>=count || edge.b>=count || edge.a==edge.b) return false;
        potential+=PxU64(bodies[edge.a].collision)+bodies[edge.b].collision;
    }
    const PxU32 slots=PxU32(PxMax(PxU64(1),PxMin(PxU64(capacity),potential)));
    const float step=time.dt/float(time.positionIterations?time.positionIterations:1);
    p={PxU32(n),PxU32(t),PxU32(m),PxU32(c),PxU32(entries),0,0,time.positionIterations?1u:0u,
       0,0,step,time.velocityScale/step,slots};
    const auto allocate=[&](Buffer& dst,PxU64 bytes){
        if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
        if(dst.handle && dst.size==bytes) return true;
        if(&dst==&data || &dst==&model) dirty=true;
        Buffer fresh;
        if(!fresh.create(ctx,bytes,false)) return false;
        dst.destroy(device);
        dst=fresh;
        return true;
    };
    if(dirty)
    {
        filters.clear();
        for(PxU32 k=0;k<count;++k)
            if(!collectVolumeFilters(*bodies[k].actor,filters,p.collisionTets)) return false;
        if(!sortVolumeFilters(filters)) return false;
        rigidFilters.clear();
        for(PxU32 k=0;k<count;++k)
            if(!collectRigidFilters(*bodies[k].actor,rigidFilters)) return false;
        if(!rigidFilters.empty())
        {
            std::sort(rigidFilters.begin(),rigidFilters.end());
            auto* end=std::unique(rigidFilters.begin(),rigidFilters.end(),[](RigidFilterPair a,RigidFilterPair b) {
                return a.actor==b.actor && a.face==b.face;
            });
            if(!rigidFilters.resize(PxU32(end-rigidFilters.begin()))) return false;
        }
    }
    const PxU64 maskBase=response.inputBytes(p)+16*c;
    if(!allocate(model,maskBase+4ull*rigidFilters.size())) return false;
    for(auto& s:shapes)
    {
        if(s.body>=count) return false;
        const auto& b=bodies[s.body];
        s.begin=b.faceBase;
        s.count=b.faces;
        if(!s.driverKey || rigidFilters.empty()) continue;
        auto* first=std::lower_bound(rigidFilters.begin(),rigidFilters.end(),RigidFilterPair{s.driverKey,0});
        auto* last=std::upper_bound(first,rigidFilters.end(),RigidFilterPair{s.driverKey,PX_MAX_U32});
        s.motion.filterStart=PxU32(maskBase/4+(first-rigidFilters.begin()));
        s.motion.filterCount=PxU32(last-first);
    }
    // One volume already has exactly the state and work layout used by
    // the rigid solver. Keep every iteration in the actor's own buffers.
    if(count==1)
    {
        if(dirty)
        {
            if(!stage(bodies,count)) return false;
            copy(target,upload,0,model,0,model.size);
        }
        return rigid.prepare(target,model,*bodies[0].next,*bodies[0].work,p,shapes,rigidCapacity,island);
    }
    if(!allocate(data,20*m+4*c+8ull*filters.size()) ||
       !allocate(state,32*n+16*m) || !allocate(work,16+32*n) ||
       !allocate(contacts,response.bufferBytes(p))) return false;
    static const PxU32 code[]={
#include "VolumePair.inl"
    };
    if(!pipeline || sets.size()<count)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(count,VK_NULL_HANDLE) || !create(code,sizeof(code),sizeof(Push),4,next.begin(),count)) return false;
        sets.swap(next);
    }
    if(dirty)
    {
        if(!stage(bodies,count)) return false;
        copy(target,upload,0,model,0,model.size);
        copy(target,upload,model.size,data,16*m,data.size-16*m);
    }
    vkCmdFillBuffer(target,contacts.handle,0,16,0);
    vkCmdFillBuffer(target,work.handle,0,16,0);
    gather(target,bodies,count,true);
    for(PxU32 k=0;k<count;++k)
    {
        const auto& tree=*bodies[k].tree;
        const Buffer* buffers[]={&tree.topology(),&tree.boxes(),&data,&contacts};
        updateBindings(buffers,4,sets[k]);
    }
    for(const auto& edge:edges)
    {
        for(PxU32 flip=0;flip<2;++flip)
        {
            const auto& a=bodies[flip?edge.b:edge.a];
            const PxU32 key=flip?edge.a:edge.b;
            const auto& b=bodies[key];
            const PxU32 groups=(a.collision+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
            Push q={b.collision,b.faces,b.tree->nodeCount(),b.tree->slotCount(),
                    width*128,PxMin(slots,capacity),a.collisionBase,a.collision,b.collisionBase,b.faceBase,p.m,p.collisionTets,
                    a.distance+b.distance,a.actor->getShape()->getRestOffset()+b.actor->getShape()->getRestOffset(),
                    filters.size(),key};
            if(!PxIsFinite(q.rest) || !PxIsFinite(q.distance)) return false;
            bind(target,sets[key]);
            vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(q),&q);
            vkCmdDispatch(target,width,rows,1);
            barrier(target);
        }
    }
    if(!shapes.empty() && !rigid.prepare(target,model,state,work,p,shapes,rigidCapacity,island)) return false;
    return edges.empty() || response.prepare(target,model,state,work,contacts,p);
}

void VolumePairs::report(VkCommandBuffer target,Buffer& dst,bool multi,bool cross,bool rigidUsed) const
{
    // Only work[0] is the shared status. One volume uses its own work buffer.
    if(multi) copy(target,work,0,dst,64,4);
#if PX_ENABLE_SIM_STATS
    if(cross) copy(target,contacts,4,dst,68,4);
    if(rigidUsed) copy(target,rigid.contactStream(),0,dst,72,4);
#else
    PX_UNUSED(cross);
    PX_UNUSED(rigidUsed);
#endif
}

bool VolumePairs::solve(VkCommandBuffer target,Body* bodies,PxU32 count,bool first)
{
    gather(target,bodies,count,false);
    if(!response.solve(first)) return false;
    distribute(target,bodies,count);
    return true;
}
void VolumePairs::countRigid(VkCommandBuffer target,Body* bodies,PxU32 count,bool advance,bool anchors)
{
    if(count>1) gather(target,bodies,count,false);
    rigid.countReferences(target,advance);
    if(count>1 && anchors) distribute(target,bodies,count);
}
void VolumePairs::solveRigid(VkCommandBuffer target,Body* bodies,PxU32 count,bool anchors)
{
    if(count>1 && anchors) gather(target,bodies,count,false);
    rigid.solve(target);
    if(count>1) distribute(target,bodies,count);
}
void VolumePairs::distribute(VkCommandBuffer target,Body* bodies,PxU32 count)
{
    for(PxU32 k=0;k<count;++k)
    {
        const auto& b=bodies[k];
        const PxU64 length=16ull*b.vertices;
        copy(target,work,16+16ull*(p.n+b.vertexBase),*b.work,16+length,length);
    }
    barrier(target);
}
} }
