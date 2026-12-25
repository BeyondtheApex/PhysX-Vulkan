// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneVolumeStress.h"
#include "VolumeResponse.h"
#include "VolumeFilter.h"
#include "VolumeSelf.h"

namespace physx { namespace vk {

class SceneVolumeContacts
{
    VolumeSelf detect;
    VolumeResponse response;
    VolumeSelf::Push query={};
    VolumeResponse::Push params={};
    Buffer data,model,contacts,upload;
    bool active=false,dirty=true;
    PxU64 revision=0;
    PxArray<VolumeFilterPair> pairs;

    // Static surface tags, simulation indices, friction and cooked remaps.
    // No simulation state is read back to construct the contact stream.
    bool stage(NpDeformableVolume& actor,const VolumePlan::Material* materials,PxU32 count)
    {
        const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(actor.getCollisionMesh());
        const auto& sim=*static_cast<const Gu::TetrahedronMesh*>(actor.getSimulationMesh());
        const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(actor.getDeformableVolumeAuxData());
        const auto* ids=sim.getTetrahedrons();
        const auto* slots=sim.getMaterials();
        const auto* ends=aux.mTetsAccumulatedRemapColToSim;
        const auto* entries=aux.mTetsRemapColToSim;
        const PxU32 m=query.vertices,c=query.tets,t=params.tets;
        if(!ids || !mesh.mGRB_tetraSurfaceHint || !aux.mCollisionSurfaceVertsHint ||
           !aux.mCollisionSurfaceVertToTetRemap || !ends || !entries || ends[c-1]!=params.entries ||
           !aux.matchesCollision(mesh)) return false;
        static_assert(sizeof(VolumeFilterPair)==8,"packed volume filter");
        const PxU64 size=4ull*(m+c)+model.size+8ull*query.pairs;
        if(upload.handle && upload.size!=size) upload.destroy(detect.device);
        if(!upload.handle && !upload.create(detect.ctx,size,true)) return false;
        auto* dst=static_cast<PxU32*>(upload.mapped);
        for(PxU32 i=0;i<m;++i)
        {
            if(!aux.mCollisionSurfaceVertsHint[i]) dst[i]=PX_MAX_U32;
            else if((dst[i]=aux.mCollisionSurfaceVertToTetRemap[i])>=c) return false;
        }
        dst+=m;
        for(PxU32 i=0;i<c;++i) dst[i]=mesh.mGRB_tetraSurfaceHint[i];
        dst+=c;
        for(PxU32 i=0;i<4*t;++i)
        {
            dst[i]=sim.has16BitIndices()?static_cast<const PxU16*>(ids)[i]:static_cast<const PxU32*>(ids)[i];
            if(dst[i]>=params.n) return false;
        }
        dst+=4*t;
        for(PxU32 i=0;i<t;++i)
        {
            const PxU32 slot=slots?slots[i]:0;
            if(slot>=count || !PxIsFinite(materials[slot].friction) || materials[slot].friction<0) return false;
            std::memcpy(dst+i,&materials[slot].friction,4);
        }
        dst+=t;
        for(PxU32 i=0;i<c;++i)
        {
            if(ends[i]>params.entries || (i && ends[i]<ends[i-1])) return false;
            dst[i]=ends[i];
        }
        dst+=c;
        for(PxU32 i=0;i<params.entries;++i)
        {
            if(entries[i]>=t) return false;
            dst[i]=entries[i];
        }
        if(query.pairs) std::memcpy(dst+params.entries,pairs.begin(),8ull*query.pairs);
        return true;
    }
public:
    explicit SceneVolumeContacts(Context& ctx):detect(ctx),response(ctx) {}
    ~SceneVolumeContacts()
    {
        for(auto* b:{&data,&model,&contacts,&upload}) b->destroy(detect.device);
    }

    bool prepare(NpDeformableVolume& actor,const VolumeTree& tree,const VolumePlan::Material* materials,
                 PxU32 count,bool changed,PxU32 capacity)
    {
        dirty|=changed;
        const auto& core=actor.getCore().getCore();
        active=!(core.bodyFlags&PxDeformableBodyFlag::eDISABLE_SELF_COLLISION) &&
               !(core.bodyFlags&PxDeformableBodyFlag::eKINEMATIC);
        if(!active) return true;
        if(revision!=actor.vulkan().filterRevision)
        {
            if(!collectVolumeFilters(actor,pairs)) return false;
            revision=actor.vulkan().filterRevision;
            dirty=true;
        }
        const auto& sim=*actor.getSimulationMesh();
        const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(actor.getDeformableVolumeAuxData());
        const float f=core.selfCollisionFilterDistance;
        query={tree.vertexCount(),tree.tetCount(),tree.nodeCount(),tree.slotCount(),pairs.size(),0,capacity,1,
               0,f*f,core.selfCollisionStressTolerance};
        params={sim.getNbVertices(),sim.getNbTetrahedrons(),query.vertices,query.tets,aux.mTetsRemapSize,
                0,0,0,0,actor.getShape()->getRestOffset(),0,0};
        const auto allocate=[&](Buffer& buffer,VkDeviceSize size){
            return size<=detect.ctx.properties.limits.maxStorageBufferRange &&
                   (buffer.handle?buffer.size==size:buffer.create(detect.ctx,size,false));
        };
        if(data.handle && data.size!=detect.inputBytes(query)) data.destroy(detect.device);
        if(!allocate(data,detect.inputBytes(query)) || !allocate(model,response.inputBytes(params)) ||
           !allocate(contacts,response.bufferBytes(params))) return false;
        return !dirty || stage(actor,materials,count);
    }

    bool record(VkCommandBuffer cmd,const VolumeTree& tree,const SceneVolumeStress& stress,
                const Buffer& next,const Buffer& work,const Buffer* rest,const VolumeTime& time)
    {
        if(!active) return true;
        const PxU64 m=params.m,c=params.collisionTets;
        if(!rest || rest->size!=16*m || work.size<32) return false;
        const auto copy=[&](const Buffer& src,PxU64 from,const Buffer& dst,PxU64 to,PxU64 size){
            const VkBufferCopy region={from,to,size};
            vkCmdCopyBuffer(cmd,src.handle,dst.handle,1,&region);
        };
        if(dirty)
        {
            copy(upload,0,data,32*m,4*(m+c));
            copy(upload,4*(m+c),model,0,model.size);
            if(query.pairs) copy(upload,4*(m+c)+model.size,data,36*m+8*c,8ull*query.pairs);
        }
        copy(next,32ull*params.n,data,0,16*m);
        copy(*rest,0,data,16*m,16*m);
        stress.copyCoefficients(cmd,data,36*m+4*c);
        // Root lower bound w includes the speculative CCD expansion.
        copy(work,work.size-20,data,data.size-4,4);
        params.tgs=time.positionIterations?1u:0u;
        params.dt=time.dt/float(params.tgs?time.positionIterations:1);
        params.bias=time.velocityScale/params.dt;
        return detect.detect(cmd,tree,data,contacts,query) && response.prepare(cmd,model,next,work,contacts,params);
    }
    bool enabled() const { return active; }
    const Buffer& contactStream() const { return contacts; }
    void resume(VkCommandBuffer cmd,const VolumeTime& time)
    {
        if(!active) return;
        const float step=time.dt/float(time.positionIterations?time.positionIterations:1);
        response.resume(cmd,step,time.velocityScale/step);
    }
    bool solve(bool first) { return !active || response.solve(first); }
    void report(VkCommandBuffer cmd,Buffer& dst) const
    {
        const VkBufferCopy copy={0,48,16};
        if(active) vkCmdCopyBuffer(cmd,contacts.handle,dst.handle,1,&copy);
        else vkCmdFillBuffer(cmd,dst.handle,48,16,0);
    }
    void complete()
    {
        if(upload.handle) upload.destroy(detect.device);
        if(active) dirty=false;
    }
};
} }
