// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeStress.h"
#include "VolumePlan.h"
#include "NpDeformableVolume.h"
#include <cstring>
#include <initializer_list>

namespace physx { namespace vk {

class SceneVolumeStress
{
    VolumeStress pass;
    Buffer input,upload,candidate,published;
    PxU32 count=0;
    bool active=false,dirty=true,initialized=false,singular=false;

    bool stage(NpDeformableVolume& actor,const VolumePlan::Material* materials,PxU32 materialCount)
    {
        const auto& collision=*static_cast<const Gu::TetrahedronMesh*>(actor.getCollisionMesh());
        const auto& sim=*static_cast<const Gu::TetrahedronMesh*>(actor.getSimulationMesh());
        const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(actor.getDeformableVolumeAuxData());
        const void* indices=collision.getGpuTetrahedrons();
        const auto* slots=sim.getMaterials();
        const auto& rotation=actor.getCore().getCore().initialRotation;
        if(!indices || !aux.mTetraRestPoses || !aux.matchesCollision(collision) || !rotation.isUnit()) return false;
        if(!upload.handle && !upload.create(pass.ctx,input.size,true)) return false;
        auto* row=static_cast<PxU32*>(upload.mapped);
        std::memcpy(row,&rotation,16);
        row+=4;
        singular=false;
        for(PxU32 i=0;i<count;++i,row+=20)
        {
            // The original kernel indexes the *simulation* material list
            // with a collision ID. A uniform material needs no such lookup.
            if(slots && i>=sim.getNbTetrahedrons() && materialCount!=1) return false;
            const PxU32 slot=slots && i<sim.getNbTetrahedrons()?slots[i]:0;
            if(slot>=materialCount) return false;
            const auto& mat=materials[slot];
            if(!PxIsFinite(mat.young) || mat.young<0 || !PxIsFinite(mat.poisson) ||
               mat.poisson<0 || mat.poisson>.5f) return false;
            singular|=mat.poisson==.5f;
            for(PxU32 j=0;j<4;++j)
            {
                row[j]=collision.has16BitIndices()?static_cast<const PxU16*>(indices)[4*i+j]:
                                                  static_cast<const PxU32*>(indices)[4*i+j];
                if(row[j]>=collision.getNbVertices()) return false;
            }
            for(PxU32 j=0;j<3;++j)
            {
                std::memcpy(row+4+4*j,&aux.mTetraRestPoses[i][j],12);
                row[7+4*j]=0;
            }
            const float properties[]={mat.young,mat.poisson,0,0};
            std::memcpy(row+16,properties,sizeof(properties));
        }
        return true;
    }

public:
    explicit SceneVolumeStress(Context& ctx):pass(ctx) {}
    ~SceneVolumeStress()
    {
        for(auto* b:{&input,&upload,&candidate,&published}) b->destroy(pass.device);
    }

    bool prepare(NpDeformableVolume& actor,const VolumePlan::Material* materials,PxU32 materialCount,bool changed)
    {
        dirty|=changed;
        const auto& core=actor.getCore().getCore();
        active=core.volumeFlags.isSet(PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR) ||
               !(core.bodyFlags&PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
        if(!active) return true;
        count=actor.getCollisionMesh()->getNbTetrahedrons();
        if(!count || (!input.handle && !input.create(pass.ctx,pass.inputBytes(count),false)) ||
           (!candidate.handle && !candidate.create(pass.ctx,pass.outputBytes(count),false)) ||
           (!published.handle && !published.create(pass.ctx,candidate.size,false))) return false;
        return !dirty || stage(actor,materials,materialCount);
    }

    bool predict(VkCommandBuffer cmd,const VolumeLayout& l,const Buffer& next,const Buffer& work)
    {
        if(!active) return true;
        if(dirty)
        {
            const VkBufferCopy copy={0,0,input.size};
            vkCmdCopyBuffer(cmd,upload.handle,input.handle,1,&copy);
        }
        if(initialized)
        {
            const VkBufferCopy seed={40ull*count,0,16ull*count};
            vkCmdCopyBuffer(cmd,published.handle,candidate.handle,1,&seed);
        }
        else vkCmdFillBuffer(cmd,candidate.handle,0,16ull*count,0);
        return pass.predict(cmd,count,l.collision,2*l.vertices,input,next,candidate,work);
    }
    void copyCoefficients(VkCommandBuffer cmd,const Buffer& dst,VkDeviceSize offset) const
    {
        const VkBufferCopy copy={36ull*count,offset,4ull*count};
        if(initialized) vkCmdCopyBuffer(cmd,published.handle,dst.handle,1,&copy);
        else vkCmdFillBuffer(cmd,dst.handle,offset,copy.size,0);
    }
    void resume(VkCommandBuffer cmd) { if(active) pass.resume(cmd); }
    bool evaluate(const VolumeLayout& l) { return !active || pass.evaluate(2*l.vertices); }
    void publish(VkCommandBuffer cmd)
    {
        if(!active) return;
        // Keep the public tensor array at offset zero, even on devices
        // requiring more than 16-byte storage buffer alignment.
        const VkBufferCopy copies[]={{16ull*count,0,40ull*count},{0,40ull*count,16ull*count}};
        vkCmdCopyBuffer(cmd,candidate.handle,published.handle,2,copies);
    }
    void complete(VolumeActor& owner)
    {
        if(upload.handle) upload.destroy(pass.device);
        owner.stress={};
        owner.singularStress=active && singular;
        if(!active) return;
        initialized=true;
        dirty=false;
        owner.stress={published.handle,0,36ull*count};
    }
};
} }
