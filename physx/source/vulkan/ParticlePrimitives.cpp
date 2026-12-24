// SPDX-License-Identifier: Apache-2.0
#include "ParticlePrimitives.h"
#include "ParticleSimulation.h"
#include <cmath>

namespace physx { namespace vk {
bool ParticlePrimitives::recordBatch(VkCommandBuffer target,const ParticlePrimitiveBatch& batch,const Buffer& state,
    const Buffer& status,PxU32 capacity,PxU32 live,float contact,float rest,bool speculative,bool tgs,bool diffuse,
    const ParticlePrimitiveBoundary* boundary,const ParticlePrimitiveBatch* prepared)
{
    const bool scene=batch.scenePacket;
    static_assert(sizeof(ParticlePrimitive)==64,"Shader shape layout");
    static_assert(sizeof(ParticleHull)==32,"Shader hull instance layout");
    if(!target || !capacity || live>capacity || !batch.count ||
       !std::isfinite(contact) || !std::isfinite(rest) || contact<0 ||
       state.size<48ull*capacity || status.size<4 || batch.hullCount>batch.count ||
       (!batch.hullCount && batch.topology) ||
       batch.meshCount>batch.count-batch.hullCount || bool(batch.meshCount)!=bool(batch.surfaces) ||
       bool(batch.meshCount)!=bool(batch.meshRecords) ||
       batch.fieldCount>batch.count-batch.hullCount-batch.meshCount ||
       bool(batch.fieldCount)!=bool(batch.atlas) || bool(batch.fieldCount)!=bool(batch.fieldSlots) ||
       (batch.atlas && batch.atlas->size<4ull*(18ull+batch.fieldSlots)) ||
       (batch.surfaces && batch.surfaces->size<16ull*batch.meshRecords) ||
       batch.shapes.size<batch.shapeBytes(batch.count,batch.hullCount,batch.topology,batch.meshCount+batch.fieldCount)+
                         (scene?batch.sceneBytes(batch.count):0ull) ||
       batch.contacts.size<4*words(live,batch.limit,batch.fieldCount)) return false;
    if(boundary && (diffuse || boundary->fluid.size<4ull*(PxU64(boundary->offset)+live) ||
       !std::isfinite(boundary->restOffset) || !std::isfinite(boundary->invRadius) || boundary->invRadius<=0 ||
       !std::isfinite(boundary->spiky1) || boundary->spiky1<=0 ||
       !std::isfinite(boundary->ceiling) || boundary->ceiling<=0)) return false;
    auto& pass=batch.hasCores?corePass:primitivePass;
    const Buffer* buffers[]={&state,&batch.shapes,&status,&batch.contacts,batch.surfaces,boundary?&boundary->fluid:nullptr,batch.atlas};
    for(unsigned i=0;i<7;++i)
    {
        if(!buffers[i]) continue;
        const auto& a=*buffers[i];
        if(!a.handle || a.size>pass.ctx.properties.limits.maxStorageBufferRange) return false;
        for(unsigned j=0;j<i;++j)
            if(buffers[j] && (a.handle==buffers[j]->handle || (a.memory && a.memory==buffers[j]->memory))) return false;
    }
    struct Push
    {
        PxU32 stage,width,n,live,count,limit,tiles,base;
        float contact,rest,scale;
        PxU32 diffuse;
        float offset,invRadius,spiky1,ceiling;
        PxU32 hulls,topology,meshes,records;
        PxU32 fields,slots,atlasWords,scene;
    };
    Push p={0,0,capacity,live,batch.count,batch.limit,(live+127)/128,PxU32(first(live)),
            contact,rest,speculative?(tgs&&!diffuse?1.f:.5f):0.f,scene && diffuse?2u:PxU32(diffuse),0,0,0,0,batch.hullCount,batch.topology,
            batch.meshCount,batch.meshRecords,batch.fieldCount,batch.fieldSlots,batch.atlas?PxU32(batch.atlas->size/4):0u,PxU32(scene)};
    if(!pass.pipeline)
    {
        static const PxU32 code[]={
#include "ParticlePrimitives.inl"
        };
        static const PxU32 coreCode[]={
#include "ParticleCoreContacts.inl"
        };
        if(!pass.create(batch.hasCores?coreCode:code,batch.hasCores?sizeof(coreCode):sizeof(code),
                        sizeof(Push),4,&pass.densitySet)) return false;
    }
    if(batch.hasCores && !depthPass.pipeline)
    {
        static const PxU32 code[]={
#include "ParticleCoreDepth.inl"
        };
        if(!depthPass.create(code,sizeof(code),sizeof(Push),4)) return false;
    }
    if(batch.meshCount)
    {
        if(!meshPass.pipeline)
        {
            static const PxU32 code[]={
#include "ParticleMeshContacts.inl"
            };
            if(!meshPass.create(code,sizeof(code),sizeof(Push),4)) return false;
        }
        // Count and scatter read the status snapshot in contacts[2].
        // Reuse binding 2 for read-only resident mesh topology.
        const Buffer* inputs[]={&state,&batch.shapes,batch.surfaces,&batch.contacts};
        meshPass.updateBindings(inputs,4);
    }
    if(batch.fieldCount)
    {
        if(!fieldPass.pipeline)
        {
            static const PxU32 code[]={
#include "ParticleSDFContacts.inl"
            };
            if(!fieldPass.create(code,sizeof(code),sizeof(Push),4)) return false;
        }
        const Buffer* inputs[]={&state,&batch.shapes,batch.atlas,&batch.contacts};
        fieldPass.updateBindings(inputs,4);
    }
    pass.updateBindings(buffers,4);
    pass.bind(target);
    particleEventBarrier(target);
    vkCmdFillBuffer(target,batch.contacts.handle,0,16,0);
    auto dispatch=[&](PxU32 stage,PxU32 groups) {
        if(!groups) return;
        particleEventBarrier(target);
        const PxU32 rows=(groups+65534)/65535;
        p.stage=stage;
        p.width=(groups+rows-1)/rows;
        const bool surface=batch.meshCount && (stage==1 || stage==3);
        const bool field=stage==9 || stage==10;
        if(surface) meshPass.bind(target);
        if(field) fieldPass.bind(target);
        const auto layout=field?fieldPass.pipelineLayout:surface?meshPass.pipelineLayout:
                          stage==8?depthPass.pipelineLayout:pass.pipelineLayout;
        vkCmdPushConstants(target,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,p.width,rows,1);
        if(surface || field) pass.bind(target);
    };
    dispatch(0,(batch.count+127)/128);
    // Primary and diffuse passes normally consume the same packet back
    // to back. Primary validation and transform failures are sticky.
    if(!prepared || prepared->scenePacket!=scene || prepared->shapes.handle!=batch.shapes.handle || prepared->count!=batch.count ||
       prepared->hullCount!=batch.hullCount || prepared->topology!=batch.topology ||
       prepared->meshCount!=batch.meshCount || prepared->fieldCount!=batch.fieldCount)
        dispatch(7,batch.hullCount);
    dispatch(5,1);
    if(batch.fieldCount)
    {
        dispatch(9,p.tiles);
        dispatch(5,1);
    }
    dispatch(1,p.tiles);
    dispatch(2,1);
    dispatch(5,1);
    dispatch(3,p.tiles);
    if(batch.fieldCount)
    {
        dispatch(5,1);
        dispatch(10,p.tiles);
    }
    if(batch.hasCores && p.tiles)
    {
        dispatch(5,1);
        depthPass.updateBindings(buffers,4);
        depthPass.bind(target);
        dispatch(8,p.tiles);
        pass.bind(target);
    }
    if(diffuse)
    {
        dispatch(5,1);
        dispatch(4,p.tiles);
    }
    if(boundary)
    {
        dispatch(5,1);
        buffers[0]=&boundary->fluid;
        pass.updateBindings(buffers,4,pass.densitySet);
        pass.bind(target,pass.densitySet);
        p.n=boundary->offset;
        p.offset=boundary->restOffset;
        p.invRadius=boundary->invRadius;
        p.spiky1=boundary->spiky1;
        p.ceiling=boundary->ceiling;
        dispatch(6,p.tiles);
    }
    dispatch(5,1);
    return true;
}
} }
