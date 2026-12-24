// SPDX-License-Identifier: Apache-2.0
#include "SurfaceParticles.h"
#include "DeformableMaterials.h"
#include "NpDeformableSurface.h"
#include "NpPBDParticleSystem.h"
#include "NpScene.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"

namespace physx { namespace vk {
namespace {
struct Face { PxU32 x,y,z; float friction; };
static_assert(sizeof(Face)==16,"GPU face layout");
bool invalid(const char* why)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Vulkan surface-particle contact: %s",why);
    return false;
}
const Gu::TriangleMesh& meshOf(const PxShape& shape)
{
    return *static_cast<const Gu::TriangleMesh*>(static_cast<const PxTriangleMeshGeometry&>(shape.getGeometry()).triangleMesh);
}
bool packFaces(Context& context,NpScene& scene,const SurfaceLinks::Body& body,Face* faces)
{
    const auto& shape=*body.actor->getShape();
    const auto& mesh=meshOf(shape);
    const auto* indices=mesh.getMaterials();
    const PxU32 slots=shape.getNbMaterials();
    PxInlineArray<PxDeformableSurfaceMaterial*,4> sources;
    PxInlineArray<float,4> friction;
    if(!mesh.mGRB_triIndices || !slots || !sources.resize(slots,nullptr) || !friction.resize(slots) ||
       shape.getDeformableSurfaceMaterials(sources.begin(),slots)!=slots) return false;
    for(PxU32 i=0;i<slots;++i)
    {
        DeformableMaterials::Surface material;
        if(!sources[i] || !DeformableMaterials::snapshot(scene,context,*sources[i],material)) return false;
        friction[i]=material.friction;
    }
    for(PxU32 i=0;i<mesh.getNbTriangles();++i)
    {
        auto& f=faces[i];
        Gu::getVertexRefs(i,f.x,f.y,f.z,mesh.mGRB_triIndices,mesh.has16BitIndices());
        if(indices && (!mesh.mGRB_faceRemap || mesh.mGRB_faceRemap[i]>=mesh.getNbTriangles())) return false;
        const PxU32 slot=indices?indices[mesh.mGRB_faceRemap[i]]:0;
        if(slot>=slots) return false;
        f.friction=friction[slot];
        f.x+=body.base;
        f.y+=body.base;
        f.z+=body.base;
    }
    return true;
}
}

bool SurfaceParticles::prepare(VkCommandBuffer target,const SurfaceLinks::Body* bodies,PxU32 count,PxU32 n,float dt,
                               Buffer& state,Buffer& control,const ParticleFem* systems,PxU32 num)
{
    batches.clear();
    if(!count || !num) return true;
    if(!target || !bodies || !systems || !n || !(dt>0) || state.size<48ull*n || control.size<4) return false;
    if(!bodies[0].actor || !bodies[0].actor->getNpScene()) return false;
    auto& scene=*bodies[0].actor->getNpScene();
    for(PxU32 i=0;i<count;++i)
    {
        const auto& b=bodies[i];
        if(!b.actor || b.actor->getNpScene()!=&scene || !b.actor->getShape() || b.base>=n ||
           meshOf(*b.actor->getShape()).getNbVertices()>n-b.base) return false;
    }
    const auto shader=scene.getFilterShader();
    if(!shader) return false;
    const PxU32 limit=scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts;
    PxInlineArray<Pair,8> pairs;
    PxU32 faces=0,contacts=0,maxLive=0;
    for(PxU32 i=0;i<num;++i)
    {
        const auto& system=systems[i];
        if(!system.active) continue;
        if(!system.actor || system.actor->getNpScene()!=&scene || !system.step) return false;
        const auto& step=*system.step;
        const auto& grid=step.grid;
        if(system.active>grid.capacity || !system.ordered || !system.metadata || !system.state ||
           !system.work || !system.fluid || !(grid.cell>0) || !grid.groups || !grid.materials ||
           !grid.materialStride || !grid.x || !grid.y || !grid.z || PxU64(grid.x)*grid.y>PX_MAX_U32/grid.z ||
           system.ordered->size<80ull*grid.capacity+8ull*grid.x*grid.y*grid.z ||
           system.state->size<64ull*grid.capacity || system.work->size<4 || system.fluid->size<4 ||
           system.metadata->size<4*(1ull+grid.capacity+grid.groups+PxU64(grid.materials)*grid.materialStride)) return false;
        const PxU32 first=pairs.size();
        faces=0;
        for(PxU32 j=0;j<count;++j)
        {
            const auto& shape=*bodies[j].actor->getShape();
            const PxU32 size=meshOf(shape).getNbTriangles();
            if(size>PX_MAX_U32-faces) return false;
            const PxU32 start=faces;
            faces+=size;
            PxPairFlags flags;
            const auto result=shader(PxFilterObjectType::ePARTICLESYSTEM,system.actor->getSimulationFilterData(),
                                     PxFilterObjectType::eDEFORMABLE_SURFACE,shape.getSimulationFilterData(),flags,
                                     scene.getFilterShaderData(),scene.getFilterShaderDataSize());
            if(result&(PxFilterFlag::eCALLBACK|PxFilterFlag::eNOTIFY)) return invalid("Filter callback unsupported.");
            if((result&(PxFilterFlag::eKILL|PxFilterFlag::eSUPPRESS)) || !flags || !size) continue;
            if(flags!=PxPairFlag::eCONTACT_DEFAULT) return invalid("Unsupported pair flags.");
            if(!pairs.pushBack(Pair{start,size,shape.getContactOffset(),shape.getRestOffset()})) return false;
            contacts+=PxU32(PxMin<PxU64>(limit-contacts,PxU64(size)*system.active));
        }
        if(first==pairs.size()) continue;
        maxLive=PxMax(maxLive,system.active);
        Push p={n,grid.capacity,system.active,grid.groups,grid.materials,grid.materialStride,grid.x,grid.y,grid.z,
                batches.size()+1,0,0,0,0,0,0,grid.cell,dt,0,0,0,0,0};
        if(!batches.pushBack(Batch{p,i,first,pairs.size()})) return false;
    }
    if(!active()) return true;
    // One shared contact budget. Each header holds an indirect dispatch
    // command and the exclusive end of this system's compact contact range.
    const PxU64 firstFace=1ull+batches.size(),firstRow=firstFace+faces;
    const PxU64 cloth=firstRow+4ull*contacts,particle=cloth+n,bytes=16ull*(particle+maxLive);
    if(!contacts || bytes>ctx.properties.limits.maxStorageBufferRange) return invalid("Contact storage exceeds device range.");
    if(arena.size<bytes)
    {
        arena.destroy(device);
        if(!arena.create(ctx,bytes,false,true)) return false;
    }
    if(upload.size<16ull*faces)
    {
        upload.destroy(device);
        if(!upload.create(ctx,16ull*faces,true)) return false;
    }
    auto* output=static_cast<Face*>(upload.mapped);
    for(PxU32 j=0;j<count;++j)
    {
        if(!packFaces(ctx,scene,bodies[j],output)) return false;
        output+=meshOf(*bodies[j].actor->getShape()).getNbTriangles();
    }
    static const PxU32 code[]={
#include "SurfaceParticles.inl"
    };
    const PxU32 needed=3*batches.size();
    if(sets.size()<needed)
    {
        PxArray<VkDescriptorSet> next;
        if(!next.resize(needed,VK_NULL_HANDLE) || !create(code,sizeof(code),sizeof(Push),4,next.begin(),needed)) return false;
        sets.swap(next);
    }
    const Buffer* finish[]={&state,&arena,systems[batches[0].system].ordered,&control};
    updateBindings(finish,4);
    particleEventBarrier(target);
    vkCmdFillBuffer(target,arena.handle,0,16*firstFace,0);
    vkCmdFillBuffer(target,arena.handle,16*cloth,16ull*(n+maxLive),0);
    const VkBufferCopy copy={0,16*firstFace,16ull*faces};
    vkCmdCopyBuffer(target,upload.handle,arena.handle,1,&copy);
    for(PxU32 i=0;i<batches.size();++i)
    {
        auto& batch=batches[i];
        auto& p=batch.p;
        p.limit=contacts;
        p.rows=PxU32(firstRow);
        p.clothDelta=PxU32(cloth);
        p.particleDelta=PxU32(particle);
        const auto& system=systems[batch.system];
        const Buffer* check[]={&state,&arena,system.work,system.fluid};
        const Buffer* query[]={&state,&arena,system.ordered,system.metadata};
        const Buffer* solveSet[]={&state,&arena,system.ordered,system.state};
        updateBindings(check,4,sets[3*i]);
        updateBindings(query,4,sets[3*i+1]);
        updateBindings(solveSet,4,sets[3*i+2]);
        dispatch(target,p,sets[3*i],0,1);
        for(PxU32 j=batch.first;j<batch.end;++j)
        {
            const auto& pair=pairs[j];
            p.first=PxU32(firstFace)+pair.first;
            p.faces=pair.faces;
            p.contact=pair.contact+system.step->contactDistance;
            p.rest=pair.rest+system.step->shapeRestOffset;
            if(!PxIsFinite(p.contact) || !PxIsFinite(p.rest) || p.contact<0.f) return false;
            p.surfaceRest=pair.rest;
            dispatch(target,p,sets[3*i+1],1,p.faces);
        }
        dispatch(target,p,sets[3*i+1],2,1);
    }
    return true;
}
void SurfaceParticles::dispatch(VkCommandBuffer target,Push& p,VkDescriptorSet selected,PxU32 stage,PxU32 count)
{
    const PxU32 groups=stage==1?count:(count+127)/128;
    const PxU32 height=1+(groups-1)/65535,width=(groups+height-1)/height;
    p.stage=stage;
    p.row=stage==1?width:128*width;
    particleEventBarrier(target);
    bind(target,selected);
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    if(stage==3) vkCmdDispatchIndirect(target,arena.handle,16ull*p.batch);
    else vkCmdDispatch(target,width,height,1);
    particleEventBarrier(target);
}
bool SurfaceParticles::solve(VkCommandBuffer target,PxU32 /*iteration*/)
{
    if(!active()) return true;
    for(PxU32 i=0;i<batches.size();++i)
    {
        auto& p=batches[i].p;
        dispatch(target,p,sets[3*i+2],3,1);
        dispatch(target,p,sets[3*i+2],4,p.live);
    }
    auto& p=batches[0].p;
    dispatch(target,p,set,5,p.n);
    return true;
}
} }
