// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.h"
#include "VolumeIsland.h"
#include "SceneSDF.h"
#include "convex/GuConvexMesh.h"
#include "geometry/PxHeightField.h"
#include "geometry/PxTriangleMesh.h"
#include "foundation/PxHashMap.h"

namespace physx { namespace vk {
// Only used to choose the dispatch dimensions. Both terrain paths pass
// the geometry cache size to the shader in args.stage.
static constexpr PxU32 heightFieldStage=6;
static constexpr PxU32 deferredPlaneStage=7;

bool VolumeRigid::complete(bool used)
{
    if(used)
    {
        if(atlas) atlas->publishAtlas();
        return !terrainActive || cache.publish();
    }
    if(!cache.size()) return true;
    cache.begin();
    return cache.prepare() && cache.publish();
}

void VolumeRigid::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count,Kind kind)
{
    // A field workgroup cooperates on one tetrahedron. Other terrain
    // queries still walk one BV32 per invocation.
    const bool field=kind==Terrain && stage==heightFieldStage;
    const PxU32 widthPerGroup=field?1:(kind>=Capsule?64:128);
    const PxU32 groups=(count+widthPerGroup-1)/widthPerGroup,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    const bool dynamic=indirect && stage>0 && stage<4;
    args.stage=kind==Terrain?cache.size():kind==Sdf?PxU32(atlas->fields().size/4):stage;
    args.row=dynamic?65535u*128:width*widthPerGroup;
    ComputePass* passes[Count]={this,&spheres,&capsules,&boxes,&hulls,&terrain,&fieldsPass,&cores};
    auto& pass=stage==1 || stage==2 || stage==5?(coupled?dynamicSolver:solver):*passes[kind];
    pass.bind(target);
    vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
    if(dynamic) vkCmdDispatchIndirect(target,contacts.handle,4);
    else vkCmdDispatch(target,width,rows,1);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}

bool VolumeRigid::prepare(VkCommandBuffer target,const Buffer& model,const Buffer& state,const Buffer& work,
                          const VolumeResponse::Push& p,const PxArray<Shape>& shapes,PxU32 capacity,VolumeIsland* island)
{
    coupled=island!=nullptr;
    cache.begin();
    atlas=nullptr;
    PxCoalescedHashMap<PxRefCounted*,PxU32> offsets(0);
    PxU64 potential=0,hullRecords=0,moving=0;
    bool active[Count]={};
    bool onlyPlanes=true;
    for(const auto& s:shapes)
    {
        active[s.kind]=true;
        onlyPlanes&=s.kind==Plane;
        if(s.driverKey)
        {
            if(!island && (s.motion.locks&0x80000000u)) return false;
            ++moving;
        }
        if(s.kind==Sdf)
        {
            if(!s.fields || (atlas && atlas!=s.fields)) return false;
            atlas=s.fields;
        }
        if(s.kind==Terrain)
        {
            if(!s.mesh || !cache.collect(s.mesh)) return false;
            PxU64 faces;
            if(const auto* hf=s.mesh->is<PxHeightField>())
                faces=2ull*(hf->getNbRows()-1)*(hf->getNbColumns()-1);
            else faces=PxMin(4u,static_cast<const PxTriangleMesh*>(s.mesh)->getNbTriangles());
            potential+=PxMin(PxU64(capacity),faces*s.count);
            continue;
        }
        potential+=(s.kind==Plane || s.kind==Core)?4ull*s.count:s.count;
        if(s.kind!=Hull) continue;
        const auto* hull=static_cast<const PxConvexMesh*>(s.mesh);
        if(!hull || !hull->isGpuCompatible()) return false;
        if(offsets.find(s.mesh)) continue;
        const PxU32 n=hull->getNbVertices();
        if(n<4 || n>64 || hullRecords+1+n>PX_MAX_U32 || !offsets.insert(s.mesh,PxU32(hullRecords))) return false;
        hullRecords+=1+n;
    }
    if(!potential || !capacity) return false;
    const PxU32 slots=PxU32(PxMin(PxU64(capacity),potential));
    const PxU64 contactBytes=16+64ull*slots;
    static_assert(sizeof(Motion)==80,"Rigid motion layout");
    const PxU64 start=contactBytes+16*hullRecords;
    const PxU64 bytes=start+moving*sizeof(Motion);
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(contacts.size<bytes || !contacts.handle)
    {
        Buffer next;
        if(!next.create(ctx,bytes,false,true)) return false;
        contacts.destroy(device);
        contacts=next;
    }
    static const PxU32 code[]={
#include "VolumeRigid.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(args),4)) return false;
    static_assert(sizeof(Push)==128,"VolumeRigid push layout");
    const Buffer* buffers[]={&model,&state,&work,&contacts};
    updateBindings(buffers,4);
    static const PxU32 solveCode[]={
#include "VolumeSolve.inl"
    };
    if(island)
    {
        static const PxU32 dynamicCode[]={
#include "VolumeDynamic.inl"
        };
        if(!dynamicSolver.pipeline && !dynamicSolver.create(dynamicCode,sizeof(dynamicCode),sizeof(args),4)) return false;
        const Buffer* dynamicBindings[]={&model,&island->buffer(),&work,&contacts};
        dynamicSolver.updateBindings(dynamicBindings,4);
    }
    else
    {
        if(!solver.pipeline && !solver.create(solveCode,sizeof(solveCode),sizeof(args),4)) return false;
        solver.updateBindings(buffers,4);
    }
    static const PxU32 sphereCode[]={
#include "VolumeSphere.inl"
    };
    static const PxU32 capsuleCode[]={
#include "VolumeCapsule.inl"
    };
    static const PxU32 boxCode[]={
#include "VolumeBox.inl"
    };
    static const PxU32 hullCode[]={
#include "VolumeHull.inl"
    };
    static const PxU32 coreCode[]={
#include "VolumeCore.inl"
    };
    auto bind=[&](Kind kind,ComputePass& pass,const PxU32* shader,PxU32 size)
    {
        if(!active[kind]) return true;
        if(!pass.pipeline && !pass.create(shader,size,sizeof(args),4)) return false;
        pass.updateBindings(buffers,4);
        return true;
    };
    if(!bind(Sphere,spheres,sphereCode,sizeof(sphereCode)) ||
       !bind(Capsule,capsules,capsuleCode,sizeof(capsuleCode)) ||
       !bind(Box,boxes,boxCode,sizeof(boxCode)) ||
       !bind(Hull,hulls,hullCode,sizeof(hullCode)) ||
       !bind(Core,cores,coreCode,sizeof(coreCode))) return false;
    terrainActive=active[Terrain];
    // Keep each shape's own ordered contact generation. For many static
    // plane tests the expensive barycentric searches can run together
    // over the live tickets, using the existing terrain mapping path.
    const bool deferred=onlyPlanes && !coupled && !moving && shapes.size()>1 && slots>=4096;
    indirect=terrainActive || active[Sdf] || deferred;
    if(!cache.prepare()) return false;
    if(terrainActive)
    {
        static const PxU32 terrainCode[]={
#include "VolumeTerrain.inl"
        };
        if(!terrain.pipeline && !terrain.create(terrainCode,sizeof(terrainCode),sizeof(args),4)) return false;
        if(!cache.record(target)) return false;
        const Buffer* bindings[]={&model,&state,&cache.buffer(),&contacts};
        terrain.updateBindings(bindings,4);
    }
    else if(!cache.publish()) return false;
    if(atlas)
    {
        static const PxU32 sdfCode[]={
#include "VolumeSdf.inl"
        };
        if(!fieldsPass.pipeline && !fieldsPass.create(sdfCode,sizeof(sdfCode),sizeof(args),4)) return false;
        if(!atlas->recordAtlas(target)) return false;
        const Buffer* bindings[]={&model,&state,&atlas->fields(),&contacts};
        fieldsPass.updateBindings(bindings,4);
    }
    // The immutable upload lives after the full contact reservation. Keep
    // one copy per mesh across all transforms in this submission.
    for(PxU32 i=0;i<offsets.size();++i)
    {
        const auto& item=offsets.getEntries()[i];
        const auto& mesh=*static_cast<const Gu::ConvexMesh*>(item.first);
        const auto& h=mesh.getHull();
        const PxU32 n=h.mNbHullVertices;
        PxVec4 payload[65];
        payload[0]=PxVec4(PxReal(n),0,0,h.mInternal.mInternalRadius);
        for(PxU32 j=0;j<n;++j) payload[1+j]=PxVec4(h.getHullVertices()[j],0);
        vkCmdUpdateBuffer(target,contacts.handle,contactBytes+16ull*item.second,16ull*(1+n),payload);
    }
    PxU64 cursor=start;
    for(const auto& s:shapes)
    {
        if(!s.driverKey) continue;
        vkCmdUpdateBuffer(target,contacts.handle,cursor,sizeof(Motion),&s.motion);
        cursor+=sizeof(Motion);
    }
    vkCmdFillBuffer(target,contacts.handle,0,16,0);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
    // Match the primitive batches used by the upstream narrow phase.
    // Island traversal order can change when filters or actors are edited.
    for(PxU32 group=0;group<Count;++group)
    {
        PxU32 motion=PxU32(start/16);
        for(const auto& s:shapes)
        {
            const PxU32 mode=s.mode|(s.driverKey?motion<<2:0);
            if(s.driverKey) motion+=5;
            if(s.kind!=group) continue;
            if(s.kind==Sdf && s.geometryIndex>=atlas->fieldSlots()) return false;
            const PxU32 base=(s.kind==Sdf || s.kind==Core)?s.geometryIndex:s.kind==Terrain?cache.base(s.mesh):s.kind==Hull?PxU32(contactBytes/16)+offsets.find(s.mesh)->second:0;
            args={p.n,p.tets,p.m,p.collisionTets,p.entries,0,0,slots,s.begin,s.count,mode,p.dt,
                  s.originDistance,s.rotation,s.friction,s.bias,s.rest,s.radius,s.extents,base,s.scaleRotation};
            const bool field=s.kind==Terrain && s.mesh->is<PxHeightField>();
            dispatch(target,field?heightFieldStage:(deferred?deferredPlaneStage:0),s.count,s.kind);
        }
    }
    if(indirect)
    {
        // Bound solver work by the live GPU count even for large meshes.
        dispatch(target,4,1);
        dispatch(target,3,slots);
    }
    args.begin=PxU32(start/16);
    args.count=PxU32(moving);
    if(island)
    {
        args.hull=island->nodes();
        args.mode=island->slots();
    }
    return true;
}

void VolumeRigid::countReferences(VkCommandBuffer target,bool advance)
{
    if(advance && args.count) dispatch(target,5,args.count);
    dispatch(target,1,args.slots);
}
void VolumeRigid::solve(VkCommandBuffer target)
{
    dispatch(target,2,args.slots);
}
} }
