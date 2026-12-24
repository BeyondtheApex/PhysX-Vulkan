// SPDX-License-Identifier: Apache-2.0
#include "CoreMesh.h"

namespace physx { namespace vk {
CoreMesh::~CoreMesh()
{
    Buffer* buffers[]={&input,&upload,&transforms,&output};
    for(auto* b:buffers) b->destroy(device);
}

bool CoreMesh::reserve(Buffer& buffer,VkDeviceSize bytes,bool host)
{
    if(buffer.size>=bytes) return true;
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    Buffer replacement;
    if(bytes>limit || !replacement.create(ctx,PxMin(limit,bytes+bytes/2),host))
    {
        replacement.destroy(device);
        return false;
    }
    buffer.destroy(device);
    buffer=replacement;
    return true;
}

bool CoreMesh::reset(PxU32 count)
{
    static_assert(sizeof(Job)==80,"convex core mesh job ABI");
    poses.begin();
    jobs.clear();
    expected=count;
    fields=0;
    if(!count) return true;
    if(VkDeviceSize(count)*stride>ctx.properties.limits.maxStorageBufferRange || !jobs.reserve(count)) return false;
    return true;
}

bool CoreMesh::add(const SceneMeshes& geometry,const SceneShapeCache& cache,const PxConvexCoreGeometry& core,
                   const PxGeometry& surface,Instance a,Instance b,PxU32 manager,PxU32 seed,bool flip)
{
    Job j={};
    if(size()>=expected || !coreDimensions(core,j.size) || a.id==b.id ||
       !poses.collect(cache,a.id,a.pose,a.distance) || !poses.collect(cache,b.id,b.pose,b.distance)) return false;
    if(surface.getType()==PxGeometryType::eHEIGHTFIELD)
    {
        const auto& hf=static_cast<const PxHeightFieldGeometry&>(surface);
        if(!hf.isValid()) return false;
        j.base=geometry.preparedBase(hf.heightField);
        j.scale=PxVec3(hf.rowScale,hf.heightScale,hf.columnScale);
        static const PxU32 code[]={
#include "CoreField.inl"
        };
        if(!fieldPass.pipeline && (fieldPass.pool || !fieldPass.create(code,sizeof(code),20,4))) return false;
        ++fields;
    }
    else
    {
        // The mesh prefix and heightfield suffix each form a contiguous dispatch.
        if(fields || surface.getType()!=PxGeometryType::eTRIANGLEMESH) return false;
        const auto& mesh=static_cast<const PxTriangleMeshGeometry&>(surface);
        if(!mesh.isValid()) return false;
        j.base=geometry.preparedBase(mesh.triangleMesh);
        j.scale=mesh.scale.scale;
        j.rotation=mesh.scale.rotation;
        static const PxU32 code[]={
#include "CoreMesh.inl"
        };
        if(!pipeline && (pool || !create(code,sizeof(code),20,4))) return false;
    }
    if(j.base==PX_MAX_U32) return false;
    j.type=PxU32(core.getCoreType());
    j.margin=core.getMargin();
    j.core=a.id;
    j.mesh=b.id;
    j.flip=PxU32(flip);
    j.manager=manager;
    j.first=a.material;
    j.second=b.material;
    j.seed=seed;
    jobs.pushBack(j);
    return true;
}

bool CoreMesh::record(VkCommandBuffer target,const SceneMeshes& geometry,const SceneShapeCache& cache)
{
    if(!target || !geometry.ready(ctx) || size()!=expected || !size()) return false;
    if(!reserve(input,VkDeviceSize(size())*sizeof(Job),true) || !reserve(output,VkDeviceSize(size())*stride,false) ||
       !reserve(upload,poses.uploadBytes(),true) || !reserve(transforms,poses.bytes(),false) ||
       !poses.record(target,cache,upload,transforms)) return false;
    auto* packet=static_cast<Job*>(input.mapped);
    for(PxU32 i=0;i<size();++i)
    {
        packet[i]=jobs[i];
        packet[i].core=poses.transform(jobs[i].core);
        packet[i].mesh=poses.transform(jobs[i].mesh);
    }
    const Buffer* buffers[]={&geometry.buffer(),&input,&transforms,&output};
    auto dispatch=[&](ComputePass& pass,PxU32 first,PxU32 count)
    {
        pass.updateBindings(buffers,4);
        pass.bind(target);
        const PxU32 rows=(count+65534)/65535,width=(count+rows-1)/rows;
        const PxU32 params[]={count,width,geometry.size(),poses.count(),first};
        vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),params);
        vkCmdDispatch(target,width,rows,1);
    };
    const PxU32 meshes=size()-fields;
    if(meshes) dispatch(*this,0,meshes);
    if(fields) dispatch(fieldPass,meshes,fields);
    return true;
}

}}
