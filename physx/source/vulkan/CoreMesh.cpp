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
    if(!count) return true;
    if(VkDeviceSize(count)*stride>ctx.properties.limits.maxStorageBufferRange || !jobs.reserve(count)) return false;
    if(pipeline) return true;
    static const PxU32 code[]={
#include "CoreMesh.inl"
    };
    return !pool && create(code,sizeof(code),16,4);
}

bool CoreMesh::add(const SceneMeshes& geometry,const SceneShapeCache& cache,const PxConvexCoreGeometry& core,
                   const PxTriangleMeshGeometry& mesh,Instance a,Instance b,PxU32 manager,PxU32 seed,bool flip)
{
    Job j={};
    if(size()>=expected || !coreDimensions(core,j.size) || !mesh.isValid() || a.id==b.id ||
       !poses.collect(cache,a.id,a.pose,a.distance) || !poses.collect(cache,b.id,b.pose,b.distance)) return false;
    j.base=geometry.preparedBase(mesh.triangleMesh);
    if(j.base==PX_MAX_U32) return false;
    j.type=PxU32(core.getCoreType());
    j.scale=mesh.scale.scale;
    j.margin=core.getMargin();
    j.rotation=mesh.scale.rotation;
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
    updateBindings(buffers,4);
    bind(target);
    const PxU32 rows=(size()+65534)/65535,width=(size()+rows-1)/rows;
    const PxU32 params[]={size(),width,geometry.size(),poses.count()};
    vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),params);
    vkCmdDispatch(target,width,rows,1);
    return true;
}

}}
