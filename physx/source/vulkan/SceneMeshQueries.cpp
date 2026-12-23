// SPDX-License-Identifier: Apache-2.0
#include "SceneMeshQueries.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
constexpr VkPipelineStageFlags gpu=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
void order(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=b.srcAccessMask|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,gpu,gpu,0,1,&b,0,nullptr,0,nullptr);
}
}

SceneMeshQueries::~SceneMeshQueries()
{
    upload.destroy(build.device);
    instances.destroy(build.device);
    current.destroy(build.device);
    previous.destroy(build.device);
}

bool SceneMeshQueries::grow(Buffer& buffer,VkDeviceSize bytes,bool host)
{
    if(buffer.size>=bytes) return true;
    const VkDeviceSize limit=build.ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit) return false;
    Buffer next;
    if(!next.create(build.ctx,PxMin(limit,PxMax<VkDeviceSize>(256,bytes+bytes/2)),host))
    {
        next.destroy(build.device);
        return false;
    }
    buffer.destroy(build.device);
    buffer=next;
    return true;
}

bool SceneMeshQueries::begin(PxU32 pairs)
{
    static_assert(sizeof(MeshInstance)==160 && offsetof(MeshInstance,sdk)==96 &&
                  sizeof(MeshJob)==32 && sizeof(Params)==16,"mesh query assembly layout");
    if(VkDeviceSize(pairs)*sizeof(MeshQuery)>build.ctx.properties.limits.maxStorageBufferRange) return false;
    // A rejected batch may have changed the CPU mirror without a device
    // upload. Rebuild descriptors but keep the last published query history.
    if(expected) retained=0;
    recorded=false;
    for(PxU32 i=0;i<count;++i) indices[mirror[i].id]=PX_MAX_U32;
    expected=pairs;
    jobs.clear();
    regions.clear();
    changes=count=deviceCount=0;
    if(!pairs)
    {
        priorCount=retained=0;
        return true;
    }
    if(!build.pipeline)
    {
        static const PxU32 code[]={
#include "SceneMeshQueries.inl"
        };
        if(!build.create(code,sizeof(code),sizeof(Params),4)) return false;
    }
    return jobs.reserve(pairs) && regions.reserve(2*pairs+1);
}

void SceneMeshQueries::dirty(VkDeviceSize offset,VkDeviceSize bytes)
{
    if(regions.size() && regions.back().dstOffset+regions.back().size==offset) regions.back().size+=bytes;
    else regions.pushBack({changes,offset,bytes});
    changes+=bytes;
}

bool SceneMeshQueries::add(MeshInstance value,const SceneShapeCache& cache,const PxTransform& pose,const PxBounds3* bounds)
{
    if(recorded || count>=2*expected || value.id>=0x40000000u || find(value.id)!=PX_MAX_U32) return false;
    if(value.id>=indices.size() && !indices.resize(PxMax(value.id+1,PxMax(16u,2*indices.size())),PX_MAX_U32)) return false;
    if(count==mirror.size() && !mirror.resize(PxMax(16u,2*count))) return false;
    const PxU32 index=cache.matchPose(value.id,pose);
    value.source=bounds && index!=PX_MAX_U32 && cache.match(value.id,*bounds)!=index ? PX_MAX_U32 : index;
    if(value.source!=PX_MAX_U32) ++deviceCount;
    else
    {
        PxMemCopy(&value.sdk.rotation,&pose.q,sizeof(PxQuat));
        PxMemCopy(value.sdk.position,&pose.p,sizeof(PxVec3));
        if(bounds) PxMemCopy(value.sdk.minimum,bounds,sizeof(PxBounds3));
    }
    indices[value.id]=count;
    auto& old=mirror[count];
    const VkDeviceSize offset=VkDeviceSize(count)*sizeof(value);
    if(count>=retained) dirty(offset,sizeof(value));
    else
    {
        // Changes such as a different dense pose index usually touch one
        // row. Emit at most one copy region per instance.
        const auto* a=reinterpret_cast<const PxU8*>(&old);
        const auto* b=reinterpret_cast<const PxU8*>(&value);
        PxU32 first=0,end=sizeof(value);
        while(first<end && !std::memcmp(a+first,b+first,16)) first+=16;
        while(end>first && !std::memcmp(a+end-16,b+end-16,16)) end-=16;
        if(first<end) dirty(offset+first,end-first);
    }
    old=value;
    ++count;
    return true;
}

bool SceneMeshQueries::pair(const MeshJob& job)
{
    if(recorded || jobs.size()>=expected || job.shape>=count || job.surface>=count || job.shape==job.surface ||
       job.previous>priorCount || job.flip>1) return false;
    jobs.pushBack(job);
    return true;
}

bool SceneMeshQueries::record(VkCommandBuffer cmd,const SceneShapeCache& cache,float lengthScale)
{
    if(!cmd || recorded || !expected || jobs.size()!=expected || !PxIsFinite(lengthScale) || lengthScale<=0 ||
       (deviceCount && (!cache.published || !cache.gpu.handle ||
        cache.gpu.size<VkDeviceSize(cache.active.size())*sizeof(RigidShapeResult)))) return false;
    const VkDeviceSize shapeBytes=VkDeviceSize(count)*sizeof(MeshInstance);
    const VkDeviceSize jobBytes=VkDeviceSize(expected)*sizeof(MeshJob);
    if(instances.size<shapeBytes+jobBytes)
    {
        // The CPU mirror already contains every edit. A new device buffer
        // must also receive the unchanged rows.
        regions.clear();
        changes=0;
        dirty(0,shapeBytes);
    }
    if(!grow(instances,shapeBytes+jobBytes,false) || !grow(upload,uploadBytes(),true) ||
       !grow(current,VkDeviceSize(expected)*sizeof(MeshQuery),false)) return false;
    auto* dst=static_cast<PxU8*>(upload.mapped);
    for(const auto& r:regions)
        PxMemCopy(dst+r.srcOffset,reinterpret_cast<const PxU8*>(mirror.begin())+r.dstOffset,size_t(r.size));
    PxMemCopy(dst+changes,jobs.begin(),size_t(jobBytes));
    const VkBufferCopy jobCopy={changes,shapeBytes,jobBytes};
    order(cmd);
    if(regions.size()) vkCmdCopyBuffer(cmd,upload.handle,instances.handle,regions.size(),regions.begin());
    vkCmdCopyBuffer(cmd,upload.handle,instances.handle,1,&jobCopy);
    order(cmd);
    // Unused read-only bindings share the instance buffer on the first
    // step and when there are no integrated shapes.
    const Buffer* streams[]={&instances,deviceCount ? &cache.gpu : &instances,priorCount ? &previous : &instances,&current};
    build.updateBindings(streams,4);
    build.bind(cmd);
    const PxU32 groups=(expected+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    const Params p={expected,PxU32(shapeBytes/16),width*128,lengthScale};
    vkCmdPushConstants(cmd,build.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(cmd,width,height,1);
    order(cmd);
    recorded=true;
    return true;
}

bool SceneMeshQueries::publish()
{
    if(!recorded || !expected) return false;
    PxSwap(previous,current);
    priorCount=expected;
    retained=count;
    expected=0;
    recorded=false;
    return true;
}
} }
