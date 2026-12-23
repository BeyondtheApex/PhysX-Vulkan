// SPDX-License-Identifier: Apache-2.0
#include "SDFMeshes.h"

namespace physx { namespace vk {
namespace {
void order(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_INDIRECT_COMMAND_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    const VkPipelineStageFlags gpu=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT;
    vkCmdPipelineBarrier(cmd,gpu,gpu|VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,0,1,&b,0,nullptr,0,nullptr);
}
}

SDFMeshes::~SDFMeshes()
{
    Buffer* buffers[]={&packet,&poseUpload,&transforms,&pairs,&roots};
    for(auto* b:buffers) b->destroy(assemble.device);
}

bool SDFMeshes::grow(Buffer& buffer,VkDeviceSize bytes,bool host)
{
    if(buffer.size>=bytes) return true;
    const VkDeviceSize limit=assemble.ctx.properties.limits.maxStorageBufferRange;
    Buffer temp;
    if(bytes>limit || !temp.create(assemble.ctx,PxMin(limit,bytes+bytes/2),host,&buffer==&pairs))
    {
        temp.destroy(assemble.device);
        return false;
    }
    buffer.destroy(assemble.device);
    buffer=temp;
    return true;
}

bool SDFMeshes::begin(PxU32 managers)
{
    static_assert(sizeof(Shape)==64 && sizeof(Job)==144 && offsetof(Shape,base)==32,"SDF input ABI");
    jobs.clear();
    poses.begin();
    recorded=false;
    owner=nullptr;
    poseCache=nullptr;
    expected=directions=triangles=kernels=0;
    if(VkDeviceSize(managers)*sizeof(Job)>assemble.ctx.properties.limits.maxStorageBufferRange ||
       !jobs.reserve(managers)) return false;
    expected=managers;
    return true;
}

bool SDFMeshes::add(const SceneMeshes& geometry,const SceneShapeCache& cache,
                    const SdfInstance& a,const SdfInstance& b,PxU32 manager,PxU32 seed,bool modifiable)
{
    if(recorded || jobs.size()>=expected || a.id==b.id ||
       (owner && (owner!=&geometry || revision!=geometry.revision() || poseCache!=&cache))) return false;
    Job job={};
    for(unsigned i=0;i<2;++i)
    {
        const auto& in=i ? b : a;
        const auto& g=in.geometry;
        auto* mesh=g.triangleMesh;
        const auto& scale=g.scale;
        if(!mesh || !in.pose.isValid() || !PxIsFinite(in.distance) || !scale.rotation.isUnit() ||
           !scale.scale.isFinite() || !scale.isValidForTriangleMesh()) return false;
        auto& s=job.shapes[i];
        s.scale=scale.scale;
        s.rotation=scale.rotation;
        s.pose=in.id;
        s.material=in.material;
        s.base=geometry.preparedBase(mesh);
        s.slot=mesh->getSDF() ? in.slot : PX_MAX_U32;
        s.prefer=PxU32(mesh->getPreferSDFProjection());
        s.vertices=mesh->getNbVertices();
        s.triangles=mesh->getNbTriangles();
        if(s.base==PX_MAX_U32 || !s.triangles || !s.vertices ||
           (mesh->getSDF() && s.slot==PX_MAX_U32)) return false;
    }
    const auto& x=job.shapes[0];
    const auto& y=job.shapes[1];
    const bool field0=x.slot!=PX_MAX_U32,field1=y.slot!=PX_MAX_U32;
    if(!field0 && !field1) return false;
    // Only the total extents depend on CPU-visible topology. GPU code
    // selects the primary SDF and assigns the two directional ranges.
    const VkDeviceSize n=VkDeviceSize(triangles)+(field1 ? x.triangles : 0)+(field0 ? y.triangles : 0);
    const PxU32 m=directions+PxU32(field0)+PxU32(field1);
    const VkDeviceSize limit=assemble.ctx.properties.limits.maxStorageBufferRange;
    if(n>PX_MAX_U32 || VkDeviceSize(m)*(sizeof(SdfPair)+sizeof(SdfSource))+
       VkDeviceSize(expected)*(sizeof(SdfFrame)+sizeof(SdfOverlap))+16*(1+(expected+127)/128)>limit ||
       !poses.collect(cache,a.id,a.pose,a.distance) || !poses.collect(cache,b.id,b.pose,b.distance)) return false;
    job.firstRoot=triangles;
    job.firstPair=directions;
    job.manager=manager;
    job.seed=seed;
    job.shapes[0].modifiable=PxU32(modifiable);
    kernels|=modifiable ? SDFQueue::eMODIFIABLE : SDFQueue::eREGULAR;
    owner=&geometry;
    revision=geometry.revision();
    poseCache=&cache;
    jobs.pushBack(job);
    triangles=PxU32(n);
    directions=m;
    return true;
}

bool SDFMeshes::record(VkCommandBuffer cmd,const SceneMeshes& geometry,const SceneShapeCache& cache,
                       const Buffer& atlas,PxU32 slots)
{
    if(!cmd || recorded || !expected || owner!=&geometry || poseCache!=&cache || jobs.size()!=expected ||
       !geometry.ready(assemble.ctx) || revision!=geometry.revision() || !slots || !atlas.handle ||
       atlas.handle==geometry.buffer().handle || atlas.handle==cache.gpu.handle ||
       atlas.handle==roots.handle || atlas.handle==pairs.handle ||
       atlas.size>assemble.ctx.properties.limits.maxStorageBufferRange ||
       atlas.size<4*(VkDeviceSize(slots)+1) || !geometry.buffer().handle || !geometry.size()) return false;
    static const PxU32 overlapCode[]={
#include "SDFOverlap.inl"
    };
    static const PxU32 scanCode[]={
#include "SDFMeshScan.inl"
    };
    static const PxU32 buildCode[]={
#include "SDFMeshPairs.inl"
    };
    static const PxU32 expandCode[]={
#include "SDFMeshRoots.inl"
    };
    // Bound speculative allocation on broadphase spikes. Keep the high
    // water mark for subsequent frames and grow to measured demand.
    const PxU32 initial=PxMin(triangles,PxMax(65536u,capacity()));
    if((!filter.pipeline && (filter.pool || !filter.create(overlapCode,sizeof(overlapCode),sizeof(Params),4))) ||
       (!scan.pipeline && (scan.pool || !scan.create(scanCode,sizeof(scanCode),sizeof(Params),1))) ||
       (!assemble.pipeline && (assemble.pool || !assemble.create(buildCode,sizeof(buildCode),sizeof(Params),4))) ||
       (!expand.pipeline && (expand.pool || !expand.create(expandCode,sizeof(expandCode),sizeof(Params),4))) ||
       !grow(packet,VkDeviceSize(expected)*sizeof(Job),true) || !grow(poseUpload,poses.uploadBytes(),true) ||
       !grow(transforms,poses.bytes(),false) || !grow(pairs,pairBytes(),false) ||
       !grow(roots,VkDeviceSize(initial)*sizeof(SdfTriangle),false)) return false;
    auto* dst=static_cast<Job*>(packet.mapped);
    for(PxU32 i=0;i<expected;++i)
    {
        dst[i]=jobs[i];
        for(auto& s:dst[i].shapes) s.pose=poses.transform(s.pose);
    }
    if(!poses.record(cmd,cache,poseUpload,transforms)) return false;
    const Buffer* boxes[]={&packet,&transforms,&geometry.buffer(),&pairs};
    dispatch(cmd,filter,boxes,expected,geometry.size());
    const Buffer* sums[]={&pairs};
    dispatch(cmd,scan,sums,1,capacity());
    const Buffer* descriptors[]={&packet,&transforms,&pairs,&atlas};
    dispatch(cmd,assemble,descriptors,expected,slots);
    const Buffer* vertices[]={&geometry.buffer(),&pairs,&roots,&atlas};
    dispatch(cmd,expand,vertices,capacity(),geometry.size());
    field=atlas.handle;
    fieldBytes=atlas.size;
    fieldSlots=slots;
    recorded=true;
    return true;
}

void SDFMeshes::dispatch(VkCommandBuffer cmd,ComputePass& stage,const Buffer* const* buffers,
                         PxU32 count,PxU32 limit)
{
    stage.updateBindings(buffers,&stage==&scan ? 1 : 4);
    stage.bind(cmd);
    const PxU32 groups=(count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    const Params p={count,width*128,directions,limit,expected};
    vkCmdPushConstants(cmd,stage.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    if(&stage==&expand) vkCmdDispatchIndirect(cmd,pairs.handle,dispatchOffset());
    else vkCmdDispatch(cmd,width,height,1);
    order(cmd);
}

bool SDFMeshes::retryRoots(VkCommandBuffer cmd,const SceneMeshes& geometry,const Buffer& atlas,
                           const SdfQueueStatus& status)
{
    if(!cmd || !recorded || status.error!=SdfQueueStatus::eROOT_OVERFLOW || status.published ||
       status.requiredWork<=capacity() || status.requiredWork>triangles || owner!=&geometry ||
       !geometry.ready(assemble.ctx) || geometry.revision()!=revision || field!=atlas.handle ||
       fieldBytes!=atlas.size || !grow(roots,VkDeviceSize(status.requiredWork)*sizeof(SdfTriangle),false)) return false;
    const Buffer* sums[]={&pairs};
    dispatch(cmd,scan,sums,1,capacity());
    const Buffer* vertices[]={&geometry.buffer(),&pairs,&roots,&atlas};
    dispatch(cmd,expand,vertices,capacity(),geometry.size());
    return true;
}

bool SDFMeshes::traverse(VkCommandBuffer cmd,SDFQueue& queue,const Buffer& atlas,PxU32 slots) const
{
    return recorded && atlas.handle==field && atlas.size==fieldBytes && slots==fieldSlots && &queue.ctx==&assemble.ctx &&
           queue.record(cmd,atlas,slots,roots,capacity(),pairs,directions,PxU32(dispatchOffset()/4)+3,kernels);
}
} }
