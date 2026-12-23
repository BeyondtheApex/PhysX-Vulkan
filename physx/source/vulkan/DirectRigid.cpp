// SPDX-License-Identifier: Apache-2.0
#include "DirectRigid.h"
#include "TgsFrameData.h"
#include "geometry/PxGeometry.h"

namespace physx { namespace vk {
namespace {
struct Params
{
    PxU32 capacity,count,indexOffset,dataOffset;
    PxU32 flagsBase,historyBase,field,write;
    PxU32 rowSize,commit,stagedBase;
};
struct ShapeParams
{
    PxU32 capacity,count,vertices,stagedBase;
    PxU32 rowSize,commit,firstDynamic,flagsBase;
};
static_assert(PxGeometryType::eSPHERE==0 && PxGeometryType::eCAPSULE==2 && PxGeometryType::eBOX==3 &&
              PxGeometryType::eCONVEXMESH==5 && PxGeometryType::eGEOMETRY_COUNT==11,"shape ABI");
using R=PxRigidDynamicGPUAPIReadType;
using W=PxRigidDynamicGPUAPIWriteType;
static_assert(R::eGLOBAL_POSE==0 && R::eLINEAR_VELOCITY==1 && R::eANGULAR_VELOCITY==2 &&
    R::eLINEAR_ACCELERATION==3 && R::eANGULAR_ACCELERATION==4 &&
    W::eGLOBAL_POSE==0 && W::eLINEAR_VELOCITY==1 && W::eANGULAR_VELOCITY==2 &&
    W::eFORCE==3 && W::eTORQUE==4 && sizeof(PxTransform)==28 && sizeof(PxVec3)==12,"direct ABI");

void dependency(VkCommandBuffer target,VkPipelineStageFlags src,VkPipelineStageFlags dst)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,src,dst,0,1,&b,0,NULL,0,NULL);
}
constexpr VkPipelineStageFlags compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags transfer=VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
}

bool DirectRigid::init()
{
    static const PxU32 code[]={
#include "DirectRigid.inl"
    };
    static const PxU32 shapeCode[]={
#include "RigidShapes.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) &&
           shapesPass.create(shapeCode,sizeof(shapeCode),sizeof(ShapeParams),4);
}

bool DirectRigid::prepare(const Buffer& scene,const Buffer& indices,const Buffer& data,const Buffer& state,
                          PxU32 nodes,bool reportAccelerations,const RigidShapeStream* shapes)
{
    tracking=VK_NULL_HANDLE;
    if(!pipeline || !nodes || scene.size<VkDeviceSize(nodes)*(sizeof(TgsBodySim)+sizeof(TgsNode)) ||
       state.size<bytes(nodes,reportAccelerations,shapes!=NULL)) return false;
    if(shapes && (!shapesPass.pipeline || !shapes->count ||
       shapes->shapes.size<VkDeviceSize(shapes->count)*sizeof(RigidShape)+VkDeviceSize(shapes->vertices)*sizeof(TgsVector) ||
       shapes->results.size<VkDeviceSize(shapes->count)*2*sizeof(RigidShapeResult))) return false;
    const Buffer* buffers[]={&scene,&indices,&data,&state,shapes ? &shapes->shapes : NULL,shapes ? &shapes->results : NULL};
    for(PxU32 i=0;i<(shapes ? 6u : 4u);++i)
    {
        const Buffer& b=*buffers[i];
        if(!b.handle || !b.size || b.size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j)
            if(b.handle==buffers[j]->handle || (b.memory && b.memory==buffers[j]->memory)) return false;
    }
    updateBindings(buffers,4);
    shapeCount=shapes ? shapes->count : 0;
    if(shapes)
    {
        vertices=shapes->vertices;
        const Buffer* bindings[]={&scene,&state,&shapes->shapes,&shapes->results};
        shapesPass.updateBindings(bindings,4);
    }
    tracking=state.handle;
    capacity=nodes;
    accelerations=reportAccelerations;
    indexBytes=indices.size;
    dataBytes=data.size;
    return true;
}

bool DirectRigid::resetStatus(VkCommandBuffer target)
{
    if(!target || !tracking) return false;
    dependency(target,all,transfer);
    vkCmdFillBuffer(target,tracking,0,4,0);
    dependency(target,transfer,compute|transfer);
    return true;
}

void DirectRigid::updateShapes(VkCommandBuffer target,PxU32 firstDynamic)
{
    const PxU32 groups=(shapeCount+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    ShapeParams p={capacity,shapeCount,vertices,firstDynamic ? 0u : PxU32(bytes(capacity,accelerations)/4),
                   width*128,0,firstDynamic,PxU32(flagsOffset(capacity)/4)};
    shapesPass.bind(target);
    for(;p.commit<2;++p.commit)
    {
        vkCmdPushConstants(target,shapesPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
        dependency(target,compute,p.commit ? all : compute);
    }
}

bool DirectRigid::refreshIntegrated(VkCommandBuffer target,PxU32 firstDynamic)
{
    if(!target || !tracking || !shapeCount || !firstDynamic) return false;
    dependency(target,all,compute);
    updateShapes(target,firstDynamic);
    return true;
}

bool DirectRigid::record(VkCommandBuffer target,bool write,PxU32 field,PxU32 count,VkDeviceSize indices,VkDeviceSize data)
{
    const VkDeviceSize stride=field ? sizeof(PxVec3) : sizeof(PxTransform);
    if(!target || !tracking || field>4 || (!write && field>=3 && !accelerations) ||
       ((indices|data)&3) || indices>indexBytes || count>(indexBytes-indices)/4 ||
       data>dataBytes || count>(dataBytes-data)/stride) return false;
    if(!count) return true;

    const PxU32 groups=(count+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    Params p={capacity,count,PxU32(indices/4),PxU32(data/4),PxU32(flagsOffset(capacity)/4),
              accelerations ? PxU32(historyOffset(capacity)/4) : 0u,field,PxU32(write),width*128,0,
              shapeCount && write && field==0 ? PxU32(bytes(capacity,accelerations)/4) : 0u};
    dependency(target,all,transfer|compute);
    if(write)
    {
        vkCmdFillBuffer(target,tracking,4,flagsOffset(capacity)-4,0);
        dependency(target,transfer,compute);
    }
    bind(target);
    for(;p.commit<2;++p.commit)
    {
        if(p.commit && p.stagedBase)
        {
            updateShapes(target,0);
            bind(target);
        }
        vkCmdPushConstants(target,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
        dependency(target,compute,p.commit ? all : compute);
    }
    return true;
}
} }
