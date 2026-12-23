// SPDX-License-Identifier: Apache-2.0
#include "NpScene.h"
#include "NpCheck.h"
#include "SceneSDF.h"
#include "SceneDynamics.h"
#include "PxvGeometry.h"
#include "mesh/GuTriangleMesh.h"

namespace physx { namespace vk {
namespace {
struct Params
{
    PxU32 count,stride,slots,width;
    PxU32 indices,counts,points,results;
    PxU32 status,stage;
};
// Word addresses, except for fine-grid byte widths. Packed as cooked,
// including quantized subgrids and the original 10:10:10 block indices.
struct Field
{
    PxVec3 lower;
    float spacing;
    PxU32 x,y,z,block;
    PxU32 coarse,starts,fine,bytes;
    PxU32 sx,sy,sz;
    float minimum,range;
};
bool valid(const Gu::SDF& s)
{
    const auto& d=s.mDims;
    if(!d.x || !d.y || !d.z || !s.mSdf || !(s.mSpacing>0) || !PxIsFinite(s.mSpacing) ||
       !PxIsFinite(1.f/s.mSpacing) || !s.mMeshLower.isFinite()) return false;
    auto volume=[](PxU32 x,PxU32 y,PxU32 z,PxU32 n) {
        return PxU64(x)*y<=n && PxU64(x)*y*z==n;
    };
    const PxU32 b=s.mSubgridSize;
    if(!b) return volume(d.x,d.y,d.z,s.mNumSdfs) && !s.mNumStartSlots && !s.mNumSubgridSdfs;
    if(b==PX_MAX_U32 || d.x%b || d.y%b || d.z%b || !s.mSubgridStartSlots ||
       !volume(d.x/b,d.y/b,d.z/b,s.mNumStartSlots) ||
       !volume(d.x/b+1,d.y/b+1,d.z/b+1,s.mNumSdfs)) return false;
    const auto& t=s.mSdfSubgrids3DTexBlockDim;
    const PxU32 bytes=s.mBytesPerSparsePixel;
    if((bytes!=1 && bytes!=2 && bytes!=4) || s.mNumSubgridSdfs%bytes ||
       !PxIsFinite(s.mSubgridsMinSdfValue) || !PxIsFinite(s.mSubgridsMaxSdfValue-s.mSubgridsMinSdfValue) ||
       PxMax(t.x,PxMax(t.y,t.z))>PX_MAX_U32/(b+1) ||
       !volume(t.x*(b+1),t.y*(b+1),t.z*(b+1),s.mNumSubgridSdfs/bytes) ||
       (s.mNumSubgridSdfs && !s.mSubgridSdf)) return false;
    for(PxU32 i=0;i<s.mNumStartSlots;i++)
    {
        const PxU32 v=s.mSubgridStartSlots[i];
        if(v!=PX_MAX_U32 && ((v&1023)>=t.x || ((v>>10)&1023)>=t.y || ((v>>20)&1023)>=t.z)) return false;
    }
    return true;
}
void barrier(VkCommandBuffer cmd,VkPipelineStageFlags before,VkPipelineStageFlags after)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_WRITE_BIT|VK_ACCESS_MEMORY_READ_BIT;
    vkCmdPipelineBarrier(cmd,before,after,0,1,&b,0,nullptr,0,nullptr);
}
bool fits(VkDeviceSize bytes,VkDeviceSize offset,VkDeviceSize length)
{
    return !(offset&3) && offset<=bytes && length<=bytes-offset;
}
}

SceneSDF::~SceneSDF()
{
    wait();
    staged.destroy(device);
    upload.destroy(device);
    atlas.destroy(device);
}

PxU32 SceneSDF::indexOf(const PxsShapeCore& shape) const
{
    auto* entry=ids.find(&shape);
    return entry ? entry->second : PX_MAX_U32;
}

bool SceneSDF::track(const PxsShapeCore& shape,bool added)
{
    const PxU32 id=indexOf(shape);
    if(id!=PX_MAX_U32)
    {
        auto& slot=slots[id];
        if(added) { ++slot.refs; return true; }
        if(!--slot.refs)
        {
            ids.erase(&shape);
            dirty|=slot.field!=nullptr;
            slot={nullptr,0,firstFree};
            firstFree=id;
        }
        return true;
    }
    if(!added) return false;
    const Gu::SDF* field=nullptr;
    const PxGeometry& g=shape.mGeometry.getGeometry();
    if(g.getType()==PxGeometryType::eTRIANGLEMESH)
    {
        const auto* mesh=static_cast<const PxTriangleMeshGeometry&>(g).triangleMesh;
        if(mesh && mesh->getSDF()) field=&static_cast<const Gu::TriangleMesh*>(mesh)->getSdfDataFast();
    }
    PxU32 index=firstFree;
    if(index==PX_MAX_U32)
    {
        index=slots.size();
        if(index==PX_MAX_U32 || (index>=slots.capacity() && !slots.reserve(PxMax(32u,2*index))) ||
           !slots.resize(index+1)) return false;
    }
    else firstFree=slots[index].next;
    slots[index]={field,1,PX_MAX_U32};
    dirty|=field!=nullptr;
    return ids.insert(&shape,index);
}

bool SceneSDF::grow(Buffer& dst,VkDeviceSize bytes,bool host)
{
    if(dst.size>=bytes) return true;
    Buffer tmp;
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit || !tmp.create(ctx,PxMin(limit,PxMax<VkDeviceSize>(bytes,256)),host))
    {
        tmp.destroy(device);
        return false;
    }
    dst.destroy(device);
    dst=tmp;
    return true;
}

bool SceneSDF::pack(VkDeviceSize& bytes)
{
    static_assert(sizeof(Field)==68 && offsetof(Field,coarse)==32 && offsetof(Field,minimum)==60,"SDF atlas ABI");
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    PxHashMap<const Gu::SDF*,PxU32> offsets(0);
    PxArray<const Gu::SDF*> unique;
    VkDeviceSize words=1+VkDeviceSize(slots.size());
    for(const Slot& slot:slots) if(slot.field && !offsets.find(slot.field))
    {
        const auto& s=*slot.field;
        if(words>limit/4 || !valid(s) || !offsets.insert(slot.field,PxU32(words))) return false;
        unique.pushBack(slot.field);
        words+=sizeof(Field)/4+VkDeviceSize(s.mNumSdfs)+s.mNumStartSlots+(VkDeviceSize(s.mNumSubgridSdfs)+3)/4;
    }
    if(words>limit/4) return false;
    bytes=words*4;
    if(!grow(atlas,bytes,false) || !grow(upload,bytes,true)) return false;
    auto* dst=static_cast<PxU32*>(upload.mapped);
    dst[0]=0;
    for(PxU32 i=0;i<slots.size();++i)
        dst[1+i]=slots[i].field ? offsets.find(slots[i].field)->second : 0;
    for(const auto* sdf:unique)
    {
        const auto& s=*sdf;
        const auto& d=s.mDims;
        const auto& t=s.mSdfSubgrids3DTexBlockDim;
        const PxU32 base=offsets.find(sdf)->second,b=s.mSubgridSize;
        const PxU32 coarse=base+sizeof(Field)/4,starts=coarse+s.mNumSdfs,fine=starts+s.mNumStartSlots;
        const Field h={s.mMeshLower,s.mSpacing,d.x,d.y,d.z,b,coarse,starts,fine,s.mBytesPerSparsePixel,
                       t.x*(b+1),t.y*(b+1),t.z*(b+1),s.mSubgridsMinSdfValue,s.mSubgridsMaxSdfValue-s.mSubgridsMinSdfValue};
        PxMemCopy(dst+base,&h,sizeof(h));
        PxMemCopy(dst+coarse,s.mSdf,size_t(s.mNumSdfs)*4);
        if(b) PxMemCopy(dst+starts,s.mSubgridStartSlots,size_t(s.mNumStartSlots)*4);
        if(s.mNumSubgridSdfs)
        {
            dst[fine+(s.mNumSubgridSdfs-1)/4]=0;
            PxMemCopy(dst+fine,s.mSubgridSdf,s.mNumSubgridSdfs);
        }
    }
    tableSize=slots.size();
    return true;
}

bool SceneSDF::submit(const PxVulkanSDFQuery& r)
{
    static_assert(sizeof(Params)==40 && sizeof(PxVec4)==16 && sizeof(PxShapeGPUIndex)==4,"SDF query ABI");
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    const VkDeviceSize rows=VkDeviceSize(r.count)*4,total=VkDeviceSize(r.count)*r.maxPointCount;
    if(!r.input || !r.output || r.input==r.output || !total || total>limit/16 ||
       r.inputBytes>limit || r.outputBytes>limit || !fits(r.inputBytes,r.indices,rows) ||
       !fits(r.inputBytes,r.counts,rows) || !fits(r.inputBytes,r.points,total*16) ||
       !fits(r.outputBytes,r.results,total*16) || (r.signal && (r.signal==r.wait || r.statusOffset==VK_WHOLE_SIZE)) ||
       (r.statusOffset!=VK_WHOLE_SIZE && (!fits(r.outputBytes,r.statusOffset,4) ||
        (r.statusOffset>=r.results && r.statusOffset<r.results+total*16)))) return false;
    if(!wait()) return false;
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "SceneSDF.inl"
        };
        if(!create(code,sizeof(code),sizeof(Params),4)) return false;
    }
    VkDeviceSize bytes=0;
    if(!reserve(1,0) || !grow(staged,total*16,false) || (dirty && !pack(bytes)) || !begin()) return false;
    Buffer input,output;
    input.handle=r.input;
    input.size=r.inputBytes;
    output.handle=r.output;
    output.size=r.outputBytes;
    const Buffer* bindings[]={&atlas,&input,&output,&staged};
    updateBindings(bindings,4);
    const auto transfer=VK_PIPELINE_STAGE_TRANSFER_BIT,compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkPipelineStageFlags all=VK_PIPELINE_STAGE_ALL_COMMANDS_BIT|VK_PIPELINE_STAGE_HOST_BIT;
    barrier(cmd,all,transfer|compute);
    if(bytes)
    {
        const VkBufferCopy region={0,0,bytes};
        vkCmdCopyBuffer(cmd,upload.handle,atlas.handle,1,&region);
    }
    else vkCmdFillBuffer(cmd,atlas.handle,0,4,0);
    barrier(cmd,transfer,compute);
    bind();
    const PxU32 groups=PxU32((total+127)/128),height=(groups+65534)/65535,width=(groups+height-1)/height;
    Params p={r.count,r.maxPointCount,tableSize,width*128,PxU32(r.indices/4),PxU32(r.counts/4),
              PxU32(r.points/4),PxU32(r.results/4),r.statusOffset==VK_WHOLE_SIZE ? PX_MAX_U32 : PxU32(r.statusOffset/4),0};
    for(;p.stage<2;p.stage++)
    {
        vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(cmd,width,height,1);
        barrier(cmd,compute,p.stage==0 ? compute : all);
    }
    const VkBufferCopy status={0,0,4};
    vkCmdCopyBuffer(cmd,atlas.handle,packet.handle,1,&status);
    barrier(cmd,transfer,all);
    if(!finishRead(r.wait,r.signal)) return false;
    dirty=false;
    return true;
}
} }

bool physx::PxEvaluateVulkanSDFDistances(PxScene& scene,PxVulkanContext& context,const PxVulkanSDFQuery& request)
{
    auto& np=static_cast<NpScene&>(scene);
    NP_WRITE_CHECK(&np);
    Sc::Scene& sc=np.getScScene();
    if(!sc.isUsingVulkanDynamics() || np.isAPIWriteForbidden() ||
       np.getSimulationStage()!=Sc::SimulationStage::eCOMPLETE) return false;
    return vk::evaluateSDF(*sc.getDynamicsContext(),context,request);
}
