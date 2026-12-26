// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanDeformableSkinning.h"
#include "ComputePass.h"
#include <cmath>

namespace physx
{
namespace
{
using Mesh = PxVulkanSkinningMesh;
static_assert(sizeof(PxTriangleMeshEmbeddingInfo)==16 && sizeof(PxTetrahedronMeshEmbeddingInfo)==16,
              "Skinning records must occupy four scalar words");

struct Push
{
    PxU32 vertex, normal, element, embedding, output;
    PxU32 vertexStep, normalStep, outputStep;
    PxU32 vertices, elements, volume;
    float thickness;
    PxU32 stage, first, count, step;
};

struct View
{
    VkDescriptorBufferInfo binding;
    VkDeviceSize begin, end;
    PxU32 stride;
    bool writable;

    bool conflicts(const View& other) const
    {
        if(binding.buffer!=other.binding.buffer || (!writable && !other.writable) ||
           end<=other.begin || other.end<=begin) return false;
        if(stride && stride==other.stride)
        {
            const VkDeviceSize distance=(begin>other.begin?begin-other.begin:other.begin-begin)%stride;
            if(distance>=12 && stride-distance>=12) return false;
        }
        return true;
    }
};

struct Entry
{
    Push push;
    PxU32 targets;
    Push direct;
    bool fused;
    VkDescriptorBufferInfo normalElements;
    PxU32 groupCount;
};

// Three independent meshes fit in the Vulkan core 128-byte push limit.
// Use 10 bits per stride only on this path. Larger strides stay uncompressed.
struct GroupMesh
{
    PxU32 vertex,normal,element,embedding,output,strides,vertices,elements,targets;
    float thickness;
};
struct GroupPush { PxU32 op,step; GroupMesh mesh[3]; };
struct SinglePush { Push mesh; PxU32 unused[16]; };
static_assert(sizeof(GroupPush)==128 && sizeof(SinglePush)==128,"skinning dispatch layout");

// Only combine reads already proved valid against the original declarations.
// The union must fit a legal storage descriptor including its alignment prefix.
bool combine(View& a,const View& b,PxU32& left,PxU32& right,VkDeviceSize limit)
{
    if(a.binding.buffer!=b.binding.buffer) return false;
    const VkDeviceSize start=PxMin(a.binding.offset,b.binding.offset);
    const VkDeviceSize size=PxMax(a.end,b.end)-start;
    if(size>limit) return false;
    a.binding.offset=start;
    a.binding.range=size;
    left=PxU32((a.begin-start)/4);
    right=PxU32((b.begin-start)/4);
    return true;
}

void barrier(VkCommandBuffer cmd)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|
                    VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    const auto stages=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&b,0,nullptr,0,nullptr);
}

class Skinning final : public PxVulkanDeformableSkinning, public PxUserAllocated
{
    vk::ComputePass pass;
    vk::Buffer tile, report;
    PxArray<Entry> entries;
    PxArray<VkDescriptorSet> sets;
    // Temporary storage is bounded independently of the number of embeddings.
    // Each tile is consumed before the next one overwrites its gather records.
    static constexpr PxU32 tileSize=65536;

    void bindViews(PxU32 index, const View& a, const View& b, const View& c)
    {
        const VkDescriptorBufferInfo info[]={a.binding,b.binding,c.binding,{tile.handle,0,tile.size}};
        VkWriteDescriptorSet writes[4]={};
        for(PxU32 i=0;i<4;++i)
        {
            writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet=sets[index];
            writes[i].dstBinding=i;
            writes[i].descriptorCount=1;
            writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo=&info[i];
        }
        vkUpdateDescriptorSets(pass.device,4,writes,0,nullptr);
    }

    // A group uses a single arena. All original view and write-alias checks
    // run before grouping. Keep bindings for other buffers and large ranges.
    void batch(const View* views,PxU32 n)
    {
        const VkDeviceSize limit=pass.ctx.properties.limits.maxStorageBufferRange;
        for(PxU32 i=0;i<n;)
        {
            const VkBuffer arena=views[5*i].binding.buffer;
            VkDeviceSize lo=UINT64_MAX,hi=0;
            PxU32 size=0;
            for(;size<3 && size<n-i;++size)
            {
                const Entry& e=entries[i+size];
                const Push& p=e.direct;
                if(!e.fused || p.volume!=entries[i].push.volume ||
                   p.vertexStep>=1024 || p.normalStep>=1024 || p.outputStep>=1024) break;
                VkDeviceSize begin=lo,end=hi;
                bool fits=true;
                for(PxU32 j=0;j<5;++j)
                {
                    const auto& v=views[5*(i+size)+j];
                    if(!v.end) continue;
                    if(v.binding.buffer!=arena) { fits=false; break; }
                    begin=PxMin(begin,v.binding.offset);
                    end=PxMax(end,v.end);
                }
                if(!fits || end-begin>limit) break;
                lo=begin;
                hi=end;
            }
            if(size<2) { ++i; continue; }
            entries[i].groupCount=size;
            for(PxU32 j=0;j<size;++j)
            {
                const View* v=views+5*(i+j);
                Push& p=entries[i+j].direct;
                p.vertex=PxU32((v[0].begin-lo)/4);
                p.normal=p.volume?0:PxU32((v[1].begin-lo)/4);
                p.element=PxU32((v[2].begin-lo)/4);
                p.embedding=PxU32((v[3].begin-lo)/4);
                p.output=PxU32((v[4].begin-lo)/4);
            }
            const View shared={{arena,lo,hi-lo},lo,hi,0,false};
            bindViews(3*i+2,shared,shared,shared);
            i+=size;
        }
    }

    void recordGroup(VkCommandBuffer cmd,Operation op,PxU32 threads,PxU32 i)
    {
        const PxU32 size=entries[i].groupCount;
        GroupPush args={};
        PxU32 vertices=0,elements=0,targets=0;
        for(PxU32 row=0;row<size;++row)
        {
            const auto& e=entries[i+row];
            const Push& p=e.direct;
            args.mesh[row]={p.vertex,p.normal,p.element,p.embedding,p.output,
                p.vertexStep|(p.normalStep<<10)|(p.outputStep<<20),p.vertices,p.elements,e.targets,p.thickness};
            vertices=PxMax(vertices,p.vertices);
            elements=PxMax(elements,p.elements);
            targets=PxMax(targets,e.targets);
        }
        pass.bind(cmd,sets[3*i+2]);
        auto dispatch=[&](PxU32 stage,PxU32 count){
            const PxU32 groups=PxMin(1+(PxMin(count,threads)-1)/128,
                pass.ctx.properties.limits.maxComputeWorkGroupCount[0]);
            // Single-mesh vertex offsets are in words and cannot set bit 31.
            args.op=0x80000000u|(op==eVOLUME?256u:0u)|stage;
            args.step=groups*128;
            barrier(cmd);
            vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
            vkCmdDispatch(cmd,groups,size,1);
        };
        if(op==eNORMALS)
        {
            dispatch(0,vertices);
            dispatch(1,elements);
            dispatch(2,vertices);
        }
        else dispatch(5,targets);
    }

    bool record(VkCommandBuffer cmd, Operation op, PxU32 threads)
    {
        if(!cmd || !threads) return false;
        barrier(cmd);
        vkCmdFillBuffer(cmd,tile.handle,0,4,0);
        for(PxU32 i=0;i<entries.size();++i)
        {
            Push p=entries[i].push;
            if((op==eVOLUME)!=(p.volume!=0)) continue;
            if(entries[i].groupCount)
            {
                recordGroup(cmd,op,threads,i);
                i+=entries[i].groupCount-1;
                continue;
            }
            auto dispatch=[&](PxU32 stage, PxU32 count, PxU32 set){
                if(!count) return;
                barrier(cmd);
                p.stage=stage;
                p.count=count;
                const PxU32 groups=PxMin(1+(PxMin(count,threads)-1)/128,
                                         pass.ctx.properties.limits.maxComputeWorkGroupCount[0]);
                p.step=groups*128;
                pass.bind(cmd,sets[3*i+set]);
                const SinglePush args={p,{}};
                vkCmdPushConstants(cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
                vkCmdDispatch(cmd,groups,1,1);
            };
            if(op==eNORMALS)
            {
                dispatch(0,p.vertices,0);
                dispatch(1,p.elements,0);
                dispatch(2,p.vertices,0);
            }
            else if(entries[i].fused)
            {
                p=entries[i].direct;
                dispatch(5,entries[i].targets,1);
            }
            else
            {
                for(p.first=0;p.first<entries[i].targets;)
                {
                    const PxU32 count=PxMin(tileSize,entries[i].targets-p.first);
                    dispatch(3,count,1);
                    dispatch(4,count,2);
                    p.first+=count;
                }
            }
        }
        barrier(cmd);
        const VkBufferCopy copy={0,4ull*PxU32(op),4};
        vkCmdCopyBuffer(cmd,tile.handle,report.handle,1,&copy);
        return true;
    }
public:
    explicit Skinning(vk::Context& context) : pass(context) {}
    ~Skinning() override { report.destroy(pass.device); tile.destroy(pass.device); }
    void release() override { PX_DELETE_THIS; }

    bool init(const Mesh* meshes,PxU32 n)
    {
        if(!meshes || !n || n>PX_MAX_U32/12 || !entries.resize(n) || !sets.resize(3*n)) return false;
        const auto& limits=pass.ctx.properties.limits;
        const auto alignment=PxMax<VkDeviceSize>(4,limits.minStorageBufferOffsetAlignment);
        PxArray<View> views;
        if(!views.resize(5*n)) return false;
        PxU32 largest=0;
        for(PxU32 i=0;i<n;++i)
        {
            const Mesh& m=meshes[i];
            Push& p=entries[i].push;
            p={};
            if((m.type!=Mesh::eSURFACE && m.type!=Mesh::eVOLUME) ||
               !m.nbGuideVertices || (m.nbSkinnedVertices && !m.nbGuideElements) ||
               !std::isfinite(m.halfSurfaceThickness)) return false;
            p.vertices=m.nbGuideVertices;
            p.elements=m.nbGuideElements;
            p.volume=m.type==Mesh::eVOLUME?1u:0u;
            p.thickness=m.halfSurfaceThickness;
            p.vertexStep=m.vertexStride?m.vertexStride/4:3;
            p.normalStep=m.normalStride?m.normalStride/4:3;
            p.outputStep=m.skinnedStride?m.skinnedStride/4:3;
            entries[i].targets=m.nbSkinnedVertices;
            auto add=[&](PxU32 slot,VkDescriptorBufferInfo info,PxU32 count,PxU32 bytes,
                         PxU32 stride,bool writable,PxU32& offset){
                View& v=views[5*i+slot];
                if(!count)
                {
                    // An inactive descriptor still has to name a valid buffer.
                    v={views[5*i].binding,0,0,0,false};
                    return true;
                }
                if(!stride && bytes==12 && slot!=2) stride=12;
                const VkDeviceSize used=VkDeviceSize(count-1)*(stride?stride:bytes)+bytes;
                const VkDeviceSize prefix=info.offset%alignment;
                if(!info.buffer || (info.offset&3) || (stride&3) || (stride && stride<bytes) ||
                   info.range==VK_WHOLE_SIZE || info.range<used || info.offset>UINT64_MAX-info.range ||
                   used>limits.maxStorageBufferRange || prefix>limits.maxStorageBufferRange-used) return false;
                v={{info.buffer,info.offset-prefix,used+prefix},info.offset,info.offset+used,stride,writable};
                for(PxU32 k=0;k<5*i+slot;++k) if(v.conflicts(views[k])) return false;
                offset=PxU32(prefix/4);
                return true;
            };
            if(!add(0,m.guideVertices,p.vertices,12,m.vertexStride,false,p.vertex) ||
               !add(1,m.guideNormals,p.volume?0:p.vertices,12,m.normalStride,true,p.normal) ||
               !add(2,m.guideElements,p.elements,p.volume?16:12,0,false,p.element) ||
               !add(3,m.embeddings,m.nbSkinnedVertices,16,0,false,p.embedding) ||
               !add(4,m.skinnedVertices,m.nbSkinnedVertices,12,m.skinnedStride,true,p.output)) return false;
        }

        // Preserve normal-pass bindings. The direct variant uses vertex+index
        // and normal+embedding pairs. Volume evaluation does not read normals.
        // Reuse the unused gather set; disjoint buffers keep the tiled path.
        for(PxU32 i=0;i<n;++i)
        {
            Entry& e=entries[i];
            const View* v=views.begin()+5*i;
            e.groupCount=0;
            e.normalElements=v[2].binding;
            View geometry=v[0],attributes=v[3];
            Push& p=e.direct;
            p=e.push;
            e.fused=e.targets && combine(geometry,v[2],p.vertex,p.element,limits.maxStorageBufferRange) &&
                (p.volume || combine(attributes,v[1],p.embedding,p.normal,limits.maxStorageBufferRange));
            if(!e.fused) largest=PxMax(largest,e.targets);
            else
            {
                views[5*i+2].binding=geometry.binding;
                views[5*i+3].binding=attributes.binding;
            }
        }
        static const PxU32 code[]={
#include "DeformableSkinning.inl"
        };
        if(!tile.create(pass.ctx,4+28ull*PxMin(largest,tileSize),false) ||
           !report.create(pass.ctx,12,true) ||
           !pass.create(code,sizeof(code),sizeof(GroupPush),4,sets.begin(),sets.size()-1)) return false;
        sets.back()=pass.set;
        PxMemSet(report.mapped,0xff,12);
        for(PxU32 i=0;i<n;++i)
        {
            const View* v=views.begin()+5*i;
            View indices=v[2];
            indices.binding=entries[i].normalElements;
            bindViews(3*i,v[0],indices,v[1]);
            bindViews(3*i+1,v[2],v[3],v[4]);
            bindViews(3*i+2,v[0],v[1],v[4]);
        }
        batch(views.begin(),n);
        return true;
    }
    bool computeNormalVectors(VkCommandBuffer cmd,PxU32 threads) override { return record(cmd,eNORMALS,threads); }
    bool evaluateVerticesEmbeddedIntoSurface(VkCommandBuffer cmd,PxU32 threads) override { return record(cmd,eSURFACE,threads); }
    bool evaluateVerticesEmbeddedIntoVolume(VkCommandBuffer cmd,PxU32 threads) override { return record(cmd,eVOLUME,threads); }
    PxU32 getStatus(Operation op) const override
    {
        return PxU32(op)<=PxU32(eVOLUME)?static_cast<const PxU32*>(report.mapped)[op]:PX_MAX_U32;
    }
};
}

PxVulkanDeformableSkinning* PxCreateVulkanDeformableSkinning(PxVulkanContext& context,
    const PxVulkanSkinningMesh* meshes,PxU32 meshCount)
{
    auto* object=PX_NEW(Skinning)(static_cast<vk::Context&>(context));
    if(object && !object->init(meshes,meshCount))
    {
        object->release();
        return nullptr;
    }
    return object;
}
}
