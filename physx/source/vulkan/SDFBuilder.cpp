// SPDX-License-Identifier: Apache-2.0
#include "PxVulkanSDFBuilder.h"
#include "ComputePass.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
struct Params
{
    PxU32 width,height,depth,count;
    PxVec3 origin;
    PxU32 triangles;
    PxVec3 spacing;
    PxU32 vertices;
    PxU32 stage,base,items,row;
};
static_assert(sizeof(Params)==64,"SDFBuilder push constant layout");

struct Scratch
{
    VkDevice device;
    Buffer upload,input,tree,dense,fixes,output;
    explicit Scratch(VkDevice d) : device(d) {}
    ~Scratch()
    {
        output.destroy(device);
        fixes.destroy(device);
        dense.destroy(device);
        tree.destroy(device);
        input.destroy(device);
        upload.destroy(device);
    }
};

void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkAccessFlags from,
             VkPipelineStageFlags dst,VkAccessFlags to)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=from;
    b.dstAccessMask=to;
    vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
}

bool invalid(const char* message)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan SDF builder: %s",message);
    return false;
}

struct Pack
{
    PxU32 w,h,d,size;
    PxU32 nx,ny,nz,bytes;
    PxU32 stage,items,row,slots,base,next;
    float band,error;
};
static_assert(sizeof(Pack)==64,"SDFCompress push constant layout");

float decoded(PxU32 key)
{
    const PxU32 bits=key^((key>>31)?0x80000000u:0xffffffffu);
    float value;
    std::memcpy(&value,&bits,4);
    return value;
}

class SDFBuilder final : public PxSDFBuilder, public PxUserAllocated
{
    ComputePass pass,compress;
    PxMutex lock;

    bool dispatch(Params& p,PxU32 stage,PxU32 count,PxU32 base=0)
    {
        const auto& limits=pass.ctx.properties.limits;
        const PxU32 groups=(count+127)/128;
        const PxU32 x=PxMin(groups,limits.maxComputeWorkGroupCount[0]);
        const PxU32 y=1+(groups-1)/x;
        if(y>limits.maxComputeWorkGroupCount[1]) return invalid("dispatch exceeds device limits");
        p.stage=stage;
        p.base=base;
        p.items=count;
        p.row=x*128;
        vkCmdPushConstants(pass.cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(pass.cmd,x,y,1);
        barrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        return true;
    }
public:
    explicit SDFBuilder(Context& context) : pass(context),compress(context) {}
    bool init()
    {
        static const PxU32 code[]={
#include "SDFBuilder.inl"
        };
        return pass.create(code,sizeof(code),sizeof(Params),4);
    }
    void release() override { PX_DELETE_THIS; }

    bool buildSDF(const PxVec3* vertices,PxU32 numVertices,const PxU32* indices,PxU32 numIndices,
                  PxU32 width,PxU32 height,PxU32 depth,const PxVec3& lo,const PxVec3& hi,
                  bool centered,PxReal* sdf,CUstream stream) override
    {
        if(!sdf) return invalid("missing output storage");
        PxMutex::ScopedLock guard(lock);
        Scratch b(pass.device);
        return dense(b,vertices,numVertices,indices,numIndices,width,height,depth,lo,hi,centered,sdf,stream);
    }

private:
    bool dense(Scratch& b,const PxVec3* vertices,PxU32 numVertices,const PxU32* indices,PxU32 numIndices,
               PxU32 width,PxU32 height,PxU32 depth,const PxVec3& lo,const PxVec3& hi,
               bool centered,PxReal* sdf,CUstream stream)
    {
        if(stream) return invalid("a CUDA stream cannot order Vulkan work");
        if(!vertices || !indices || !numVertices || !numIndices || numIndices%3 ||
           !width || !height || !depth || !lo.isFinite() || !hi.isFinite())
            return invalid("invalid triangle or grid arguments");
        const PxU64 maxBytes=pass.ctx.properties.limits.maxStorageBufferRange;
        const PxU64 inputBytes=12ull*numVertices+4ull*numIndices;
        const PxU32 triangles=numIndices/3;
        const PxU64 treeBytes=64ull*triangles;
        if(inputBytes>maxBytes || treeBytes>maxBytes || PxU64(width)*height>(maxBytes/8-1)/depth)
            return invalid("mesh or sample workspace exceeds maxStorageBufferRange");
        const PxVec3 size=hi-lo;
        const PxVec3 step(size.x/width,size.y/height,size.z/depth);
        if(!step.isFinite() || step.minElement()<=0) return invalid("invalid sample spacing");
        for(PxU32 i=0;i<numVertices;++i) if(!vertices[i].isFinite()) return invalid("non-finite vertex");
        for(PxU32 i=0;i<numIndices;++i) if(indices[i]>=numVertices) return invalid("invalid triangle index");
        const PxU32 count=width*height*depth;
        Params params={width,height,depth,count,centered?lo+step*.5f:lo,triangles,step,numVertices,0,0,0,0};
        Context& ctx=pass.ctx;
        const PxU32 readback=sdf?count:0;
        if(!b.upload.create(ctx,inputBytes,true) || !b.input.create(ctx,inputBytes,false) ||
           !b.tree.create(ctx,treeBytes,false) || !b.dense.create(ctx,4ull*count,false) ||
           !b.fixes.create(ctx,8ull*(1+count),false) || !b.output.create(ctx,4ull*(readback+1),true,false,true))
            return false;
        std::memcpy(b.upload.mapped,vertices,12ull*numVertices);
        std::memcpy(static_cast<PxU8*>(b.upload.mapped)+12ull*numVertices,indices,4ull*numIndices);
        const Buffer* bindings[]={&b.input,&b.tree,&b.dense,&b.fixes};
        pass.updateBindings(bindings,4);
        if(!pass.begin()) return false;
        VkCommandBuffer cmd=pass.cmd;
        VkBufferCopy copy={0,0,inputBytes};
        vkCmdCopyBuffer(cmd,b.upload.handle,b.input.handle,1,&copy);
        vkCmdFillBuffer(cmd,b.fixes.handle,0,8,0);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        pass.bind();
        if(!dispatch(params,0,triangles)) return false;
        // The implicit heap stores leaves [T,2T), parents [1,T).
        PxU32 level=1;
        while(level<triangles) level*=2;
        while(level>1)
        {
            level/=2;
            if(!dispatch(params,1,PxMin(level,triangles-level),level)) return false;
        }
        if(!dispatch(params,2,count) || !dispatch(params,3,count) || !dispatch(params,4,count)) return false;
        barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
        if(sdf)
        {
            copy={0,0,4ull*count};
            vkCmdCopyBuffer(cmd,b.dense.handle,b.output.handle,1,&copy);
        }
        copy={4,4ull*readback,4};
        vkCmdCopyBuffer(cmd,b.fixes.handle,b.output.handle,1,&copy);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        if(!pass.finish()) return false;
        if(static_cast<PxU32*>(b.output.mapped)[readback]) return invalid("non-finite distance");
        if(sdf) std::memcpy(sdf,b.output.mapped,4ull*count);
        return true;
    }

    bool runPack(Pack& p,PxU32 stage,PxU32 items,PxU32 base=0,PxU32 next=0)
    {
        const auto& limits=compress.ctx.properties.limits;
        const PxU32 groups=(stage==1 || stage==4)?items:(items+127)/128;
        p.stage=stage;
        p.items=items;
        p.row=PxMin(groups,limits.maxComputeWorkGroupCount[0]);
        p.base=base;
        p.next=next;
        const PxU32 rows=1+(groups-1)/p.row;
        if(rows>limits.maxComputeWorkGroupCount[1]) return invalid("compression dispatch exceeds device limits");
        vkCmdPushConstants(compress.cmd,compress.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(compress.cmd,p.row,rows,1);
        barrier(compress.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        return true;
    }
    bool buildSparseSDF(const PxVec3* vertices,PxU32 numVertices,const PxU32* indices,PxU32 numIndices,
        PxU32 width,PxU32 height,PxU32 depth,const PxVec3& lo,const PxVec3& hi,PxReal band,PxU32 size,
        PxSdfBitsPerSubgridPixel::Enum bits,PxArray<PxReal>& coarse,PxArray<PxU32>& slots,PxArray<PxU8>& packed,
        PxReal& minimum,PxReal& maximum,PxU32& nx,PxU32& ny,PxU32& nz,CUstream stream) override
    {
        if(!size || !width || !height || !depth || width==PX_MAX_U32 || height==PX_MAX_U32 || depth==PX_MAX_U32 ||
           width%size || height%size || depth%size || (bits!=1 && bits!=2 && bits!=4) || !PxIsFinite(band) || band<0)
            return invalid("invalid sparse SDF dimensions, band or format");
        PxMutex::ScopedLock guard(lock);
        const PxVec3 extent=hi-lo;
        const PxVec3 delta(extent.x/width,extent.y/height,extent.z/depth);
        const float error=1.e-6f*extent.magnitude();
        if(!PxIsFinite(error)) return invalid("invalid sparse SDF extent");
        Scratch b(pass.device);
        if(!dense(b,vertices,numVertices,indices,numIndices,width+1,height+1,depth+1,lo,hi+delta,false,nullptr,stream))
            return false;
        static const PxU32 code[]={
#include "SDFCompress.inl"
        };
        if(!compress.pipeline && !compress.create(code,sizeof(code),sizeof(Pack),3)) return false;
        Context& ctx=pass.ctx;
        b.input.destroy(pass.device);
        b.upload.destroy(pass.device);
        b.tree.destroy(pass.device);
        b.fixes.destroy(pass.device);
        b.output.destroy(pass.device);
        // Dense size validation bounds both counts and (size+1)^3.
        const PxU32 w=width/size,h=height/size,d=depth/size;
        const PxU32 samples=(w+1)*(h+1)*(d+1);
        const PxU32 blocks=w*h*d;
        Pack p={w,h,d,size,0,0,0,PxU32(bits),0,0,0,4+samples,0,0,band,error};
        struct Level { PxU32 base,count; };
        Level levels[6]; // ceil(log_128(2^32)) plus one
        PxU32 n=0,words=p.slots;
        for(PxU32 count=blocks;;count=(count+127)/128)
        {
            levels[n++]={words,count};
            words+=count;
            if(count<=128) break;
        }
        if(!b.tree.create(ctx,4ull*words,false) || !b.output.create(ctx,4ull*(p.slots+blocks),true,false,true) ||
           !b.input.create(ctx,4,false)) return false;
        const Buffer* bindings[]={&b.dense,&b.tree,&b.input};
        compress.updateBindings(bindings,3);
        if(!compress.begin()) return false;
        auto cmd=compress.cmd;
        const PxU32 header[]={0,0xffffffffu,0,0};
        vkCmdUpdateBuffer(cmd,b.tree.handle,0,sizeof(header),header);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        compress.bind();
        if(!runPack(p,0,samples) || !runPack(p,1,blocks)) return false;
        for(PxU32 i=0;i<n;++i)
            if(!runPack(p,2,levels[i].count,levels[i].base,i+1<n?levels[i+1].base:0)) return false;
        for(PxU32 i=n-1;i>0;--i)
            if(!runPack(p,3,levels[i-1].count,levels[i-1].base,levels[i].base)) return false;
        auto download=[&](VkDeviceSize bytes,VkDeviceSize pixels){
            barrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT);
            const VkBufferCopy copy={0,0,bytes};
            vkCmdCopyBuffer(cmd,b.tree.handle,b.output.handle,1,&copy);
            if(pixels)
            {
                const VkBufferCopy tex={0,0,pixels};
                vkCmdCopyBuffer(cmd,b.input.handle,b.upload.handle,1,&tex);
            }
            barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
            return compress.finish();
        };
        // Only the active block count and range are needed to size the atlas.
        if(!download(16,0)) return false;
        auto* info=static_cast<const PxU32*>(b.output.mapped);
        PxU32 active=info[0];
        if(active>blocks) return invalid("invalid active block count");
        const float low=bits==4 || !active?0.f:decoded(info[1]);
        const float high=bits==4 || !active?1.f:decoded(info[2]);
        const PxU32 side=PxMax(1u,PxU32(PxCeil(PxPow(float(active),1.f/3.f))));
        p.nx=PxMin(side,active);
        active=(active+side-1)/side;
        p.ny=PxMin(side,active);
        p.nz=(active+side-1)/side;
        if(PxMax(p.nx,PxMax(p.ny,p.nz))>1024) return invalid("sparse SDF block address overflow");
        const PxU64 bytes=PxU64(p.nx)*p.ny*p.nz*(size+1)*(size+1)*(size+1)*p.bytes;
        const PxU64 aligned=(bytes+3)&~PxU64(3);
        if(aligned>ctx.properties.limits.maxStorageBufferRange || bytes>=0x80000000ull)
            return invalid("sparse SDF texture exceeds buffer or array capacity");
        if(aligned)
        {
            b.input.destroy(pass.device);
            if(!b.input.create(ctx,aligned,false) || !b.upload.create(ctx,aligned,true,false,true)) return false;
            compress.updateBindings(bindings,3);
        }
        if(!compress.begin()) return false;
        if(aligned) vkCmdFillBuffer(cmd,b.input.handle,0,aligned,0);
        barrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        compress.bind();
        if(!runPack(p,4,blocks) || !download(b.output.size,aligned)) return false;
        PxArray<PxReal> coarseOut;
        PxArray<PxU32> slotsOut;
        PxArray<PxU8> packedOut;
        if(!coarseOut.resize(samples) || !slotsOut.resize(blocks) || !packedOut.resize(PxU32(bytes))) return false;
        std::memcpy(coarseOut.begin(),info+4,4ull*samples);
        std::memcpy(slotsOut.begin(),info+p.slots,4ull*blocks);
        if(bytes) std::memcpy(packedOut.begin(),b.upload.mapped,size_t(bytes));
        coarse.swap(coarseOut);
        slots.swap(slotsOut);
        packed.swap(packedOut);
        nx=p.nx; ny=p.ny; nz=p.nz;
        minimum=low; maximum=high;
        return true;
    }

};
}
} }

physx::PxSDFBuilder* physx::PxCreateVulkanSDFBuilder(PxVulkanContext& context)
{
    auto* builder=PX_NEW(vk::SDFBuilder)(static_cast<vk::Context&>(context));
    if(builder && !builder->init()) { builder->release(); return nullptr; }
    return builder;
}
