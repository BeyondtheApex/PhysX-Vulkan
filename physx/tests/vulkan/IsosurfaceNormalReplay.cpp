// SPDX-License-Identifier: Apache-2.0
// Separate diagnostic. Replay the shipped mesh shader on all smoothed
// vertices and triangles captured from an unmodified IsosurfaceClient run.
// This isolates normal generation from vertex smoothing and sparse indexing.
#include <PxPhysicsAPI.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#include <cmath>
#include <vector>
using namespace physx;
namespace
{
#include "ParticleUtilityCommands.h"
constexpr PxU32 count=1024;
constexpr PxU32 maxVerts=4096,maxTris=8192;
struct Replay
{
    VkDevice d=VK_NULL_HANDLE;
    VkDescriptorSetLayout layout=VK_NULL_HANDLE;
    VkDescriptorPool pool=VK_NULL_HANDLE;
    VkPipelineLayout binding=VK_NULL_HANDLE;
    VkPipeline pipeline=VK_NULL_HANDLE;
    VkDescriptorSet sets[3]={};
    RegressionAllocation work,triangles,vertices,normals,tmp;
    ~Replay()
    {
        if(pipeline) vkDestroyPipeline(d,pipeline,nullptr);
        if(binding) vkDestroyPipelineLayout(d,binding,nullptr);
        if(pool) vkDestroyDescriptorPool(d,pool,nullptr);
        if(layout) vkDestroyDescriptorSetLayout(d,layout,nullptr);
    }
    bool init(PxVulkanDevice gpu)
    {
        d=gpu.device;
        if(!work.init(gpu,4*(4+maxVerts+3*maxTris),true) || !triangles.init(gpu,12*maxTris,true) ||
           !vertices.init(gpu,16*maxVerts,true) || !normals.init(gpu,16*maxVerts,true) ||
           !tmp.init(gpu,16*maxVerts,true)) return false;
        VkDescriptorSetLayoutBinding slots[4]={};
        for(unsigned i=0;i<4;i++) slots[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo li={};
        li.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        li.bindingCount=4;
        li.pBindings=slots;
        if(vkCreateDescriptorSetLayout(d,&li,nullptr,&layout)!=VK_SUCCESS) return false;
        const VkDescriptorPoolSize size={VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,12};
        VkDescriptorPoolCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pi.maxSets=3;
        pi.poolSizeCount=1;
        pi.pPoolSizes=&size;
        if(vkCreateDescriptorPool(d,&pi,nullptr,&pool)!=VK_SUCCESS) return false;
        VkDescriptorSetAllocateInfo ai={};
        ai.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool=pool;
        ai.descriptorSetCount=1;
        ai.pSetLayouts=&layout;
        const VkBuffer sources[]={vertices.buffer,normals.buffer,tmp.buffer};
        for(unsigned j=0;j<3;++j)
        {
            if(vkAllocateDescriptorSets(d,&ai,sets+j)!=VK_SUCCESS) return false;
            VkDescriptorBufferInfo buffers[]={{work.buffer,0,VK_WHOLE_SIZE},{triangles.buffer,0,VK_WHOLE_SIZE},
                {sources[j],0,VK_WHOLE_SIZE},{sources[1+(j&1)],0,VK_WHOLE_SIZE}};
            VkWriteDescriptorSet writes[4]={};
            for(unsigned i=0;i<4;i++)
            {
                writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet=sets[j];
                writes[i].dstBinding=i;
                writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].descriptorCount=1;
                writes[i].pBufferInfo=buffers+i;
            }
            vkUpdateDescriptorSets(d,4,writes,0,nullptr);
        }
        VkPushConstantRange range={VK_SHADER_STAGE_COMPUTE_BIT,0,16};
        VkPipelineLayoutCreateInfo bi={};
        bi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        bi.setLayoutCount=1;
        bi.pSetLayouts=&layout;
        bi.pushConstantRangeCount=1;
        bi.pPushConstantRanges=&range;
        if(vkCreatePipelineLayout(d,&bi,nullptr,&binding)!=VK_SUCCESS) return false;
        static const PxU32 code[]={
#include "IsosurfaceMesh.inl"
        };
        VkShaderModuleCreateInfo mi={};
        mi.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize=sizeof(code);
        mi.pCode=code;
        VkShaderModule module;
        if(vkCreateShaderModule(d,&mi,nullptr,&module)!=VK_SUCCESS) return false;
        VkComputePipelineCreateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=module;
        ci.stage.pName="main";
        ci.layout=binding;
        const auto result=vkCreateComputePipelines(d,VK_NULL_HANDLE,1,&ci,nullptr,&pipeline);
        vkDestroyShaderModule(d,module,nullptr);
        return result==VK_SUCCESS;
    }
    bool run(PxVulkanContext& ctx,Commands& c,FILE* file,PxU32 expected,bool& failed)
    {
        PxU32 h[3];
        if(std::fread(h,4,3,file)!=3 || h[0]!=expected || h[1]>maxVerts || h[2]>maxTris) return false;
        const PxU32 nv=h[1],nt=h[2];
        if(expected==6) return !nv && !nt;
        if(!nv || !nt || std::fread(triangles.mapped,12,nt,file)!=nt) return false;
        for(PxU32 i=0;i<3*nt;++i) if(static_cast<PxU32*>(triangles.mapped)[i]>=nv) return false;
        auto* input=static_cast<PxVec4*>(vertices.mapped);
        std::vector<PxVec4> ref(nv);
        for(PxU32 i=0;i<nv;i+=count)
        {
            const PxU32 n=PxMin(count,nv-i);
            if(std::fread(input+i,16,n,file)!=n || std::fread(ref.data()+i,16,n,file)!=n) return false;
        }
        const PxU32 counters[]={0,nv,nt,0};
        std::memcpy(work.mapped,counters,sizeof(counters));
        if(!c.begin()) return false;
        vkCmdBindPipeline(c.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipeline);
        auto dispatch=[&](PxU32 index,PxU32 stage,PxU32 n)
        {
            const PxU32 groups=(n+127)/128;
            const PxU32 push[]={stage,128*groups,maxVerts,0};
            vkCmdBindDescriptorSets(c.cmd,VK_PIPELINE_BIND_POINT_COMPUTE,binding,0,1,sets+index,0,nullptr);
            vkCmdPushConstants(c.cmd,binding,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(push),push);
            vkCmdDispatch(c.cmd,groups,1,1);
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(c.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        };
        dispatch(0,6,nv);
        dispatch(0,0,3*nt);
        dispatch(0,1,nv);
        dispatch(0,3,nv);
        const unsigned passes=expected==5?1u:(expected==7?4u:0u);
        for(unsigned k=0;k<passes;k++) dispatch(1+(k&1),4,nv);
        if(passes&1) dispatch(2,5,nv);
        if(!c.finish(ctx)) return false;
        const auto* result=static_cast<const PxVec4*>(normals.mapped);
        float peak=0;
        PxU32 outliers=0,changed=0;
        for(PxU32 i=0;i<nv;i++)
        {
            if(!result[i].isFinite() || !ref[i].isFinite() || !input[i].isFinite()) return false;
            for(PxU32 j=0;j<4;j++)
            {
                const float e=std::abs(result[i][j]-ref[i][j]);
                peak=PxMax(peak,e);
                if(e>1.e-6f) ++outliers;
                if(std::memcmp(&result[i][j],&ref[i][j],4)) ++changed;
            }
        }
        std::printf("Normals mode %u, %u components, %u outliers, peak %.9g, %u bit differences\n",
            expected,4*nv,outliers,peak,changed);
        failed|=outliers!=0;
        return true;
    }
};
bool replay(PxVulkanContext& ctx,FILE* file,bool sparse,bool& failed)
{
    Commands c{PxGetVulkanDevice(ctx)};
    Replay r;
    if(!c.init() || !r.init(c.gpu)) return false;
    for(PxU32 i=0;i<14;i++)
    {
        if(i==8 && sparse && !r.run(ctx,c,file,14,failed)) return false;
        if(!r.run(ctx,c,file,i,failed)) return false;
    }
    return std::fgetc(file)==EOF && !std::ferror(file);
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,3)) return 1;
    const bool sparse=!std::strcmp(argv[1],"sparse");
    if(!sparse && std::strcmp(argv[1],"dense")) return 1;
    PxDefaultAllocator alloc;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
    if(!foundation) return 1;
    regressionDevice::config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(ctx) regressionDevice::report(*ctx);
    FILE* f=nullptr;
    bool failed=false;
    bool ok=ctx && !fopen_s(&f,argv[2],"rb") && replay(*ctx,f,sparse,failed);
    if(f && std::fclose(f)) ok=false;
    PX_RELEASE(ctx);
    foundation->release();
    return !ok?1:failed?2:0;
}
