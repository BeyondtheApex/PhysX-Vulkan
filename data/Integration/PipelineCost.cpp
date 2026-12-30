// SPDX-License-Identifier: Apache-2.0
// Isolate pipeline creation for pre-built PhysX shaders. No dispatch,
// no simulation. Times never enter the uninstrumented frame comparison.
#include "ComputeAuditScene.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>

using namespace computeAudit;
namespace fs=std::filesystem;
namespace {
struct Cache
{
    VkDevice device;
    VkPipelineCache handle=VK_NULL_HANDLE;
    explicit Cache(VkDevice d,const std::vector<unsigned char>& data={}) : device(d)
    {
        VkPipelineCacheCreateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        ci.initialDataSize=data.size();
        ci.pInitialData=data.empty()?nullptr:data.data();
        require(vkCreatePipelineCache(device,&ci,nullptr,&handle)==VK_SUCCESS,"pipeline cache");
    }
    Cache(const Cache&)=delete;
    Cache& operator=(const Cache&)=delete;
    ~Cache(){ vkDestroyPipelineCache(device,handle,nullptr); }
    std::vector<unsigned char> snapshot() const
    {
        size_t size=0;
        require(vkGetPipelineCacheData(device,handle,&size,nullptr)==VK_SUCCESS,"cache size");
        std::vector<unsigned char> data(size);
        require(vkGetPipelineCacheData(device,handle,&size,data.data())==VK_SUCCESS,"cache data");
        data.resize(size);
        return data;
    }
};

struct Input
{
    VkDevice device;
    VkShaderModule shader=VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptors=VK_NULL_HANDLE;
    VkPipelineLayout layout=VK_NULL_HANDLE;
    explicit Input(VkDevice d) : device(d) {}
    Input(const Input&)=delete;
    Input& operator=(const Input&)=delete;
    ~Input()
    {
        vkDestroyPipelineLayout(device,layout,nullptr);
        vkDestroyDescriptorSetLayout(device,descriptors,nullptr);
        vkDestroyShaderModule(device,shader,nullptr);
    }
    void init(const std::vector<uint32_t>& data,uint32_t size)
    {
        VkDescriptorSetLayoutBinding bindings[4]={};
        for(uint32_t b=0;b<4;++b)
            bindings[b]={b,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo di={};
        di.sType=VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        di.bindingCount=4;
        di.pBindings=bindings;
        VkDescriptorSetLayout set;
        require(vkCreateDescriptorSetLayout(device,&di,nullptr,&set)==VK_SUCCESS,"descriptor set layout");
        descriptors=set;
        VkPushConstantRange range={VK_SHADER_STAGE_COMPUTE_BIT,0,size};
        VkPipelineLayoutCreateInfo pi={};
        pi.sType=VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pi.setLayoutCount=pi.pushConstantRangeCount=1;
        pi.pSetLayouts=&descriptors;
        pi.pPushConstantRanges=&range;
        VkPipelineLayout result;
        require(vkCreatePipelineLayout(device,&pi,nullptr,&result)==VK_SUCCESS,"pipeline layout");
        layout=result;
        VkShaderModuleCreateInfo si={};
        si.sType=VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        si.codeSize=data.size()*sizeof(uint32_t);
        si.pCode=data.data();
        VkShaderModule module;
        require(vkCreateShaderModule(device,&si,nullptr,&module)==VK_SUCCESS,"shader module");
        shader=module;
    }
    double create(const Cache& cache) const
    {
        VkComputePipelineCreateInfo ci={};
        ci.sType=VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module=shader;
        ci.stage.pName="main";
        ci.layout=layout;
        VkPipeline result=VK_NULL_HANDLE;
        using Clock=std::chrono::steady_clock;
        const auto start=Clock::now();
        const auto code=vkCreateComputePipelines(device,cache.handle,1,&ci,nullptr,&result);
        const auto end=Clock::now();
        vkDestroyPipeline(device,result,nullptr);
        require(code==VK_SUCCESS && result!=VK_NULL_HANDLE,"pipeline creation");
        return std::chrono::duration<double,std::micro>(end-start).count();
    }
};

void probe(VkDevice device,const fs::path& dir,const char* name,uint32_t size,bool optional)
{
    const auto path=dir/(std::string(name)+".spv");
    if(optional && !fs::exists(path)) return;
    const auto bytes=fs::file_size(path);
    require(bytes>=20 && bytes%4==0 && bytes<=16*1024*1024,"SPIR-V length");
    std::vector<uint32_t> data(bytes/4);
    std::ifstream file(path,std::ios::binary);
    file.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(bytes));
    require(file.good() && data[0]==0x07230203u,"SPIR-V input");
    Input input(device);
    input.init(data,size);
    Cache first(device);
    const double fresh=input.create(first);
    const auto blob=first.snapshot();
    const double same=input.create(first);
    Cache restored(device,blob);
    const double imported=input.create(restored);
    Cache empty(device);
    const double control=input.create(empty);
    std::printf("PIPE %s bytes=%zu first=%.3f blob=%zu same=%.3f restored=%.3f empty=%.3f\n",
                name,size_t(bytes),fresh,blob.size(),same,imported,control);
}
}

int main(int argc,char** argv) try
{
    const bool shapes=argc>3 && std::strcmp(argv[3],"--device")!=0;
    if(!regressionDevice::parse(argc,argv,shapes?4:3)) return 1;
    regressionDevice::config.enableValidation=!std::strcmp(argv[2],"check");
    if(!regressionDevice::config.enableValidation && std::strcmp(argv[2],"diag")) return 1;
    Errors errors;
    {
        Host host(errors);
        host.open();
        const auto device=physx::PxGetVulkanDevice(*host.ctx).device;
        if(shapes)
        {
            // The contact distance variant adds ccdStep and ccdOffset.
            require(!std::strcmp(argv[3],"48") || !std::strcmp(argv[3],"56"),"SceneShapes push bytes");
            probe(device,argv[1],"SceneShapes",!std::strcmp(argv[3],"48")?48u:56u,false);
        }
        else
        {
            probe(device,argv[1],"ParticleNeighbors",40,false);
            probe(device,argv[1],"ParticleNeighborsTile",40,true);
            probe(device,argv[1],"ParticleDensity",72,false);
            probe(device,argv[1],"ParticleDensityLocal",72,true);
            probe(device,argv[1],"ParticleSolve",76,false);
            probe(device,argv[1],"ParticleSolveVector",76,true);
            probe(device,argv[1],"ParticleProjectionLocal",76,true);
        }
    }
    require(!errors.failed,"SDK diagnostics");
    std::puts(shapes?"PASS shape pipeline creation":"PASS particle pipeline creation");
    return 0;
}
catch(const std::exception& e)
{
    std::fprintf(stderr,"FAIL %s\n",e.what());
    return 2;
}
