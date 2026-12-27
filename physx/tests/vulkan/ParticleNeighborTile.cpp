// SPDX-License-Identifier: Apache-2.0
// CPU comparison for both Vulkan neighbor shaders. No reference capture or
// CUDA installation is needed. The SDK test script passes both build paths.
#include "ParticlePredict.h"
#include "RegressionDevice.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxPhysicsVersion.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Predict=physx::vk::ParticlePredict;
static_assert(Predict::useTiledNeighbors(1,8));
static_assert(Predict::useTiledNeighbors(414,96));
static_assert(Predict::useTiledNeighbors(1024,8));
static_assert(!Predict::useTiledNeighbors(1025,96));
static_assert(!Predict::useTiledNeighbors(1024,7));
static_assert(!Predict::useTiledNeighbors(8192,1));
struct Errors : physx::PxErrorCallback {
    bool failed=false;
    void reportError(physx::PxErrorCode::Enum,const char* text,const char*,int) override {
        std::fprintf(stderr,"%s\n",text);
        failed=true;
    }
} errors;
void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
void vk(VkResult result,const char* message) {
    check(result==VK_SUCCESS,message);
}
struct TestDevice {
    physx::PxDefaultAllocator alloc;
    physx::PxFoundation* foundation=nullptr;
    physx::PxVulkanContext* ctx=nullptr;
    physx::PxVulkanDevice borrowed{};
    VkQueue queue{};
    void init() {
        foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
        check(foundation!=nullptr,"foundation");
        regressionDevice::config.enableValidation=true;
        ctx=physx::PxCreateVulkanContext(*foundation,regressionDevice::config);
        check(ctx!=nullptr,"context");
        regressionDevice::report(*ctx);
        borrowed=physx::PxGetVulkanDevice(*ctx);
        vkGetDeviceQueue(borrowed.device,borrowed.queueFamily,0,&queue);
    }
    ~TestDevice(){
        if(ctx)ctx->release();
        if(foundation)foundation->release();
    }
};
using U=uint32_t;
using Words=std::vector<U>;
struct Push {
    U capacity,width,x,y,z,limit,rest;
    float cell,solid;
    U implicit;
};
static_assert(sizeof(Push)==40);
constexpr U guard=0x654321AB;
constexpr U streams=5;
struct Gpu {
    TestDevice host;
    physx::PxVulkanDevice& d=host.borrowed;
    VkDevice dev{};
    VkBuffer buf[streams]{};
    VkDeviceMemory mem[streams]{};
    U* ptr[streams]{};
    VkDescriptorSetLayout setLayout{};
    VkPipelineLayout layout{};
    VkDescriptorSet sets[2]{};
    VkDescriptorPool pool{};
    VkCommandPool cmdPool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkPipeline pipe[2]{};
    void init(const char* base,const char* test) {
        host.init();
        dev=d.device;
        VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cp.queueFamilyIndex=d.queueFamily;
        vk(vkCreateCommandPool(dev,&cp,0,&cmdPool),"cmd pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool=cmdPool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;
        vk(vkAllocateCommandBuffers(dev,&ca,&cmd),"cmd");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        vk(vkCreateFence(dev,&fi,0,&fence),"fence");
        VkDescriptorSetLayoutBinding bindings[4]{};
        for(U i=0;i<4;i++)bindings[i]={i,VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,1,VK_SHADER_STAGE_COMPUTE_BIT,nullptr};
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount=4;ci.pBindings=bindings;
        vk(vkCreateDescriptorSetLayout(dev,&ci,0,&setLayout),"set layout");
        VkDescriptorPoolSize sizes{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,8};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.poolSizeCount=1;pi.pPoolSizes=&sizes;pi.maxSets=2;
        vk(vkCreateDescriptorPool(dev,&pi,0,&pool),"descriptor pool");
        VkDescriptorSetLayout layouts[2]={setLayout,setLayout};
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool=pool;sa.descriptorSetCount=2;sa.pSetLayouts=layouts;
        vk(vkAllocateDescriptorSets(dev,&sa,sets),"descriptor sets");
        VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pSetLayouts=&setLayout;li.setLayoutCount=1;li.pPushConstantRanges=&pc;li.pushConstantRangeCount=1;
        vk(vkCreatePipelineLayout(dev,&li,0,&layout),"pipeline layout");
        for(U i=0;i<2;i++){
            std::ifstream file(i?test:base,std::ios::binary|std::ios::ate);
            check(file.good(),"missing spir-v");
            std::streamoff size=file.tellg();
            check(size>0 && size%4==0,"spir-v alignment");
            Words code(size/4);
            file.seekg(0);
            file.read(reinterpret_cast<char*>(code.data()),size);
            VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            si.codeSize=size;si.pCode=code.data();
            VkShaderModule module{};
            vk(vkCreateShaderModule(dev,&si,0,&module),"shader");
            VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            pci.layout=layout;pci.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            pci.stage.module=module;pci.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;pci.stage.pName="main";
            auto r=vkCreateComputePipelines(dev,VK_NULL_HANDLE,1,&pci,0,&pipe[i]);
            vkDestroyShaderModule(dev,module,0);
            vk(r,"compute pipeline");
        }
        VkPhysicalDeviceMemoryProperties heap{};
        vkGetPhysicalDeviceMemoryProperties(d.physicalDevice,&heap);
        for(U i=0;i<streams;i++){
            VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bc.size=bytes(i);bc.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            vk(vkCreateBuffer(dev,&bc,0,&buf[i]),"new buffer");
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(dev,buf[i],&req);
            VkMemoryAllocateInfo ma{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            ma.allocationSize=req.size;ma.memoryTypeIndex=~0u;
            const U required=VK_MEMORY_PROPERTY_HOST_COHERENT_BIT|VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            for(U t=0;t<heap.memoryTypeCount;t++){
                if((req.memoryTypeBits&(1u<<t))==0)continue;
                const auto flags=heap.memoryTypes[t].propertyFlags;
                if((flags&required)!=required)continue;
                ma.memoryTypeIndex=t;
                if((flags&VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0)break;
            }
            check(ma.memoryTypeIndex!=~0u,"map memory");
            if(!i)std::printf("allocation flags=%#x\n",heap.memoryTypes[ma.memoryTypeIndex].propertyFlags);
            vk(vkAllocateMemory(dev,&ma,0,&mem[i]),"allocate");
            vk(vkBindBufferMemory(dev,buf[i],mem[i],0),"bind");
            void* data=nullptr;
            vk(vkMapMemory(dev,mem[i],0,VK_WHOLE_SIZE,0,&data),"mapped");
            ptr[i]=static_cast<U*>(data);
        }
    }
    static VkDeviceSize bytes(U i){return i==0?1024*1024:i==1?32768:i==2?256:3*1024*1024;}
    void compare(const Push& p,const Words (&w)[4]) {
        for(U i=0;i<streams;i++){
            const auto& data=w[std::min(i,3u)];
            check(data.size()*4<=bytes(i),"test too large");
            std::memcpy(ptr[i],data.data(),4*data.size());
        }
        for(U k=0;k<2;k++)for(U i=0;i<4;i++){
            VkDescriptorBufferInfo binding{buf[i+(i==3?k:0u)],0,4*w[i].size()};
            VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            write.dstBinding=i;write.dstSet=sets[k];write.descriptorCount=1;
            write.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;write.pBufferInfo=&binding;
            vkUpdateDescriptorSets(dev,1,&write,0,0);
        }
        vk(vkResetCommandPool(dev,cmdPool,0),"cmd reset");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vk(vkBeginCommandBuffer(cmd,&begin),"begin");
        for(U k=0;k<2;k++) {
            vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,pipe[k]);
            vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,layout,0,1,&sets[k],0,0);
            vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(cmd,k?p.capacity:(p.capacity+127)/128,1,1);
        }
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bar.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&bar,0,0,0,0);
        vk(vkEndCommandBuffer(cmd),"end");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount=1;submit.pCommandBuffers=&cmd;
        vk(vkQueueSubmit(host.queue,1,&submit,fence),"submit");
        vk(vkWaitForFences(dev,1,&fence,VK_TRUE,UINT64_MAX),"wait");
        vk(vkResetFences(dev,1,&fence),"reset");
    }
    ~Gpu(){
        if(!dev)return;
        vkDeviceWaitIdle(dev);
        for(U i=0;i<streams;i++){
            if(ptr[i])vkUnmapMemory(dev,mem[i]);
            vkDestroyBuffer(dev,buf[i],0);vkFreeMemory(dev,mem[i],0);
        }
        for(auto pipeline:pipe)vkDestroyPipeline(dev,pipeline,0);
        vkDestroyPipelineLayout(dev,layout,0);
        vkDestroyDescriptorPool(dev,pool,0);vkDestroyDescriptorSetLayout(dev,setLayout,0);
        vkDestroyFence(dev,fence,0);vkDestroyCommandPool(dev,cmdPool,0);
    }
};
struct Position {float x,y,z;};
Position delta(Position a,Position b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
float d2(Position v){
    const float yy=v.y*v.y;
    return std::fma(v.z,v.z,std::fma(v.x,v.x,yy));
}
struct Particle {
    Position x,r;
    U grid,phase,idx;
};
enum Kind:U { cup,spread,packed,dry,restMask,nonPower,edge,mixed,bad,active,wrapped,countKinds };
constexpr const char* kinds[]{"cup","spread","packed","dry","restMask","nonPower","edge","mixed","bad","active","wrapped"};
struct Fixture {
    U number,n,limit;
    Kind kind;
    bool impl;
    Fixture(U number,U n,U limit,Kind kind,bool imp):number(number),n(n),limit(limit),kind(kind),impl(imp){}
    void run(Gpu& gpu,FILE* csv,FILE* indices)const {
        const bool rest=(kind==restMask || kind==mixed || kind==edge);
        const bool masked=(kind==nonPower||kind==wrapped);
        const U live=kind==active?number%(n+1):(kind==mixed?U(n*7/8):n);
        Push p{n,128*((n+127)/128),masked?5u:32u,masked?3u:32u,masked?6u:32u,limit,
               rest?17u:~0u,1.f,.2f,U(impl)};
        if(kind==wrapped)p.x=p.y=p.z=1;
        const U cells=p.x*p.y*p.z;
        const auto coord=[](float v){return U(int(std::floor(v)));};
        const auto key=[&](Position v,U slot){
            U x=(coord(v.x)+slot%3-1)&(p.x-1);
            U y=(coord(v.y)+(slot/3)%3-1)&(p.y-1);
            U z=(coord(v.z)+slot/9-1)&(p.z-1);
            return (z*p.y+y)*p.x+x;
        };
        constexpr float axis[]={0.f,1.f,-1.f,.99999994f,-.99999994f,1.00000012f,-1.00000012f,
                                .402f,-.402f,.40199998f,.40200004f,-0.f};
        std::vector<Particle> cloud;
        std::mt19937 rng(69+n+31*number);
        auto noise=[&](){return (float(int(rng()%8192u)-4096))/4096.f;};
        for(U i=0;i<live;i++){
            Position v{},r{};
            U phase=0x500000u;
            switch(kind){
            case spread: v={noise()*41,noise()*41,noise()*41};break;
            case packed: case dry:
                v={.45f+.05f*noise(),.45f+.05f*noise(),.45f+.05f*noise()};
                if(kind==dry)phase=3;
                break;
            case edge:
                v={axis[i%12],(i/12)%2?.5f:0.f,0.f};phase=(i%3?0x700000u:0x500001u);break;
            case cup: {
                // Six layers with spacing/neighbor radius close to the interactive vessel.
                U pitch=U(std::ceil(std::cbrt(double(n))));
                v={.42857f*float(i%pitch)-1.73f,.42857f*float((i/pitch)%pitch)+2.f,
                   .42857f*float(i/(pitch*pitch))-.7f};break;
            }
            default:
                v={noise()*2.f,noise()*2.f,noise()*2.f};
                phase=(i%4u)|((i%5u)?0x100000u:0u)|((i%7u)?0x400000u:0u);
                if(rest && (i%3u))phase|=0x200000u;
            }
            if(kind==edge)r={axis[(i/2)%12],0.f,0.f};
            else if(rest) r={.31f*noise(),.25f*noise(),.13f*noise()};
            cloud.push_back({v,r,key(v,13),phase,i});
        }
        std::stable_sort(cloud.begin(),cloud.end(),[](const Particle&a,const Particle&b){return a.grid<b.grid;});
        Words w[4]={Words(20*n+2*cells+4,guard),Words(rest?17+4*n:17,guard),Words(4,0),Words(3*n*limit+n+8,guard)};
        auto& grid=w[0];auto& meta=w[1];auto& work=w[2];
        std::fill_n(grid.begin()+20*n,cells,~0u);
        meta[0]=live;work[0]=(kind==bad)?128u:0;
        for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            std::memcpy(&grid[4*i],&a.x,12);
            grid[16*n+i]=a.phase;grid[19*n+i]=a.idx;
            if(rest)std::memcpy(&meta[p.rest+4*a.idx],&a.r,12);
            grid[20*n+a.grid]=std::min(grid[20*n+a.grid],i);
            grid[20*n+cells+a.grid]=i+1;
        }
        gpu.compare(p,w);
        Words expected=w[3];
        uint64_t scanned=0,entries=0;
        U full=0,maxCount=0;
        const float f2=(2.01f*2.01f)*p.solid*p.solid;
        if(!work[0])for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            U count=0;
            for(U slot=0;slot<27 && count<limit;slot++){
                U hash=key(a.x,slot);
                U start=grid[20*n+hash];
                if(start==~0u) continue;
                U end=grid[20*n+cells+hash];
                for(U j=start;j<end && count<limit;j++){
                    ++scanned;
                    if(i==j)continue;
                    const auto& b=cloud[j];
                    bool same=((a.phase^b.phase)&0xfffffu)==0;
                    if(!(a.phase&0x100000u) && same)continue;
                    if(d2(delta(a.x,b.x))>1.f)continue;
                    if(same && (a.phase&0x200000u) && d2(delta(b.r,a.r))<=f2) continue;
                    U dst=count*live+i;
                    if(!impl || !(a.phase&b.phase&0x400000u)) expected[2*dst]=expected[2*dst+1]=0;
                    expected[2*n*limit+dst]=j;
                    ++count;
                }
            }
            maxCount=std::max(maxCount,count);
            entries+=count;
            if(count==limit)++full;
            expected[3*n*limit+i]=count;
        }
        U diff=0,oracle=0;
        Words baseline(expected.size()),candidate(expected.size());
        std::memcpy(baseline.data(),gpu.ptr[3],4*expected.size());
        std::memcpy(candidate.data(),gpu.ptr[4],4*expected.size());
        for(U i=0;i<U(expected.size());i++){
            const U a=baseline[i],b=candidate[i];
            if(a!=b && diff++<3)std::printf("different case=%u n=%u kind=%s word=%u base=%#x new=%#x\n",number,n,kinds[kind],i,a,b);
            if(a!=expected[i] && oracle++<3)std::printf("oracle case=%u n=%u kind=%s word=%u base=%#x cpu=%#x\n",number,n,kinds[kind],i,a,expected[i]);
        }
        for(U i=0;i<3;i++){
            Words local(w[i].size());
            std::memcpy(local.data(),gpu.ptr[i],w[i].size()*4);
            check(local==w[i],"input damaged");
        }
        std::fprintf(csv,"%u,%s,%u,%u,%u,%u,%llu,%llu,%u,%u,%zu,%u,%u,%u\n",number,kinds[kind],n,
            live,limit,U(impl),scanned,entries,full,maxCount,expected.size(),diff,oracle,U(Predict::useTiledNeighbors(n,limit)));
        check(!std::fflush(csv),"write summary");
        // A frame header followed by all counts and their active indices
        // in sorted column order. Ignore inactive rows. Compare guard values
        // and both impulse words separately above, including unused entries.
        const U header[5]={number,n,live,limit,work[0]};
        check(std::fwrite(header,4,5,indices)==5,"write header");
        if(!work[0])for(U i=0;i<live;i++){
            const U count=candidate[3*n*limit+i];
            check(count<=limit && std::fwrite(&count,4,1,indices)==1,"write count");
            for(U k=0;k<count;k++)
                check(std::fwrite(&candidate[2*n*limit+k*live+i],4,1,indices)==1,"write index");
        }
        check(diff==0,"candidate differs");
        check(oracle==0,"reference differs from CPU");
    }
};
} // namespace

int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,5))return 1;
    FILE* csv=nullptr;
    FILE* indices=nullptr;
    if(fopen_s(&csv,argv[3],"wx"))return 1;
    if(fopen_s(&indices,argv[4],"wbx")){std::fclose(csv);return 1;}
    U index=0;
    try {
        Gpu gpu;
        gpu.init(argv[1],argv[2]);
        std::fputs("case,kind,n,live,limit,implicit,scanned,entries,full,max_count,words,diff,oracle,tiled_path\n",csv);
        auto test=[&](Kind kind,U n,U limit,bool implicit){
            Fixture(index++,n,limit,kind,implicit).run(gpu,csv,indices);
            check(!errors.failed,"reported SDK error");
        };
        // Test both actual binaries even across the selection boundary.
        // Pairs with mutated live counts keep the same backing allocation.
        constexpr U sizes[]={1,2,17,31,32,33,63,64,97,127,128,129,207,414,511,512,513,1023,1024,1025};
        constexpr U limits[]={1,2,7,8,31,32,33,64,96,127,128,129,161};
        for(U i=0;i<countKinds;i++)for(U n:sizes)for(U k=0;k<2;k++)
            test(Kind(i),n,limits[(i+n+5*k)%13],k!=0);
        for(U n:{1023u,1024u,1025u})for(U l:{7u,8u,96u}){
            test(cup,n,l,true);
            test(packed,n,l,false);
        }
        for(U l:{31u,32u,33u,127u,128u,129u})test(edge,257,l,true);
    }catch(const std::exception& e){
        std::fprintf(stderr,"case=%u %s\n",index,e.what());
        std::fclose(csv);std::fclose(indices);
        return 2;
    }
    const int a=std::fclose(csv),b=std::fclose(indices);
    if(a || b || errors.failed)return 2;
    std::printf("PASS neighbor cases=%u\n",index);
    return 0;
}
