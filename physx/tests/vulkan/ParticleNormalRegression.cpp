// SPDX-License-Identifier: Apache-2.0
// Test-only density and projection recorder. Both stages consume the exact same
// descriptor set. No host exchange occurs between density and projection.
#include "ParticleDensity.h"
#include "ParticleCompare.h"
#include <limits>

namespace {
using namespace particleCompare;
constexpr U n=129,live=2,limit=96,groups=1,stride=15,span=n*limit;
constexpr U normalBase=4+4*groups,tmp=normalBase+8*n,words=tmp+8*n+2*span;
constexpr float h=.018f,rest=.005f,rho=2062482.375f,surface=1368704128.f;
constexpr float spiky1=818698.3125f,spiky2=90966488.f,lambda=4.79701095460814e-17f,dt=1.f/120.f;
U bits(float v){U out;std::memcpy(&out,&v,sizeof(out));return out;}
float value(U v){float out;std::memcpy(&out,&v,sizeof(out));return out;}
struct Density {
    U capacity,groupCount,materials,materialStride,maxNeighbors,flags,row,stage;
    float radius,invRadius,restOffset,restDensity,invRestDensity,surfaceScale;
    float k1,k2,lambdaScale,boundary;
};
struct Solve {
    U capacity,groupCount,materials,materialStride,maxNeighbors,row,stage;
    float radius,invRadius,solid,invDensity,k1,k2,time,coefficient,relaxation,invTime;
    U skipPosition,implicit;
};
static_assert(sizeof(Density)==72 && sizeof(Solve)==76);
struct Record {
    U mode;
    U pad[18]={};
    inline static VkPipeline project[3]={};
    static VkDeviceSize bytes(U){return 1024*1024;}
    void dispatch(VkCommandBuffer cmd,VkPipelineLayout layout,U tiled)const {
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bar.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT;
        auto sync=[&](){
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0,1,&bar,0,nullptr,0,nullptr);
        };
        Density d={n,groups,1,stride,limit,mode?12u:4u,0,0,h,1.f/h,rest,rho,1.f/rho,surface,spiky1,spiky2,lambda,0.f};
        for(;d.stage<3;++d.stage){
            const U lanes=tiled?32u:128u;
            const U count=(!d.stage || (mode && d.stage==2))?groups:n;
            const U blocks=tiled && d.stage==1?count:(count+lanes-1)/lanes;
            d.row=blocks*lanes;
            vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(d),&d);
            vkCmdDispatch(cmd,blocks,1,1);
            sync();
        }
        Solve s={n,groups,1,stride,limit,128*((n+127)/128),mode?9u:0u,
                 h,1.f/h,2*rest,1.f/rho,spiky1,spiky2,dt,1.f,1.f,1.f/dt,0,1};
        vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_COMPUTE,project[tiled?1:(mode==2?2:0)]);
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(s),&s);
        vkCmdDispatch(cmd,tiled?n:(n+127)/128,1,1);
    }
};
static_assert(sizeof(Record)==sizeof(Solve));
using Gpu=Compare<Record,true>;
struct Projection {
    Gpu& gpu;
    explicit Projection(Gpu& g):gpu(g){}
    void init(U slot,const char* file){
        std::ifstream f(file,std::ios::binary|std::ios::ate);
        check(f.good(),"missing projection shader");
        const std::streamoff bytes=f.tellg();
        check(bytes>0 && bytes%4==0,"unaligned projection shader");
        Words code(size_t(bytes/4),0);
        f.seekg(0);
        f.read(reinterpret_cast<char*>(code.data()),bytes);
        check(f.good(),"projection shader input");
        VkShaderModuleCreateInfo si{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        si.codeSize=size_t(bytes);si.pCode=code.data();
        VkShaderModule shader{};
        vk(vkCreateShaderModule(gpu.dev,&si,nullptr,&shader),"projection module");
        VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cp.layout=gpu.layout;
        cp.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;
        cp.stage.module=shader;cp.stage.pName="main";
        const auto status=vkCreateComputePipelines(gpu.dev,VK_NULL_HANDLE,1,&cp,nullptr,&Record::project[slot]);
        vkDestroyShaderModule(gpu.dev,shader,nullptr);
        vk(status,"projection pipeline");
    }
    ~Projection(){for(auto p:Record::project) if(p)vkDestroyPipeline(gpu.dev,p,nullptr);}
};

struct Counts {U rows=0,stale=0,errors=0,finiteChanges=0,unexpected=0;};
void probe(Gpu& gpu,FILE* csv,Counts& c,U mode,U setting) {
    const float tension=setting==0?0.f:(setting==1?.05f:1.e-31f);
    U reference[2][4*live]={};
    for(U seed=0;seed<3;seed++){
        Words w[4]={Words(20*n,0),Words(1+n+groups+stride,0),Words(3*span+n+8,0),Words(words+8,0)};
        w[1][0]=live;
        const U m=1+n+groups;
        w[1][m+4]=bits(1.2f);w[1][m+8]=bits(tension);
        w[1][m+12]=w[1][m+13]=w[1][m+14]=bits(1.f);
        for(U i=0;i<live;i++){
            w[0][4*i]=bits(float(i)*.01f);
            w[0][4*i+3]=bits(1.f);
            w[0][16*n+i]=w[1][1+i]=0x500000u;
            w[2][2*span+i]=1-i;
            w[2][3*span+i]=1;
            const float poison=seed==0?0.f:(seed==1?(i?-1.f:1.f):std::numeric_limits<float>::quiet_NaN());
            for(U j=0;j<3;j++)w[3][normalBase+4*i+j]=bits(poison);
        }
        for(U i=0;i<8;i++)w[3][words+i]=guard;
        gpu.compare(Record{mode},w);
        for(U k=0;k<2;k++){
            const auto* p=gpu.ptr[3+k];
            const U status=p[0]|p[2];
            check(!std::memcmp(gpu.ptr[k?5:2],w[2].data(),4*w[2].size()),"contact table changed");
            for(U i=0;i<8;i++)check(p[words+i]==guard,"scratch overrun");
            check(p[1]==0 && p[3]==0,"unexpected status import or phase classification");
            check(setting==1?value(p[4])>0.f:value(p[4])==0.f,"derived coefficient");
            bool stale=false;
            for(U i=0;i<live;i++)for(U j=0;j<3;j++){
                const float a=value(p[normalBase+4*i+j]);
                if(setting==2 && a!=0.f)stale=true;
                if(setting==1)check(std::isfinite(a),"ordinary positive tension produced invalid normal");
                if(!status)check(std::isfinite(value(p[tmp+4*i+j])),"nonfinite correction without error");
            }
            if(!seed)std::memcpy(reference[k],p+tmp,sizeof(reference[k]));
            const bool changed=seed && !status && std::memcmp(reference[k],p+tmp,sizeof(reference[k]))!=0;
            const bool anomaly=(stale || status || changed);
            if(anomaly && (setting!=2 || !seed || (status && (seed!=2 || status!=8388608u)))) ++c.unexpected;
            ++c.rows;c.stale+=U(stale);c.errors+=U(status!=0);c.finiteChanges+=U(changed);
            std::fprintf(csv,"%u,%u,%u,%u,%.9g,%08x,%08x,%u,%u,%u,%08x,%08x\n",
                         mode,k,setting,seed,tension,p[4],p[normalBase],U(stale),status,U(changed),
                         reference[k][1],p[tmp+1]);
        }
        check(!errors.failed,"reported SDK error");
    }
}
}
int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,7))return 1;
    FILE* out=nullptr;
    if(fopen_s(&out,argv[6],"wx"))return 1;
    Counts c;
    try{
        Gpu gpu;
        gpu.init(argv[1],argv[2]);
        Projection p(gpu);
        p.init(0,argv[3]);p.init(1,argv[4]);p.init(2,argv[5]);
        std::fputs("flow,tiled,setting,seed,tension,scale_bits,normal_x_bits,stale,status,changed,reference_y_bits,actual_y_bits\n",out);
        for(U mode=0;mode<3;mode++)for(U setting=0;setting<3;setting++)probe(gpu,out,c,mode,setting);
    }catch(const std::exception& e){
        std::fprintf(stderr,"probe %s\n",e.what());
        std::fclose(out);
        return 2;
    }
    if(std::fclose(out) || errors.failed || c.rows!=54 || c.unexpected)return 2;
    std::printf("PROBE rows=%u stale=%u status=%u finite_changes=%u unexpected=%u\n",
                c.rows,c.stale,c.errors,c.finiteChanges,c.unexpected);
    return c.stale || c.errors || c.finiteChanges ? 3:0;
}
