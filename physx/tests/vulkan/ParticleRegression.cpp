// SPDX-License-Identifier: Apache-2.0
#include "ParticlePredict.h"
#include "RegressionDevice.h"
#include "ParticleCases.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <fstream>
#include <cmath>
#include <algorithm>

using namespace physx;
using namespace particleFixture;
namespace {
struct Errors : PxErrorCallback
{
    bool failed=false;
    void reportError(PxErrorCode::Enum,const char* msg,const char*,int) override
    {
        failed=true;
        std::fprintf(stderr,"%s\n",msg);
    }
};

struct Batch
{
    vk::ParticlePredict& pass;
    vk::Buffer host[5],gpu[5];
    explicit Batch(vk::ParticlePredict& p):pass(p) {}
    ~Batch()
    {
        for(auto& b:gpu) b.destroy(pass.device);
        for(auto& b:host) b.destroy(pass.device);
    }
    bool execute(Case& c)
    {
        using G=vk::ParticleGrid;
        const U flags=c.diffuse() ? G::eDIFFUSE|(c.mode==4?0u:U(G::eDIFFUSE_CONTACTS)) : c.mode;
        G g={c.n,groups,materials,stride,c.x(),c.y(),c.z(),flags,c.gravity.x,c.gravity.y,c.gravity.z,c.dt,c.cell};
        const size_t bytes[]={16*c.state.size(),4*c.meta.size(),4*c.aux.size(),4*c.sorted.size(),4*c.neighbors.size()};
        void* streams[]={c.state.data(),c.meta.data(),c.aux.data(),c.sorted.data(),c.neighbors.data()};
        if(!pass.begin()) return false;
        for(U i=0;i<5;++i)
        {
            if(!host[i].create(pass.ctx,bytes[i],true,false,true) || !gpu[i].create(pass.ctx,bytes[i],false)) return false;
            std::memcpy(host[i].mapped,streams[i],bytes[i]);
            const VkBufferCopy copy={0,0,bytes[i]};
            vkCmdCopyBuffer(pass.cmd,host[i].handle,gpu[i].handle,1,&copy);
        }
        vk::ParticlePredict::Neighborhood job={gpu[4],c.limit(),.0625f,c.hasRest()};
        auto record=[&]() { return pass.record(pass.cmd,g,gpu[0],gpu[1],gpu[2],&gpu[3],c.diffuse()?nullptr:&job); };
        if(!c.diffuse())
        {
            gpu[4].size-=20;
            if(record()) return false;
            gpu[4].size+=20;
            job.limit=0;
            if(record()) return false;
            job.limit=c.limit();
        }
        const auto n=gpu[2].size;
        gpu[2].size=n-8;
        if(record()) return false;
        gpu[2].size=n;
        if(pass.record(pass.cmd,g,gpu[0],gpu[1],gpu[0])) return false;
        const auto sortedBytes=gpu[3].size;
        gpu[3].size-=20;
        if(record()) return false;
        gpu[3].size=sortedBytes;
        if(pass.record(pass.cmd,g,gpu[0],gpu[1],gpu[2],&gpu[0])) return false;
        g.y=63;
        if(record()) return false;
        g.y=c.y();
        if(!record()) return false;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        for(U i=0;i<5;++i)
        {
            const VkBufferCopy copy={0,0,bytes[i]};
            vkCmdCopyBuffer(pass.cmd,gpu[i].handle,host[i].handle,1,&copy);
        }
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish() || std::memcmp(c.meta.data(),host[1].mapped,bytes[1])) return false;
        for(U i=0;i<5;++i) std::memcpy(streams[i],host[i].mapped,bytes[i]);
        return true;
    }
};

bool test(vk::Context& ctx,std::ifstream& input)
{
    vk::ParticlePredict pass(ctx);
    if(!pass.init()) return false;
    U byMode[7][2]={};
    U entries=0,full=0,over32=0,neighborErrors=0;
    U checkedGrid=0,gridMismatch=0;
    U compared=0,differ=0,gridErrors=0,above=0;
    float peak=0;
    for(U n:sizes) for(U m=0;m<7;++m)
    {
        Case c(n,m),ref=c;
        if(!input.read(reinterpret_cast<char*>(ref.state.data()),ref.state.size()*16) ||
           !input.read(reinterpret_cast<char*>(ref.aux.data()),ref.aux.size()*4) ||
           !input.read(reinterpret_cast<char*>(ref.sorted.data()),ref.sorted.size()*4)) return false;
        if(!c.diffuse() && !input.read(reinterpret_cast<char*>(ref.neighbors.data()),ref.neighbors.size()*4)) return false;
        std::fill(c.sorted.begin(),c.sorted.end()-4,0xbadf00du);
        Batch batch(pass);
        if(!batch.execute(c)) return false;
        for(U i=0;i<c.neighbors.size();++i)
        {
            if(c.neighbors[i]!=ref.neighbors[i] && neighborErrors++<6)
                std::printf("Neighbor n=%u mode=%u word=%u got %08x expected %08x\n",n,m,i,c.neighbors[i],ref.neighbors[i]);
        }
        if(!c.diffuse()) for(U i=0;i<n;++i)
        {
            const U span=n*c.limit(),count=c.neighbors[3*span+i];
            if(count>c.limit()) return false;
            full+=(count==c.limit());
            over32+=(count>32);
            entries+=count;
            for(U k=0;k<count;++k)
            {
                const U slot=k*n+i,other=c.neighbors[2*span+slot];
                if(other>=n || other==i || c.neighbors[2*slot] || c.neighbors[2*slot+1]) return false;
            }
        }
        for(U i=0;i<c.aux.size();++i) if(c.aux[i]!=ref.aux[i])
        {
            if(gridErrors++<5) std::printf("Particle work n=%u mode=%u i=%u got %08x expected %08x\n",n,m,i,c.aux[i],ref.aux[i]);
        }
        for(U i=0;i<c.sorted.size();++i)
        {
            ++checkedGrid;
            if(c.sorted[i]!=ref.sorted[i] && gridMismatch++<5)
                std::printf("Sorted n=%u mode=%u i=%u got %08x expected %08x\n",n,m,i,c.sorted[i],ref.sorted[i]);
        }
        for(U j=0;j<n;++j)
        {
            U key=c.sorted[18*n+j],src=c.sorted[19*n+j];
            if(src>=n || (j && key<c.sorted[18*n+j-1]) ||
               (j && key==c.sorted[18*n+j-1] && src<=c.sorted[19*n+j-1])) return false;
            if(j>=c.live)
            {
                if(key!=0xffffffff || src!=j) return false;
                continue;
            }
            if(src>=c.live || key>=c.cells() || c.sorted[17*n+src]!=j ||
               c.sorted[20*n+key]>j || c.sorted[20*n+c.cells()+key]<=j) return false;
        }
        const U hash=4+(c.diffuse()?1:25)*n;
        for(U i=0;i<n;++i)
        {
            if(c.aux[hash+n+i]!=i || (i>=c.live && c.aux[hash+i]!=0xffffffff)) return false;
        }
        for(U i=0;i<c.state.size();++i)
        {
            float a[4],b[4];
            std::memcpy(a,&c.state[i],16);
            std::memcpy(b,&ref.state[i],16);
            for(U k=0;k<4;++k)
            {
                ++compared;
                if(word(a[k])==word(b[k])) continue;
                const bool immutable=k==3 || i>=2*n || i%n>=c.live || (!c.diffuse() && (m&2) && i>=n);
                const float d=std::fabs(a[k]-b[k]);
                if(immutable || !std::isfinite(d) || d>8.f*FLT_EPSILON*std::max(1.f,std::fabs(b[k])))
                {
                    if(above++<5) std::printf("Particle n=%u mode=%u i=%u k=%u got %.9g expected %.9g\n",n,m,i,k,a[k],b[k]);
                }
                peak=std::max(peak,d);
                ++byMode[m][i>=n];
                ++differ;
            }
        }
    }
    for(U m=0;m<7;++m) std::printf("Particle mode %u position %u velocity %u\n",m,byMode[m][0],byMode[m][1]);
    if(input.peek()!=std::ifstream::traits_type::eof()) return false;
    std::printf("Particle prediction: 56 cases, %u/%u differences, max %.9g, %u outliers, %u work differences\n",
                differ,compared,peak,above,gridErrors);
    std::printf("Particle grid: %u/%u sorted words differ\n",gridMismatch,checkedGrid);
    std::printf("Particle neighbors: %u entries, %u full, %u past 32, %u word differences\n",entries,full,over32,neighborErrors);
    for(U error:{1u,2u,4u,8u,16u,32u,64u,128u,256u})
    {
        Case c(1025,error==128?0:1);
        if(error==1) ++c.meta[0];
        if(error==2) c.state[1024].z=INFINITY;
        if(error==4) c.meta[1025]=groups;
        if(error==8) c.meta[1+c.n+7]=materials;
        if(error==16) c.meta[1+c.n+groups+1]=word(-1.f);
        if(error==32) c.state[1024].x=FLT_MAX;
        if(error==64) c.aux[0]=error;
        if(error==128) c.meta[37]|=0x200000;
        if(error==256) c.meta[c.restBase()+13]=word(INFINITY);
        Case ref=c;
        ref.aux[0]=error;
        Batch batch(pass);
        if(!batch.execute(c) || c.aux!=ref.aux || c.sorted!=ref.sorted || c.neighbors!=ref.neighbors || std::memcmp(c.state.data(),ref.state.data(),16*c.state.size())) return false;
    }
    std::puts("Particle validation: 9 rejected batches, previous state and work retained");
    return full && over32 && !neighborErrors && !gridMismatch && !differ && !above && !gridErrors;
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,2)) return 2;
    std::ifstream input(argv[1],std::ios::binary);
    char header[sizeof(version)];
    if(!input.read(header,sizeof(header)) || std::memcmp(header,version,sizeof(version))) return 3;
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    auto& config=regressionDevice::config;
    config.enableValidation=true;
    auto* ctx=PxCreateVulkanContext(*foundation,config);
    if(!ctx) return 5;
    regressionDevice::report(*ctx);
    const bool ok=test(static_cast<vk::Context&>(*ctx),input);
    ctx->release();
    foundation->release();
    return ok && !errors.failed?0:6;
}
