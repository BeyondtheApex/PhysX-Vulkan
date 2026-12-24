// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableSkinningExt.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableSkinning.h>
#include "RegressionDevice.h"
#include "RegressionAllocation.h"
#include "InstalledClient/RendererDevice.h"
#endif
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
namespace
{
constexpr PxU32 sizes[]={5,11,1031}, counts[]={1,129,65539};
constexpr PxU32 guard=0xcdcdcdcd;

struct Field
{
    PxU32 base,step,count;
    PxU32 stride() const { return step==3?0:step*4; }
    PxU32 at(PxU32 i) const { return base+step*i; }
};

struct Mesh
{
    Field vertices,normals,indices,embedding,output;
    float thickness;
};

struct Test
{
    Mesh meshes[6]={};
    std::vector<PxU32> words;

    Field allocate(PxU32 n,PxU32 step,bool aligned=false)
    {
        PxU32 base=PxU32(words.size())+5;
        if(aligned) base=(base+3)&~3u;
        words.resize(base+n*step+5,guard);
        return {base,step,n};
    }

    Test()
    {
        const PxVec3 points[]={{0,0,0},{1,0,0},{0,2,0},{0,0,3}};
        const PxU32 tris[]={0,1,2,0,3,1,0,2,3,0,0,0},tet[]={0,1,2,3};
        for(PxU32 k=0;k<6;++k)
        {
            const PxU32 j=k%3, n=sizes[j], groups=n/4;
            const bool volume=k>=3;
            auto& m=meshes[k];
            m.vertices=allocate(n,j==0?3:(j==1?4:6));
            if(!volume)
            {
                // The largest run writes normals into interleaved XYZ fields.
                m.normals=j==2?Field{m.vertices.base+3,6,n}:allocate(n,j?5:3);
                m.thickness=j==0?0.f:(j==1?.00001f:.125f);
            }
            m.indices=allocate(groups*(volume?1u:4u),volume?4:3);
            m.embedding=allocate(counts[j],4,true);
            m.output=allocate(counts[j],j==0?3:(j==1?4:7));
            for(PxU32 i=0;i<n;++i)
            {
                const PxVec3 v=points[i%4]+PxVec3(.125f*float((i/4)%5),0,0);
                std::memcpy(&words[m.vertices.at(i)],&v,12);
            }
            for(PxU32 i=0;i<groups;++i)
            {
                const PxU32 width=volume?4:12;
                for(PxU32 t=0;t<width;++t)
                    words[m.indices.base+i*width+t]=i*4+(volume?tet[t]:tris[t]);
            }
            for(PxU32 i=0;i<m.embedding.count;++i)
            {
                const float u=float(int(i%17)-4)/13.f,v=float(int(i%19)-3)/15.f;
                PxU32* at=&words[m.embedding.at(i)];
                if(volume)
                {
                    PxTetrahedronMeshEmbeddingInfo info(PxVec3(u,v,float(i%9)/11.f),i%groups);
                    const PxVec3 embedded(.25f,.5f,.75f);
                    if(!i) PxDeformableSkinningExt::initializeInterpolatedVertices(&info,points,tet,1,&embedded,1);
                    std::memcpy(at,&info,16);
                }
                else
                {
                    PxTriangleMeshEmbeddingInfo info(PxVec2(u,v),float(int(i%7)-3)/16.f,i%m.indices.count);
                    const PxVec3 embedded(.25f,.5f,.125f);
                    if(!i) PxDeformableSkinningExt::initializeInterpolatedVertices(&info,points,nullptr,tris,1,&embedded,1);
                    std::memcpy(at,&info,16);
                }
            }
        }
    }

    bool check(const PxU32* data,FILE* file) const
    {
        auto untouched=words;
        std::vector<PxVec3> results;
        for(PxU32 k=0;k<6;++k)
        {
            const Mesh& m=meshes[k];
            for(Field f:{m.normals,m.output})
            {
                for(PxU32 i=0;i<f.count;++i)
                {
                    const PxU32 pos=f.at(i);
                    PxVec3 value;
                    std::memcpy(&value,data+pos,12);
                    if(!value.isFinite()) return false;
                    if(f.base==m.normals.base)
                    {
                        if(!i && (value-PxVec3(6.f/7,3.f/7,2.f/7)).magnitude()>1e-6f) return false;
                        if(i==f.count-1 && !value.isZero()) return false;
                    }
                    else if(!i && k>=3 && (value-PxVec3(.25f,.5f,.75f)).magnitude()>1e-6f) return false;
                    std::memcpy(untouched.data()+pos,&value,12);
                    results.push_back(value);
                }
            }
        }
        if(results.size()!=132385 || std::memcmp(untouched.data(),data,4*words.size())) return false;
#ifdef TEST_CUDA
        return std::fwrite(results.data(),12,results.size(),file)==results.size();
#else
        std::vector<PxVec3> reference(results.size());
        if(std::fread(reference.data(),12,reference.size(),file)!=reference.size() ||
           std::fgetc(file)!=EOF || std::ferror(file)) return false;
        float peak=0;
        PxU32 over=0;
        for(PxU32 i=0;i<results.size();++i)
        {
            if(!reference[i].isFinite()) return false;
            const float diff=(results[i]-reference[i]).abs().maxElement();
            peak=PxMax(peak,diff);
            if(diff>1e-5f)
            {
                if(!over) std::printf("First mismatch vector %u: %.9g %.9g %.9g vs %.9g %.9g %.9g\n",i,
                    results[i].x,results[i].y,results[i].z,reference[i].x,reference[i].y,reference[i].z);
                ++over;
            }
        }
        std::printf("Skinning CUDA comparison: %u vectors above 1e-5, max %.9g\n",over,peak);
        return !over;
#endif
    }
};

#ifdef TEST_CUDA
bool capture(PxCudaContextManager& ctx,FILE* file)
{
    using C=Ext::PxCudaHelpersExt;
    Test test;
    auto* gpu=PxGetPhysicsGpu();
    if(!gpu) return false;
    auto* skin=gpu->createDeformableSkinning(&ctx);
    auto* buffer=C::allocDeviceBuffer<PxU32>(ctx,test.words.size());
    auto* surface=C::allocDeviceBuffer<PxTrimeshSkinningGpuData>(ctx,3);
    auto* volume=C::allocDeviceBuffer<PxTetmeshSkinningGpuData>(ctx,3);
    bool ok=skin && buffer && surface && volume;
    if(ok)
    {
        PxTrimeshSkinningGpuData tris[3]={};
        PxTetmeshSkinningGpuData tets[3]={};
        auto view=[&](Field f) {
            return PxTypedBoundedData<PxVec3>(reinterpret_cast<PxVec3*>(buffer+f.base),f.stride(),f.count);
        };
        for(PxU32 i=0;i<3;++i)
        {
            const auto& a=test.meshes[i];
            const auto& b=test.meshes[i+3];
            tris[i]={view(a.vertices),view(a.normals),buffer+a.indices.base,
                     reinterpret_cast<PxTriangleMeshEmbeddingInfo*>(buffer+a.embedding.base),view(a.output),
                     a.thickness,a.indices.count};
            tets[i]={view(b.vertices),buffer+b.indices.base,
                     reinterpret_cast<PxTetrahedronMeshEmbeddingInfo*>(buffer+b.embedding.base),view(b.output)};
        }
        C::copyHToD(ctx,buffer,test.words.data(),test.words.size());
        C::copyHToD(ctx,surface,tris,3);
        C::copyHToD(ctx,volume,tets,3);
        skin->computeNormalVectors(surface,3,nullptr);
        skin->evaluateVerticesEmbeddedIntoSurface(surface,3,nullptr);
        skin->evaluateVerticesEmbeddedIntoVolume(volume,3,nullptr);
        {
            PxScopedCudaLock lock(ctx);
            ok=ctx.getCudaContext()->streamSynchronize(nullptr)==0;
        }
        auto output=test.words;
        C::copyDToH(ctx,output.data(),buffer,output.size());
        ok=ok && test.check(output.data(),file);
    }
    if(buffer) C::freeDeviceBuffer(ctx,buffer);
    if(surface) C::freeDeviceBuffer(ctx,surface);
    if(volume) C::freeDeviceBuffer(ctx,volume);
    delete skin;
    return ok;
}
#else
struct Commands
{
    VkDevice device;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    PxVulkanDeformableSkinning* skin = nullptr;
    ~Commands()
    {
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyFence(device, fence, nullptr);
        if(skin) skin->release();
    }
};

bool replay(PxVulkanContext& ctx, FILE* file)
{
    using Skin=PxVulkanDeformableSkinning;
    using Binding=PxVulkanSkinningMesh;
    Test test;
    const auto gpu=PxGetVulkanDevice(ctx);
    RegressionAllocation memory;
    if(!memory.init(gpu,4*test.words.size(),true)) return false;
    auto view=[&](Field f,PxU32 width=3) {
        return VkDescriptorBufferInfo{memory.buffer,4ull*f.base,4ull*((f.count-1)*f.step+width)};
    };
    Binding batch[6];
    for(PxU32 i=0;i<6;++i)
    {
        const Mesh& m=test.meshes[i];
        Binding& b=batch[i];
        if(i>=3) b.type=Binding::eVOLUME;
        else b.guideNormals=view(m.normals);
        b.guideVertices=view(m.vertices);
        b.guideElements=view(m.indices,m.indices.step);
        b.embeddings=view(m.embedding,4);
        b.skinnedVertices=view(m.output);
        b.nbGuideVertices=m.vertices.count;
        b.nbGuideElements=m.indices.count;
        b.nbSkinnedVertices=m.output.count;
        b.vertexStride=m.vertices.stride();
        b.normalStride=m.normals.stride();
        b.skinnedStride=m.output.stride();
        b.halfSurfaceThickness=m.thickness;
    }
    auto reject=[&](Binding bad) {
        auto* value=PxCreateVulkanDeformableSkinning(ctx,&bad,1);
        if(value) value->release();
        return value==nullptr;
    };
    Binding bad=batch[0];
    bad.normalStride=10;
    if(!reject(bad)) return false;
    bad=batch[0];
    bad.skinnedVertices=bad.guideVertices;
    if(!reject(bad)) return false;
    bad=batch[1];
    --bad.embeddings.range;
    if(!reject(bad)) return false;
    bad=batch[3];
    bad.guideElements.offset=UINT64_MAX-3;
    if(!reject(bad)) return false;
    Commands state{gpu.device};
    auto* skin=state.skin=PxCreateVulkanDeformableSkinning(ctx,batch,6);
    if(!skin || skin->computeNormalVectors(VK_NULL_HANDLE) || skin->getStatus(Skin::eNORMALS)!=PX_MAX_U32) return false;
    VkCommandPoolCreateInfo pool={};
    pool.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.queueFamilyIndex=gpu.queueFamily;
    VkFenceCreateInfo fence={};
    fence.sType=VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if(vkCreateCommandPool(gpu.device,&pool,nullptr,&state.pool) ||
       vkCreateFence(gpu.device,&fence,nullptr,&state.fence)) return false;
    VkCommandBufferAllocateInfo alloc={};
    alloc.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool=state.pool;
    alloc.commandBufferCount=1;
    VkCommandBuffer cmd;
    if(vkAllocateCommandBuffers(gpu.device,&alloc,&cmd)) return false;
    auto* data=static_cast<PxU32*>(memory.mapped);
    auto beginCommands=[&]() {
        VkCommandBufferBeginInfo begin={};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        return !vkResetCommandPool(gpu.device,state.pool,0) && !vkBeginCommandBuffer(cmd,&begin);
    };
    auto finishCommands=[&]() {
        VkMemoryBarrier host={};
        host.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        host.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        host.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,0,1,&host,0,nullptr,0,nullptr);
        VkSubmitInfo submit={};
        submit.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount=1;
        submit.pCommandBuffers=&cmd;
        if(vkEndCommandBuffer(cmd) || vkResetFences(gpu.device,1,&state.fence) ||
           PxSubmitVulkan(ctx,submit,state.fence) ||
           vkWaitForFences(gpu.device,1,&state.fence,VK_TRUE,UINT64_MAX)) return false;
        return true;
    };
    for(PxU32 trial=0;trial<4;++trial)
    {
        std::memcpy(data,test.words.data(),4*test.words.size());
        PxU32 normalError=0,surfaceError=0,volumeError=0;
        if(!trial)
        {
            data[test.meshes[0].indices.base]=PX_MAX_U32;
            data[test.meshes[3].embedding.base+3]=PX_MAX_U32;
            normalError=surfaceError=Skin::eINVALID_VERTEX;
            volumeError=Skin::eINVALID_ELEMENT;
        }
        if(trial==1)
        {
            data[test.meshes[1].embedding.base]=0x7fc00000u;
            data[test.meshes[3].vertices.base]=0x7f800000u;
            volumeError=surfaceError=Skin::eNONFINITE;
        }
        const PxU32 threads=trial==2?1:8192;
        if(!beginCommands() || skin->computeNormalVectors(cmd,0) ||
           !skin->computeNormalVectors(cmd,threads) ||
           !skin->evaluateVerticesEmbeddedIntoSurface(cmd,threads) ||
           !skin->evaluateVerticesEmbeddedIntoVolume(cmd,threads) || !finishCommands()) return false;
        if(skin->getStatus(Skin::eNORMALS)!=normalError ||
           skin->getStatus(Skin::eSURFACE)!=surfaceError ||
           skin->getStatus(Skin::eVOLUME)!=volumeError) return false;
        if(trial>=2 && (std::fseek(file,0,SEEK_SET) || !test.check(data,file))) return false;
        if(!trial && (data[test.meshes[0].output.base]!=guard || data[test.meshes[3].output.base]!=guard))
            return false;
    }

    // Application-provided normals point along +Z. The first embedding is
    // (.25,.5,.125) with zero thickness, so recover its position exactly.
    const auto& m=test.meshes[0];
    const PxVec3 normal(0,0,1);
    for(PxU32 i=0;i<m.normals.count;++i) std::memcpy(data+m.normals.at(i),&normal,12);
    if(!beginCommands() || !skin->evaluateVerticesEmbeddedIntoSurface(cmd) || !finishCommands() ||
       skin->getStatus(Skin::eSURFACE)) return false;
    PxVec3 point;
    std::memcpy(&point,data+m.output.base,12);
    if(point!=PxVec3(.25f,.5f,.125f)) return false;

    // A surface without triangles or targets still owns a normal field.
    // Zero the isolated vertices, without touching any output or padding.
    Binding isolated=batch[0];
    isolated.nbGuideElements=isolated.nbSkinnedVertices=0;
    isolated.guideElements=isolated.embeddings=isolated.skinnedVertices={};
    auto* normals=PxCreateVulkanDeformableSkinning(ctx,&isolated,1);
    if(!normals) return false;
    auto expected=test.words;
    std::memcpy(data,expected.data(),4*expected.size());
    for(PxU32 i=0;i<m.normals.count;++i) std::memset(expected.data()+m.normals.at(i),0,12);
    const bool ok=beginCommands() && normals->computeNormalVectors(cmd) && finishCommands() &&
                  !normals->getStatus(Skin::eNORMALS) && !std::memcmp(data,expected.data(),4*expected.size());
    normals->release();
    if(!ok) return false;
    return true;
}
#endif
}
int main(int argc, char** argv)
{
#ifdef TEST_CUDA
    if(argc != 2) return 1;
    constexpr auto mode = "wb";
#else
    if(!regressionDevice::parse(argc, argv, 2)) return 1;
    constexpr auto mode = "rb";
#endif
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation = PxCreateFoundation(PX_PHYSICS_VERSION, allocator, error);
    if(!foundation) return 1;
    FILE* file = nullptr;
    bool ok = !fopen_s(&file, argv[1], mode);
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
    auto* physics = PxCreatePhysics(PX_PHYSICS_VERSION, *foundation, PxTolerancesScale());
    auto* ctx = PxCreateCudaContextManager(*foundation, PxCudaContextManagerDesc());
    ok = ok && physics && ctx && ctx->contextIsValid() && capture(*ctx, file);
    if(ctx) ctx->release();
    if(physics) physics->release();
#else
    regressionDevice::config.enableValidation = true;
    auto* ctx = PxCreateVulkanContext(*foundation, regressionDevice::config);
    if(ctx)
    {
        regressionDevice::report(*ctx);
        RendererDevice renderer;
        auto* shared = renderer.create(*foundation, *ctx);
        ok = ok && shared && replay(*shared, file);
        if(shared) shared->release();
        ok = ok && renderer.verifyAfterRelease();
    }
    else ok = false;
    if(ctx) ctx->release();
#endif
    if(file && std::fclose(file)) ok = false;
    foundation->release();
    if(ok) std::puts("Deformable skinning: 1047 normals and 131338 embedded vertices passed");
    return ok ? 0 : 2;
}
