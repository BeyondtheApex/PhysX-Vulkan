// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneReadRegression.h"

namespace scenesdf {
constexpr unsigned rows=6,stride=1027;
constexpr unsigned lengths[rows]={1027,1026,1025,1024,129,0};
constexpr unsigned selected[rows]={0,1,2,3,4,2};
struct Input
{
    PxShapeGPUIndex id[rows];
    PxU32 counts[rows];
    PxVec4 point[rows*stride];
};
struct Output
{
    PxU32 status,pad[3];
    PxVec4 sample[rows*stride];
    PxU32 guard[4];
};
static_assert(sizeof(PxVec4)==16 && offsetof(Input,point)==48 && offsetof(Output,sample)==16,"SDF IO");

PxTriangleMesh* cook(PxPhysics& physics,unsigned mode,bool skew)
{
    // Closed outward oriented rectangular mesh, with non-cubic grid.
    PxVec3 v[8];
    for(unsigned i=0;i<8;++i)
        v[i]=PxVec3(i&1 ? 1.f : -1.f,i&2 ? 0.75f : -0.75f,i&4 ? 0.5f : -0.5f);
    if(skew) for(auto& pt:v)
    {
        pt.x+=0.23f*pt.y-0.125f*pt.z+0.097f;
        pt.y+=0.16f*pt.z-0.043f;
        pt.z+=0.133f;
    }
    const unsigned faces[]={0,2,3,0,3,1,4,5,7,4,7,6,0,1,5,0,5,4,
                            2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5};
    PxSDFDesc sdf;
    sdf.spacing=skew ? 0.073f : 1.f/16;
    sdf.subgridSize=mode ? (skew ? 5u : 4u) : 0;
    sdf.bitsPerSubgridPixel=mode==1 ? PxSdfBitsPerSubgridPixel::e8_BIT_PER_PIXEL :
        mode==2 ? PxSdfBitsPerSubgridPixel::e16_BIT_PER_PIXEL : PxSdfBitsPerSubgridPixel::e32_BIT_PER_PIXEL;
    PxTriangleMeshDesc desc;
    desc.points.count=8;
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=v;
    desc.triangles.count=12;
    desc.triangles.stride=3*sizeof(unsigned);
    desc.triangles.data=faces;
    desc.sdfDesc=&sdf;
    PxCookingParams params(physics.getTolerancesScale());
    params.buildGPUData=true;
    return PxCreateTriangleMesh(params,desc,physics.getPhysicsInsertionCallback());
}

#ifdef TEST_CUDA
bool query(DeviceContext& ctx,PxScene& scene,const Input& in,Output& out)
{
    using C=Ext::PxCudaHelpersExt;
    auto* input=C::allocDeviceBuffer<Input>(ctx,1);
    auto* output=C::allocDeviceBuffer<Output>(ctx,1);
    if(!input || !output) return false;
    C::copyHToD(ctx,input,&in,1);
    C::copyHToD(ctx,output,&out,1);
    bool ok;
    {
        PxScopedCudaLock lock(ctx);
        ok=ctx.getCudaContext()->streamSynchronize(nullptr)==0;
    }
    ok=ok && scene.getDirectGPUAPI().evaluateSDFDistances(output->sample,input->id,input->point,input->counts,rows,stride);
    if(ok) C::copyDToH(ctx,&out,output,1);
    C::freeDeviceBuffer(ctx,input);
    C::freeDeviceBuffer(ctx,output);
    return ok;
}
#else
struct Client
{
    sceneread::Client sync;
    sceneread::Allocation upload,input,output,readback;
    PxVulkanSDFQuery r;
    bool init(DeviceContext& ctx)
    {
        const auto d=PxGetVulkanDevice(ctx);
        if(!sync.init(ctx) || !upload.init(d,sizeof(Input),true) || !input.init(d,sizeof(Input),false) ||
           !output.init(d,sizeof(Output),false) || !readback.init(d,sizeof(Output),true) ||
           vkResetCommandPool(sync.device,sync.pool,0)!=VK_SUCCESS) return false;
        auto* cmd=sync.cmds;
        VkCommandBufferBeginInfo begin={};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if(vkBeginCommandBuffer(cmd[0],&begin)!=VK_SUCCESS) return false;
        VkBufferCopy region={0,0,sizeof(Input)};
        vkCmdCopyBuffer(cmd[0],upload.buffer,input.buffer,1,&region);
        vkCmdFillBuffer(cmd[0],output.buffer,0,sizeof(Output),0xcdcdcdcdu);
        if(vkEndCommandBuffer(cmd[0])!=VK_SUCCESS || vkBeginCommandBuffer(cmd[1],&begin)!=VK_SUCCESS) return false;
        region.size=sizeof(Output);
        vkCmdCopyBuffer(cmd[1],output.buffer,readback.buffer,1,&region);
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd[1],VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        r.input=input.buffer;
        r.inputBytes=sizeof(Input);
        r.indices=offsetof(Input,id);
        r.counts=offsetof(Input,counts);
        r.points=offsetof(Input,point);
        r.output=output.buffer;
        r.outputBytes=sizeof(Output);
        r.results=offsetof(Output,sample);
        r.count=rows;
        r.maxPointCount=stride;
        r.statusOffset=0;
        return vkEndCommandBuffer(cmd[1])==VK_SUCCESS;
    }
    bool read(DeviceContext& ctx,PxScene& scene,const Input& in,Output& out,bool async,PxU32 status=0)
    {
        std::memcpy(upload.mapped,&in,sizeof(in));
        VkSubmitInfo info={};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount=1;
        info.pCommandBuffers=sync.cmds;
        info.signalSemaphoreCount=1;
        info.pSignalSemaphores=&sync.producer;
        if(PxSubmitVulkan(ctx,info)!=VK_SUCCESS) return false;
        r.wait=sync.producer;
        r.signal=async ? sync.consumer : VK_NULL_HANDLE;
        if(PxEvaluateVulkanSDFDistances(scene,ctx,r)!=(async || !status)) return false;
        info.pCommandBuffers=sync.cmds+1;
        info.signalSemaphoreCount=0;
        info.waitSemaphoreCount=async ? 1u : 0u;
        info.pWaitSemaphores=&sync.consumer;
        VkPipelineStageFlags stage=VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.pWaitDstStageMask=&stage;
        if(PxSubmitVulkan(ctx,info,sync.fence)!=VK_SUCCESS ||
           vkWaitForFences(sync.device,1,&sync.fence,VK_TRUE,10000000000ull)!=VK_SUCCESS ||
           vkResetFences(sync.device,1,&sync.fence)!=VK_SUCCESS) return false;
        std::memcpy(&out,readback.mapped,sizeof(out));
        if(out.status!=status) { std::fprintf(stderr,"SDF status %08x expected %08x\n",out.status,status); return false; }
        if(status)
        {
            const auto* bytes=static_cast<const PxU8*>(readback.mapped);
            for(unsigned i=4;i<sizeof(out);++i) if(bytes[i]!=0xcd) return false;
        }
        return true;
    }
};

bool edges(PxPhysics& physics,DeviceContext& ctx,PxScene& scene,Client& client,Input& in,
           const Output& expected,PxRigidStatic** actors,PxShape** shapes,PxMaterial& mat)
{
    auto request=client.r;
    request.wait=request.signal=VK_NULL_HANDLE;
    auto rejected=[&](PxVulkanSDFQuery q) { return !PxEvaluateVulkanSDFDistances(scene,ctx,q); };
    auto bad=request;
    bad.statusOffset=bad.results;
    if(!rejected(bad)) return false;
    bad=request;
    --bad.inputBytes;
    if(!rejected(bad)) return false;
    bad=request;
    bad.outputBytes-=17;
    if(!rejected(bad)) return false;
    bad=request;
    ++bad.counts;
    if(!rejected(bad)) return false;
    bad=request;
    bad.input=bad.output;
    if(!rejected(bad)) return false;
    bad=request;
    bad.maxPointCount=PX_MAX_U32;
    if(!rejected(bad)) return false;
    bad=request;
    bad.signal=client.sync.consumer;
    bad.statusOffset=VK_WHOLE_SIZE;
    if(!rejected(bad)) return false;
    scene.simulate(1.f/64);
    const bool refused=rejected(request);
    if(!scene.fetchResults(true) || !refused) return false;

    Output out;
    auto identical=[&]() { return client.read(ctx,scene,in,out,false) && !std::memcmp(&out,&expected,sizeof(out)); };
    const PxU32 nan=0x7fc00000u;
    std::memcpy(&in.point[0].w,&nan,4);
    std::memcpy(&in.point[5*stride+17].x,&nan,4);
    if(!identical()) return false;
    auto& last=in.point[4*stride+lengths[4]-1];
    const PxVec4 saved=last;
    std::memcpy(&last.x,&nan,4);
    if(!client.read(ctx,scene,in,out,true,1u<<26)) return false;
    last=saved;
    in.counts[5]=stride+1;
    if(!client.read(ctx,scene,in,out,false,1u<<25)) return false;
    in.counts[5]=17;
    if(!client.read(ctx,scene,in,out,true) ||
       std::memcmp(out.sample+5*stride,expected.sample+2*stride,17*sizeof(PxVec4))) return false;
    in.counts[5]=0;

    scene.removeActor(*actors[4]);
    const auto old=in.id[4];
    if(shapes[4]->getGPUIndex()!=PX_MAX_U32 || !client.read(ctx,scene,in,out,true,1u<<24)) return false;
    auto* other=physics.createRigidStatic(PxTransform(40,1,0));
    auto* sphere=physics.createShape(PxSphereGeometry(1.f),mat,true);
    if(!other || !sphere || !other->attachShape(*sphere)) return false;
    sphere->release();
    scene.addActor(*other);
    const bool reused=sphere->getGPUIndex()==old && client.read(ctx,scene,in,out,false,1u<<24);
    other->release();
    if(!reused) return false;
    PxActor* array[]={actors[4]};
    scene.addActors(array,1);
    in.id[4]=shapes[4]->getGPUIndex();
    if(in.id[4]!=old || !identical()) return false;
    shapes[4]->setGeometry(shapes[1]->getGeometry());
    in.id[4]=shapes[4]->getGPUIndex();
    if(!client.read(ctx,scene,in,out,true) ||
       std::memcmp(out.sample+4*stride,expected.sample+stride,lengths[4]*sizeof(PxVec4))) return false;
    shapes[4]->setGeometry(shapes[0]->getGeometry());
    in.id[4]=shapes[4]->getGPUIndex();
    return identical();
}
#endif

PxVec4 sample(unsigned i)
{
    const PxVec3 fixed[]={PxVec3(0),PxVec3(1,0,0),PxVec3(-1,0,0),PxVec3(0,0.75f,0),
        PxVec3(0,0,-0.5f),PxVec3(1,0.75f,0.5f),PxVec3(0,0,0.25f),PxVec3(3,-2,4),
        PxVec3(0.96875f,-0.71875f,0.46875f),PxVec3(-0.3125f,0.25f,0.375f)};
    if(i<sizeof(fixed)/sizeof(fixed[0])) return PxVec4(fixed[i],17);
    if(i<139) return PxVec4((float(i)-74)/48.f,0.125f,-0.1875f,-9);
    // Half ties at the texture's fractional precision, on all three axes.
    if(i>=800 && i<896)
    {
        float t=(float(i%32)+0.5f)/4096;
        PxVec3 v(0.9375f,-0.6875f,0.4375f);
        v[(i-800)/32]+=t;
        return PxVec4(v,0);
    }
    unsigned state=i*2747636419u;
    auto next=[&]() { state=state*1664525u+1013904223u; return float(state>>8)/8388608.f-1; };
    const float x=next()*1.375f,y=next()*1.125f,z=next()*0.875f;
    return PxVec4(x,y,z,0);
}

bool run(PxPhysics& physics,DeviceContext& ctx,FILE* trace,bool skew)
{
    Dispatcher dispatcher;
    PxSceneDesc d(physics.getTolerancesScale());
    d.cpuDispatcher=&dispatcher;
    d.filterShader=notifyContacts;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
#ifdef TEST_CUDA
    d.cudaContextManager=&ctx;
    d.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    auto* scene=physics.createScene(d);
#else
    Client client;
    if(!client.init(ctx)) return false;
    auto* scene=PxCreateVulkanScene(physics,d,ctx);
#endif
    if(!scene) return false;
    auto* mat=physics.createMaterial(0.25f,0.25f,0);
    PxRigidStatic* actors[5];
    PxShape* shapes[5];
    PxTriangleMesh* meshes[4];
    for(unsigned i=0;i<5;++i)
    {
        if(i<4)
        {
            auto* mesh=meshes[i]=cook(physics,i,skew);
            if(!mesh || !mesh->getSDF()) return false;
            unsigned x,y,z;
            mesh->getSDFDimensions(x,y,z);
            std::printf("SDF %u dimensions %ux%ux%u\n",i,x,y,z);
        }
        auto* a=actors[i]=physics.createRigidStatic(PxTransform(float(i)*10,1,0));
        const PxMeshScale scale(i==4 ? PxVec3(2,0.5f,1.5f) : PxVec3(1));
        auto* shape=shapes[i]=physics.createShape(PxTriangleMeshGeometry(meshes[i%4],scale),*mat,true);
        if(!shape || !a->attachShape(*shape)) return false;
        shape->release();
        scene->addActor(*a);
    }
    for(auto* mesh:meshes) mesh->release();
    scene->simulate(1.f/64);
    if(!scene->fetchResults(true)) return false;
    Input in;
    Output out;
    std::memset(&out,0xcd,sizeof(out));
    for(unsigned i=0;i<rows;i++)
    {
        in.id[i]=shapes[selected[i]]->getGPUIndex();
        if(in.id[i]==PX_MAX_U32) return false;
        in.counts[i]=lengths[i];
        for(unsigned j=0;j<stride;j++) in.point[i*stride+j]=sample(j);
    }
#ifdef TEST_CUDA
    if(!query(ctx,*scene,in,out)) return false;
#else
    if(!client.read(ctx,*scene,in,out,true)) return false;
#endif
    bool ok=true;
    for(auto v:out.guard) if(v!=0xcdcdcdcdu) ok=false;
    for(auto v:out.pad) if(v!=0xcdcdcdcdu) ok=false;
    unsigned total=0;
    for(unsigned i=0;i<rows;i++) for(unsigned j=0;j<stride;j++)
    {
        const auto& v=out.sample[i*stride+j];
        if(j>=in.counts[i])
        {
            const auto* bytes=reinterpret_cast<const PxU8*>(&v);
            for(unsigned k=0;k<16;k++) if(bytes[k]!=0xcd) ok=false;
            continue;
        }
        if(!v.isFinite() || (i==4 && v!=out.sample[j])) ok=false;
        std::fprintf(trace,"sd %u %u %u %.9g %.9g %.9g %.9g\n",unsigned(skew),i,j,v.x,v.y,v.z,v.w);
        ++total;
    }
#ifndef TEST_CUDA
    if(ok) ok=edges(physics,ctx,*scene,client,in,out,actors,shapes,*mat);
    std::printf("SDF edge and shape lifetime checks: %u\n",unsigned(ok));
#endif
    std::printf("Direct SDF %u: %u samples, valid %u\n",unsigned(skew),total,unsigned(ok));
    for(auto* a:actors) a->release();
    mat->release();
    scene->release();
    return ok;
}
}
