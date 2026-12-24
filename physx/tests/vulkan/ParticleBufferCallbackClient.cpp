// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifdef TEST_CUDA
#include <PxParticleGpu.h>
#else
#include <PxVulkanParticleBuffer.h>
#ifdef TEST_PARTICLE_BUFFER_CALLBACK_REJECT
#include <thread>
#endif
#endif

namespace {
constexpr PxU32 count=3;
#include "InstalledClient/ParticleIO.h"

#ifdef TEST_CUDA
using Regular=PxParticleBuffer;
using Diffuse=PxParticleAndDiffuseBuffer;
using Base=PxParticleSystemCallback;
#else
using Regular=PxVulkanParticleBuffer;
using Diffuse=PxVulkanParticleAndDiffuseBuffer;
using Base=PxVulkanParticleSystemCallback;
#endif

struct Probe final : Base
{
    Context& ctx;
    PxPBDParticleSystem* actor=nullptr;
    Regular *first=nullptr,*target=nullptr;
    Diffuse* last=nullptr;
    PxU32 id=0,events=0,advance=0,post=0;
    bool history=false,edit=false,valid=true;
    // onBegin sees the preceding layout. onAdvance and onPostSolve
    // must index the new unsorted array, before host publication.
#ifdef TEST_PARTICLE_BUFFER_PEER
    Probe* peer=nullptr;
    PxVec4 other[3];
#endif
    PxVec4 offsets[3];
    void observe(PxU32 stage,PxU32 active)
    {
#ifdef TEST_PARTICLE_BUFFER_PEER
        other[stage]=stage || history ?
            PxVec4(float(peer->first->getFlatListStartIndex()),float(peer->target->getFlatListStartIndex()),
                   float(peer->last->getFlatListStartIndex()),0) : PxVec4(PxZero);
#endif
        offsets[stage]=stage || history ?
            PxVec4(float(first->getFlatListStartIndex()),float(target->getFlatListStartIndex()),
                   float(last->getFlatListStartIndex()),float(active)) : PxVec4(PxZero);
    }
    struct Sample { PxVec4 position,velocity; PxU32 sorted; } result;
    explicit Probe(Context& c):ctx(c) {}
    PxVec3 velocity() const { return PxVec3(.125f,.25f,.5f+id); }
#ifdef TEST_CUDA
    using View=PxGpuMirroredPointer<PxGpuParticleSystem>;
    void onBegin(const View& v,CUstream stream) override
    {
        if(events++!=0) valid=false;
        observe(0,v.mHostPtr->mCommonData.mNumParticles);
        if(!edit) return;
        const PxU32 begin=target->getFlatListStartIndex();
        auto* d=ctx.getCudaContext();
        const auto value=velocity();
        if(begin>=v.mHostPtr->mCommonData.mNumParticles || d->streamSynchronize(stream) ||
           d->memcpyHtoD(reinterpret_cast<CUdeviceptr>(v.mHostPtr->mUnsortedVelocities)+16ull*begin,&value,sizeof(value))) valid=false;
    }
    void onAdvance(const View& v,CUstream stream) override
    {
        observe(1,v.mHostPtr->mCommonData.mNumParticles);
        advance=target->getFlatListStartIndex();
        auto* d=ctx.getCudaContext();
        const auto& s=*v.mHostPtr;
        if(events++!=1 || advance>=s.mCommonData.mNumParticles || d->streamSynchronize(stream) ||
           d->memcpyDtoH(&result.sorted,reinterpret_cast<CUdeviceptr>(s.mUnsortedToSortedMapping+advance),4)) valid=false;
    }
    void onPostSolve(const View& v,CUstream stream) override
    {
        observe(2,v.mHostPtr->mCommonData.mNumParticles);
        post=target->getFlatListStartIndex();
        auto* d=ctx.getCudaContext();
        const auto& s=*v.mHostPtr;
        if(events++!=2 || post>=s.mCommonData.mNumParticles || d->streamSynchronize(stream) ||
           d->memcpyDtoH(&result.position,reinterpret_cast<CUdeviceptr>(s.mUnsortedPositions_InvMass)+16ull*post,16) ||
           d->memcpyDtoH(&result.velocity,reinterpret_cast<CUdeviceptr>(s.mUnsortedVelocities)+16ull*post,16)) valid=false;
    }
    bool fetch() { return valid; }
#else
    using View=PxVulkanParticleSystemViews;
    Transfer host{PxGetVulkanDevice(ctx).device};
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT)
    PxU32 reject=0,external=PX_MAX_U32;
#endif
    bool onBegin(const View& v,VkCommandBuffer cmd) override
    {
        if(events++!=0 || v.gpuIndex!=id || v.system!=actor) return false;
        observe(0,v.nbParticles);
        if(!edit) return true;
        const PxU32 begin=target->getFlatListStartIndex();
        if(!v.hasState || begin>=v.nbParticles) return false;
        const auto value=velocity();
        vkCmdUpdateBuffer(cmd,v.velocity.buffer,v.velocity.offset+16ull*begin,sizeof(value),&value);
        return true;
    }
    bool onAdvance(const View& v,VkCommandBuffer cmd) override
    {
        observe(1,v.nbParticles);
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT)
        if(reject)
        {
            std::thread reader([&]() { external=target->getFlatListStartIndex(); });
            reader.join();
            if(reject==1) return false;
        }
#endif
        advance=target->getFlatListStartIndex();
        if(events++!=1 || v.gpuIndex!=id || v.system!=actor || advance>=v.nbParticles) return false;
        const VkBufferCopy index={v.unsortedToSorted.offset+4ull*advance,offsetof(Sample,sorted),4};
        vkCmdCopyBuffer(cmd,v.unsortedToSorted.buffer,host.staging,1,&index);
        return true;
    }
    bool onPostSolve(const View& v,VkCommandBuffer cmd) override
    {
        observe(2,v.nbParticles);
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT)
        if(reject==2) return false;
#endif
        post=target->getFlatListStartIndex();
        if(events++!=2 || v.gpuIndex!=id || v.system!=actor || post>=v.nbParticles) return false;
        const VkBufferCopy p={v.positionInvMass.offset+16ull*post,offsetof(Sample,position),16};
        const VkBufferCopy u={v.velocity.offset+16ull*post,offsetof(Sample,velocity),16};
        vkCmdCopyBuffer(cmd,v.positionInvMass.buffer,host.staging,1,&p);
        vkCmdCopyBuffer(cmd,v.velocity.buffer,host.staging,1,&u);
        return true;
    }
    bool fetch()
    {
        void* mapped=nullptr;
        if(vkMapMemory(host.device,host.memory,0,sizeof(result),0,&mapped)!=VK_SUCCESS) return false;
        PxMemCopy(&result,mapped,sizeof(result));
        vkUnmapMemory(host.device,host.memory);
        return true;
    }
#endif
    bool init(PxPhysics& sdk,PxScene& scene,PxPBDMaterial& material,PxU32 index,bool direct)
    {
        id=index;
#ifdef TEST_CUDA
        actor=sdk.createPBDParticleSystem(ctx);
        first=sdk.createParticleBuffer(count+1,&ctx);
        target=sdk.createParticleBuffer(count+1,&ctx);
        last=sdk.createParticleAndDiffuseBuffer(count+1,4,&ctx);
#else
        actor=PxCreateVulkanPBDParticleSystem(sdk,ctx);
        first=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
        target=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
        last=PxCreateVulkanParticleAndDiffuseBuffer(sdk,count+1,4,ctx);
        if(!allocateReadback(ctx,host,sizeof(result))) return false;
#endif
        if(!actor || !first || !target || !last || !scene.addActor(*actor) ||
           actor->getGpuParticleSystemIndex()!=(direct?id:PX_MAX_U32)) return false;
#ifdef TEST_CUDA
        actor->setParticleSystemCallback(this);
#else
        if(!PxSetVulkanParticleSystemCallback(*actor,this)) return false;
#endif
        actor->setGridSizeX(16);
        actor->setGridSizeY(16);
        actor->setGridSizeZ(16);
        const auto phase=actor->createPhase(&material,PxParticlePhaseFlags());
        auto add=[&](auto* buffer,PxU32 slot) {
            Particles data;
            for(PxU32 i=0;i<count;++i)
            {
                data.position[i]=PxVec4(float(3-i),float(slot)+.125f,float(id),1);
                data.velocity[i]=PxVec4(.0625f,0,0,0);
                data.phase[i]=phase;
            }
            if(!transfer(ctx,*buffer,data,true)) return false;
            buffer->setNbActiveParticles(count);
            buffer->raiseFlags(PxParticleBufferFlag::eALL);
            actor->addParticleBuffer(buffer);
            return true;
        };
        last->setMaxActiveDiffuseParticles(0);
        return add(last,2) && add(first,0) && add(target,1);
    }
    void prepare(PxU32 frame)
    {
        events=0;
        history=frame!=0;
        // Dirty uploads on frame 1 supersede onBegin writes. Frame 7 is clean.
        edit=frame==1 || frame==7;
        if(frame==1 || frame==2 || frame==4 || frame==6)
        {
            first->setNbActiveParticles(frame==1?1:frame==2?0:frame==4?2:count);
            // Explicitly upload every shifted slice on both SDKs.
            target->raiseFlags(PxParticleBufferFlag::eALL);
            last->raiseFlags(PxParticleBufferFlag::eALL);
        }
        if(frame==3 || frame==5)
        {
            auto* move=frame==3?first:target;
            actor->removeParticleBuffer(move);
            actor->addParticleBuffer(move);
        }
    }
    bool record(Trace& trace,PxU32 frame)
    {
        Particles data;
        if(events!=3 || !fetch() || !transfer(ctx,*target,data,false)) return false;
        const PxU32 offset=target->getFlatListStartIndex();
        if(advance!=offset || post!=offset || std::memcmp(&result.position,data.position,16) ||
           std::memcmp(&result.velocity,data.velocity,16))
            std::printf("Frame %u system %u advance %u post %u published %u\n",frame,id,advance,post,offset);
        const PxVec4 row[]={
#ifdef TEST_PARTICLE_BUFFER_PEER
            other[0],other[1],other[2],
#endif
            offsets[0],offsets[1],offsets[2],PxVec4(float(advance),float(post),float(offset),float(result.sorted)),
            result.position,result.velocity,data.position[0],data.velocity[0]};
        return trace.compare(row,PX_ARRAY_SIZE(row),frame,"particle buffer callback");
    }
    ~Probe()
    {
        if(actor) actor->release();
        if(first) first->release();
        if(target) target->release();
        if(last) last->release();
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    if(mode&2) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
    desc.gravity=PxVec3(0,-1,0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    auto* mat=sdk.createPBDMaterial(.25f,0,0,0,0,0,0,0,0);
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT) && !defined(TEST_CUDA)
    auto* wall=sdk.createRigidStatic(PxTransform(PxVec3(0,-8,0)));
    auto* solid=sdk.createMaterial(.5f,.25f,0);
#endif
    auto simulate=[&]() {
        Probe a(ctx),b(ctx);
        if(!scene || !mat || !a.init(sdk,*scene,*mat,0,(mode&2)!=0) || !b.init(sdk,*scene,*mat,1,(mode&2)!=0)) return false;
#ifdef TEST_PARTICLE_BUFFER_PEER
        a.peer=&b;
        b.peer=&a;
#endif
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT) && !defined(TEST_CUDA)
        if(!wall || !solid || !PxRigidActorExt::createExclusiveShape(*wall,PxBoxGeometry(1,1,1),*solid) ||
           !scene->addActor(*wall)) return false;
#endif
        for(PxU32 f=0;f<8;++f)
        {
            a.prepare(f);
            b.prepare(f);
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT) && !defined(TEST_CUDA)
            if(f==1)
            {
                // A distant static actor causes a separate prediction submission.
                // Reject it twice and retry the same update against the original trace.
                Particles data;
                if(!transfer(ctx,*a.first,data,false)) return false;
                const PxU32 phase=data.phase[0];
                data.phase[0]=0xfffffu;
                if(!transfer(ctx,*a.first,data,true)) return false;
                a.first->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
                for(PxU32 attempt=0;attempt<2;++attempt)
                {
                    if(scene->simulate(.03125f) || a.events!=1 || b.events!=1 ||
                       a.target->getFlatListStartIndex()!=count || b.target->getFlatListStartIndex()!=count) return false;
                    a.prepare(f);
                    b.prepare(f);
                }
                data.phase[0]=phase;
                if(!transfer(ctx,*a.first,data,true)) return false;
                a.first->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
            }
#endif
            PxU32 error=0;
            if(!scene->simulate(.03125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!a.record(trace,f) || !b.record(trace,f)) return false;
        }
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT) && !defined(TEST_CUDA)
        // Reject while a shorter prefix is visible to the worker. A failed
        // frame must not expose those offsets to the application.
        a.prepare(1);
        b.prepare(1);
        a.reject=mode&1?1:2;
        PxU32 error=0;
        if(!scene->simulate(.03125f) || !scene->fetchResults(true,&error) ||
           error!=PxU32(PxErrorCode::eINTERNAL_ERROR)) return false;
        scene->fetchResultsParticleSystem();
        if(a.external!=count || a.offsets[a.reject].y!=1.f || a.target->getFlatListStartIndex()!=count ||
           b.target->getFlatListStartIndex()!=count) return false;
        std::printf("Mode %u rejected callback %u, committed offsets retained\n",mode,a.reject);
#endif
        return true;
    };
    const bool ok=simulate();
#if defined(TEST_PARTICLE_BUFFER_CALLBACK_REJECT) && !defined(TEST_CUDA)
    if(wall) wall->release();
    if(solid) solid->release();
#endif
    if(scene) scene->release();
    if(mat) mat->release();
    return ok;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3};
#ifdef TEST_PARTICLE_BUFFER_PEER
    return sceneTraceMain(argc,argv,"Particle peer callbacks",modes,run);
#else
    return sceneTraceMain(argc,argv,"Particle buffer callbacks",modes,run);
#endif
}
