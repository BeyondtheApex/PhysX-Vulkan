// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef TEST_CUDA
#include <PxParticleGpu.h>
#include <vector>
struct Probe final : PxParticleSystemCallback
{
    Context& ctx;
    FILE* trace;
    PxU32 frame=0;
    bool valid=true;
    Probe(Context& c,FILE* f):ctx(c),trace(f) {}
    using System=PxGpuMirroredPointer<PxGpuParticleSystem>;
    void write(const void* src,size_t len)
    {
        if(trace && (len && std::fwrite(src,1,len,trace)!=len)) valid=false;
    }
    void observe(PxU32 stage,const System& sys,CUstream stream)
    {
        const auto& s=*sys.mHostPtr;
        auto* driver=ctx.getCudaContext();
        if(driver->streamSynchronize(stream)) { valid=false; return; }
        const auto& m=s.mCommonData;
        const PxU32 n=m.mNumParticles,cap=m.mMaxParticles;
        const PxU32 header[]={frame,stage,n,cap,m.mMaxNeighborhood,m.mNumParticleBuffers};
        write(header,sizeof(header));
        // Only record live slots that have been initialized by the solver.
        if(!n || (frame==1 && stage==0)) return;
        auto read=[&](const void* src,void* dst,size_t size) {
            if(!src || driver->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),size)) valid=false;
        };
        std::vector<PxU32> tmp(4*n),counts(n),indices(n*m.mMaxNeighborhood);
        auto field=[&](const void* src,PxU32 words) {
            read(src,tmp.data(),4ull*words);
            write(tmp.data(),4ull*words);
        };
        field(s.mUnsortedPositions_InvMass,4*n);
        field(s.mUnsortedVelocities,4*n);
        field(s.mUnsortedPhaseArray,n);
        field(s.mSortedPositions_InvMass,4*n);
        field(s.mSortedVelocities,4*n);
        field(s.mSortedPhaseArray,n);
        field(s.mUnsortedToSortedMapping,n);
        field(s.mSortedToUnsortedMapping,n);
        read(s.mParticleSelfCollisionCount,counts.data(),n*4);
        write(counts.data(),n*4);
        read(s.mCollisionIndex,indices.data(),indices.size()*4);
        for(PxU32 j=0;j<n;++j)
        {
            if(counts[j]>m.mMaxNeighborhood) { valid=false; return; }
            for(PxU32 k=0;k<counts[j];++k)
            {
                const PxU32 index=indices[k*n+j];
                if(index==j || index>=n) valid=false;
                write(&index,4);
            }
        }
    }
    void onBegin(const System& s,CUstream c) override { ++frame; observe(0,s,c); }
    void onAdvance(const System& s,CUstream c) override { observe(1,s,c); }
    void onPostSolve(const System& s,CUstream c) override { observe(2,s,c); }
};
#else
struct Probe final : PxVulkanParticleSystemCallback
{
    using View=PxVulkanParticleSystemViews;
    Context& ctx;
    FILE* trace;
    Transfer temp;
    PxU32 frame=0,events=0;
    static constexpr PxU32 slot=(21+96)*count;
    PxU32 headers[3][6]={};
    Probe(Context& c,FILE* f):ctx(c),trace(f),temp{PxGetVulkanDevice(c).device} {}
    bool init() { return allocateReadback(ctx,temp,3*slot*sizeof(PxU32)); }
    bool observe(PxU32 stage,const View& v,VkCommandBuffer cmd)
    {
        if(events>=3 || v.nbParticles>count || v.maxParticles!=count+1 || v.maxNeighborhood!=96 ||
           v.context!=&ctx || !v.system || !v.status || v.nbParticleBuffers!=1 ||
           v.hasState!=(stage!=0 || frame!=1) || v.neighborStride!=v.nbParticles) return false;
        const PxU32 n=v.nbParticles;
        const PxU32 header[]={frame,stage,n,v.maxParticles,v.maxNeighborhood,v.nbParticleBuffers};
        VkDeviceSize offset=4ull*events*slot;
        PxMemCopy(headers[events++],header,sizeof(header));
        if(!n || !v.hasState) return true;
        auto copy=[&](const PxVulkanParticleRange& r,PxU32 width) {
            if(!r.buffer || r.bytes!=4ull*n*width) return false;
            const VkBufferCopy region={r.offset,offset,r.bytes};
            vkCmdCopyBuffer(cmd,r.buffer,temp.staging,1,&region);
            offset+=r.bytes;
            return true;
        };
        return v.nbGroups==1 && v.groupMaterials.bytes==4 && v.materialStride==15 &&
               v.materials.bytes==4ull*v.nbMaterials*v.materialStride &&
               copy(v.positionInvMass,4) && copy(v.velocity,4) && copy(v.phase,1) &&
               copy(v.sortedPositionInvMass,4) && copy(v.sortedVelocity,4) && copy(v.sortedPhase,1) &&
               copy(v.unsortedToSorted,1) && copy(v.sortedToUnsorted,1) &&
               copy(v.neighborCount,1) && copy(v.neighborIndices,96);
    }
    bool onBegin(const View& s,VkCommandBuffer cmd) override { ++frame; return observe(0,s,cmd); }
    bool onAdvance(const View& s,VkCommandBuffer cmd) override { return observe(1,s,cmd); }
    bool onPostSolve(const View& s,VkCommandBuffer cmd) override { return observe(2,s,cmd); }

    bool flush()
    {
        if(events!=(frame==3?2u:3u)) return false;
        void* raw=nullptr;
        if(vkMapMemory(temp.device,temp.memory,0,VK_WHOLE_SIZE,0,&raw)!=VK_SUCCESS) return false;
        bool valid=true;
        auto write=[&](const PxU32* data,PxU32 words) {
            if(trace && std::fwrite(data,4,words,trace)!=words) valid=false;
        };
        for(PxU32 e=0;e<events && valid;++e)
        {
            const PxU32* h=headers[e];
            write(h,6);
            const PxU32 n=h[2];
            if(!n || (frame==1 && h[1]==0)) continue;
            const auto* data=static_cast<const PxU32*>(raw)+e*slot;
            write(data,21*n);
            const auto* counts=data+20*n;
            const auto* indices=counts+n;
            for(PxU32 i=0;i<n && valid;++i)
            {
                if(counts[i]>96) { valid=false; break; }
                for(PxU32 k=0;k<counts[i];++k)
                {
                    const auto* index=indices+k*n+i;
                    if(*index==i || *index>=n) valid=false;
                    write(index,1);
                }
            }
        }
        vkUnmapMemory(temp.device,temp.memory);
        events=0;
        return valid;
    }
};
#endif

static bool runCallbacks(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool pairs,FILE* trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=PxVec3(0,-8,0);
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    Probe cb(ctx,trace);
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !scene->addActor(*system)) return false;
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        const PxU32 phase=system->createPhase(material,PxParticlePhaseFlag::eParticlePhaseSelfCollide);
        Particles data;
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(.5f*(i%32)-(pairs&&(i&1)?.375f:0.f),0,.5f*(i/32),1);
            data.velocity[i]=PxVec4(2,0,0,0);
            data.phase[i]=phase;
        }
        if(material->getFriction()!=.2f || sdk.getNbPBDMaterials()!=1 || !transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
#ifdef TEST_CUDA
        system->setParticleSystemCallback(&cb);
#else
        if(!cb.init() || !PxSetVulkanParticleSystemCallback(*system,&cb) ||
           PxGetVulkanParticleSystemCallback(*system)!=&cb) return false;
#endif
        for(PxU32 frame=1;frame<=5;++frame)
        {
            if(frame==2 || frame==5)
            {
                data.position[0]=PxVec4(-100,10,10,1);
                if(!transfer(ctx,*user,data,true)) return false;
                user->raiseFlags(PxParticleBufferFlag::eUPDATE_POSITION);
            }
            if(frame==3) user->setNbActiveParticles(0);
            if(frame==4) user->setNbActiveParticles(64);
            PxU32 error=0;
            if(!scene->simulate(.125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
#ifdef TEST_CUDA
            if(!cb.valid || cb.frame!=frame) return false;
#else
            if(cb.frame!=frame || !cb.flush()) return false;
#endif
        }
#ifndef TEST_CUDA
        if(!PxSetVulkanParticleSystemCallback(*system,nullptr) || PxGetVulkanParticleSystemCallback(*system)) return false;
#endif
        std::printf("Callback measurement %s %s, five frames with 1024/1024/0/64/64 live particles\n",tgs?"TGS":"PGS",pairs?"pairs":"free");
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(scene) scene->release();
    return ok;
}
