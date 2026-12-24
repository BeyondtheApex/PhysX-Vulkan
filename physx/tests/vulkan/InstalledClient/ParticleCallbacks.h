// SPDX-License-Identifier: Apache-2.0
#pragma once

// Check the SDK contract independently of the variable-length neighbor trace.
static bool checkCommon(PxU32 x,PxU32 y,PxU32 z,PxU32 cells,float cell,float distance,float inv,float sq,PxU32 diffuse)
{
    const float expected=2.f*(.1f+.001f);
    return x==128 && y==128 && z==128 && cells==128*128*128 && cell==expected*1.01f &&
           distance==expected && inv==1.f/expected && sq==expected*expected && diffuse==0;
}

static bool checkMaterial(const PxU32* words)
{
    // The original NpFactory never initializes the reserved flags word.
    // Validate every FP32 field on both backends and deterministic Vulkan flags.
    const PxU32 expected[]={0x3e4ccccd,0,0,0x3f800000,0,0,0x3dcccccd,0,0,0,0,0,0x3f800000,0x3f800000,0x3f800000};
    for(PxU32 i=0;i<15;++i)
    {
#ifdef TEST_CUDA
        if(i==5) continue;
#endif
        if(words[i]==expected[i]) continue;
        std::printf("PBD material word %u expected %08x got %08x\n",i,expected[i],words[i]);
        return false;
    }
    return true;
}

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
        auto& s=*sys.mHostPtr;
        auto* driver=ctx.getCudaContext();
        if(driver->streamSynchronize(stream)) { valid=false; return; }
        const auto& m=s.mCommonData;
        if(!checkCommon(m.mGridSizeX,m.mGridSizeY,m.mGridSizeZ,s.getNumCells(),m.mGridCellWidth,
                        m.mParticleContactDistance,m.mParticleContactDistanceInv,m.mParticleContactDistanceSq,
                        m.mMaxDiffuseParticles)) valid=false;
        const PxU32 n=m.mNumParticles,cap=m.mMaxParticles;
        const PxU32 header[]={frame,stage,n,cap,m.mMaxNeighborhood,m.mNumParticleBuffers};
        write(header,sizeof(header));
        // Only record live slots that have been initialized by the solver.
        if(!n || (frame==1 && stage==0)) return;
        auto read=[&](const void* src,void* dst,size_t size) {
            if(!src || driver->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),size)) valid=false;
        };
        PxU32 material[15]={};
        read(s.mParticleMaterials,material,sizeof(material));
        if(frame==1 && stage==1) std::printf("CUDA reserved PBD flags (uninitialized): %08x\n",material[5]);
        if(!checkMaterial(material)) valid=false;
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
    static constexpr PxU32 slot=(21+96)*count+16;
    PxU32 headers[3][6]={};
    Probe(Context& c,FILE* f):ctx(c),trace(f),temp{PxGetVulkanDevice(c).device} {}
    bool init() { return allocateReadback(ctx,temp,3*slot*sizeof(PxU32)); }
    bool observe(PxU32 stage,const View& v,VkCommandBuffer cmd)
    {
        if(!checkCommon(v.gridSizeX,v.gridSizeY,v.gridSizeZ,v.getNumCells(),v.gridCellWidth,
                        v.particleContactDistance,v.particleContactDistanceInv,v.particleContactDistanceSq,
                        v.maxDiffuseParticles)) return false;
        if(events>=3 || v.nbParticles>count || v.maxParticles!=count+1 || v.maxNeighborhood!=96 ||
           v.context!=&ctx || v.gpuIndex!=0 || !v.system || !v.status || v.nbParticleBuffers!=1 ||
           v.hasState!=(stage!=0 || frame!=1) || v.neighborStride!=v.nbParticles) return false;
        const PxU32 n=v.nbParticles;
        const PxU32 header[]={frame,stage,n,v.maxParticles,v.maxNeighborhood,v.nbParticleBuffers};
        VkDeviceSize offset=4ull*events*slot;
        PxMemCopy(headers[events++],header,sizeof(header));
        if(!n || !v.hasState) return true;
        auto words=[&](const PxVulkanParticleRange& r,PxU32 size) {
            if(!r.buffer || r.bytes!=4ull*size) return false;
            const VkBufferCopy region={r.offset,offset,r.bytes};
            vkCmdCopyBuffer(cmd,r.buffer,temp.staging,1,&region);
            offset+=r.bytes;
            return true;
        };
        auto copy=[&](const PxVulkanParticleRange& r,PxU32 width) { return words(r,n*width); };
        return v.nbGroups==1 && v.nbMaterials==1 && v.materialStride*4==sizeof(PxVulkanPBDMaterialData) &&
               words(v.groupMaterials,1) && words(v.materials,15) &&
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
            const auto* group=static_cast<const PxU32*>(raw)+e*slot;
            if(*group || !checkMaterial(group+1)) { valid=false; break; }
            const auto* data=group+16;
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
#ifdef TEST_CUDA
    PxMultiCallback chain;
#else
    PxVulkanMultiCallback chain;
#endif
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
        if(!chain.addCallback(&cb) || chain.addCallback(&cb)) return false;
#ifdef TEST_CUDA
        system->setParticleSystemCallback(&chain);
#else
        if(!cb.init() || !PxSetVulkanParticleSystemCallback(*system,&chain) ||
           PxGetVulkanParticleSystemCallback(*system)!=&chain) return false;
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
        if(!chain.removeCallback(&cb) || chain.removeCallback(&cb)) return false;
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

static bool indexTest(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool direct)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    if(direct) desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* a=sdk.createScene(desc);
    auto* b=sdk.createScene(desc);
    auto create=[&]() {return sdk.createPBDParticleSystem(ctx);};
#else
    auto* a=PxCreateVulkanScene(sdk,desc,ctx);
    auto* b=PxCreateVulkanScene(sdk,desc,ctx);
    auto create=[&]() {return PxCreateVulkanPBDParticleSystem(sdk,ctx);};
    struct CheckIndex final : PxVulkanParticleSystemCallback
    {
        PxPBDParticleSystem* system=nullptr;
        PxU32 expected=PX_MAX_U32,events=0;
        bool check(const PxVulkanParticleSystemViews& v,PxU32 stage)
        {
            return events++==stage && v.system==system && v.gpuIndex==expected && !v.nbParticles;
        }
        bool onBegin(const PxVulkanParticleSystemViews& v,VkCommandBuffer) override { return check(v,0); }
        bool onAdvance(const PxVulkanParticleSystemViews&,VkCommandBuffer) override { return false; }
        bool onPostSolve(const PxVulkanParticleSystemViews& v,VkCommandBuffer) override { return check(v,1); }
    } callbacks[5];
#endif
    PxPBDParticleSystem* systems[5]={};
    auto run=[&]() {
        if(!a || !b) return false;
        auto allocate=[&](PxU32 i) {
            if(!(systems[i]=create())) return false;
#ifndef TEST_CUDA
            callbacks[i].system=systems[i];
            if(!PxSetVulkanParticleSystemCallback(*systems[i],&callbacks[i])) return false;
#endif
            return true;
        };
        for(PxU32 i=0;i<5;++i) if(!allocate(i)) return false;
        auto verify=[&](PxU32 i0,PxU32 i1,PxU32 i2,PxU32 i3,PxU32 i4) {
            const PxU32 expected[]={i0,i1,i2,i3,i4};
            for(PxU32 i=0;i<5;++i)
            {
                auto& s=*systems[i];
                if((s.getScene()!=nullptr)!=(expected[i]!=PX_MAX_U32)) return false;
#ifdef TEST_CUDA
                // Release builds of the CUDA SDK dereference a null scene.
                if(!s.getScene()) continue;
#else
                if(PxGetVulkanParticleSystemIndex(s)!=expected[i]) return false;
                callbacks[i].expected=expected[i];
#endif
                if(s.getGpuParticleSystemIndex()!=(direct?expected[i]:PX_MAX_U32)) return false;
            }
            return true;
        };
        auto tick=[&](PxScene* scene) {
#ifndef TEST_CUDA
            for(auto& cb:callbacks) cb.events=0;
#endif
            PxU32 error=0;
            if(!scene->simulate(.01f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
#ifndef TEST_CUDA
            for(const auto& cb:callbacks)
                if(cb.events!=(cb.system->getScene()==scene?2u:0u)) return false;
#endif
            return true;
        };
        if(!verify(PX_MAX_U32,PX_MAX_U32,PX_MAX_U32,PX_MAX_U32,PX_MAX_U32)) return false;
        for(PxU32 i=0;i<3;++i) if(!a->addActor(*systems[i])) return false;
        if(!verify(0,1,2,PX_MAX_U32,PX_MAX_U32) || !tick(a) ||
           !verify(0,1,2,PX_MAX_U32,PX_MAX_U32)) return false;
        a->removeActor(*systems[1]);
        if(!a->addActor(*systems[3]) || !b->addActor(*systems[1])) return false;
        if(!verify(0,0,2,3,PX_MAX_U32)) return false;
        if(!tick(b) || !tick(a) || !a->addActor(*systems[4])) return false;
        if(!verify(0,0,2,3,1)) return false;
        a->removeActor(*systems[3]);
        a->removeActor(*systems[2]);
        if(!verify(0,0,PX_MAX_U32,PX_MAX_U32,1)) return false;
        if(!tick(a) || !a->addActor(*systems[2]) || !a->addActor(*systems[3])) return false;
        if(!verify(0,0,2,3,1) || !tick(a)) return false;
        systems[2]->release();
        systems[2]=nullptr;
        if(!allocate(2) || !a->addActor(*systems[2]) || !verify(0,0,4,3,1) || !tick(a)) return false;
        a->release();
        a=nullptr;
        return verify(PX_MAX_U32,0,PX_MAX_U32,PX_MAX_U32,PX_MAX_U32) && tick(b);
    };
    const bool ok=run();
    if(ok) std::printf("Particle indices (%s): stable membership, scene migration and deferred reuse passed\n",
                       direct?"Direct":"standard");
    for(auto* s:systems) if(s) s->release();
    if(a) a->release();
    if(b) b->release();
    return ok;
}

static bool indexTest(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu)
{
    return indexTest(sdk,ctx,cpu,true) && indexTest(sdk,ctx,cpu,false);
}
