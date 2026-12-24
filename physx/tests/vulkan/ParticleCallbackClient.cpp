// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifdef TEST_CUDA
#include <PxParticleGpu.h>
#include <gpu/PxPhysicsGpu.h>
#include <PxParticleNeighborhoodProvider.h>
#include <PxSmoothing.h>
#include <PxAnisotropy.h>
#else
#include <PxVulkanAnisotropy.h>
#ifdef TEST_PARTICLE_CALLBACK_FEM_RETRY
#include <PxVulkanDeformableSurface.h>
#pragma warning(push)
#pragma warning(disable:4505)
#include "SurfacePinCases.h"
#pragma warning(pop)
#endif
#endif

namespace {
constexpr PxU32 count=6,live=2*count,capacity=2*(count+1);
#include "InstalledClient/ParticleIO.h"
enum Option : PxU32 { Temporal=1,Off=2,Toggle=4,Reorder=8,Migrate=16,Write=32,Phase=64 };
#ifdef TEST_CUDA
using Base=PxParticleSystemCallback;
using User=PxParticleBuffer;
using Multi=PxMultiCallback;
#else
using Base=PxVulkanParticleSystemCallback;
using User=PxVulkanParticleBuffer;
using Multi=PxVulkanMultiCallback;
#endif
// Capture every live GPU attribute shared by the public callback views.
// Ignore unused slots beyond each particle's neighbor count.
struct Snapshot
{
    PxVec4 position[live],velocity[live],sortedPosition[live],sortedVelocity[live];
    PxU32 phase[live],sortedPhase[live],forward[live],reverse[live],neighbors[live],indices[live*96];
    bool matches(const Snapshot& old) const
    {
        if(std::memcmp(this,&old,offsetof(Snapshot,indices))) return false;
        for(PxU32 i=0;i<live;++i)
        {
            if(neighbors[i]>96) return false;
            for(PxU32 k=0;k<neighbors[i];++k)
            {
                const PxU32 slot=k*live+i;
                if(indices[slot]!=old.indices[slot] || indices[slot]>=live) return false;
            }
        }
        return true;
    }
};
struct Probe final : Base
{
    Context& ctx;
    PxU32 frame=0,mode=0,begins=0,advances=0,posts=0;
    Snapshot prior={},sample[2]={};
    bool ok=true,rejectPrediction=false;
    Probe(Context& context,PxU32 m):ctx(context),mode(m) {}
    bool hasPrevious() const { return frame>0 && !(frame==4 && (mode&Migrate)); }
    // Only xyz is writable. Preserve the SDK's fourth velocity component.
    bool beginWrite() const { return (rejectPrediction || (mode&Write)) && hasPrevious(); }
    PxVec3 velocity(bool sorted) const { return PxVec3(.25f,frame*.125f,sorted?.375f:-.25f); }
    bool read()
    {
        if(!ok || !download()) return false;
        if(hasPrevious() && !sample[0].matches(prior))
        {
            std::printf("Inconsistent onBegin history at frame %u\n",frame);
            return false;
        }
        prior=sample[1];
        return true;
    }
#ifdef TEST_CUDA
    using View=PxGpuMirroredPointer<PxGpuParticleSystem>;
    bool init() { return true; }
    bool download() { return true; }
    void capture(const View& view,CUstream stream,PxU32 slot)
    {
        const auto& s=*view.mHostPtr;
        auto* driver=ctx.getCudaContext();
        auto& out=sample[slot];
#ifdef TEST_PARTICLE_GRID
        if(s.mCommonData.mGridSizeX!=24 || s.mCommonData.mGridSizeY!=40 || s.mCommonData.mGridSizeZ!=56)
        { ok=false; return; }
#endif
        if(s.mCommonData.mNumParticles!=live || s.mCommonData.mMaxNeighborhood!=96 ||
           driver->streamSynchronize(stream)) { ok=false; return; }
        auto copy=[&](const void* src,auto& dst) {
            if(!src || driver->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),sizeof(dst))) ok=false;
        };
        copy(s.mUnsortedPositions_InvMass,out.position);
        copy(s.mUnsortedVelocities,out.velocity);
        copy(s.mSortedPositions_InvMass,out.sortedPosition);
        copy(s.mSortedVelocities,out.sortedVelocity);
        copy(s.mUnsortedPhaseArray,out.phase);
        copy(s.mSortedPhaseArray,out.sortedPhase);
        copy(s.mUnsortedToSortedMapping,out.forward);
        copy(s.mSortedToUnsortedMapping,out.reverse);
        copy(s.mParticleSelfCollisionCount,out.neighbors);
        copy(s.mCollisionIndex,out.indices);
    }
    void update(const View& view,CUstream stream,bool sorted)
    {
        const auto& s=*view.mHostPtr;
        auto* dst=sorted?s.mSortedVelocities:s.mUnsortedVelocities;
        const auto v=velocity(sorted);
        auto* driver=ctx.getCudaContext();
        if(!dst || driver->streamSynchronize(stream) ||
           driver->memcpyHtoD(reinterpret_cast<CUdeviceptr>(dst),&v,sizeof(v))) ok=false;
    }
    void onBegin(const View& view,CUstream stream) override
    {
        ++begins;
        if(hasPrevious()) capture(view,stream,0);
        if(beginWrite()) update(view,stream,false);
    }
    void onAdvance(const View& view,CUstream stream) override
    {
        ++advances;
        if(mode&Write) update(view,stream,true);
    }
    void onPostSolve(const View& view,CUstream stream) override
    {
        ++posts;
        capture(view,stream,1);
    }
#else
    using View=PxVulkanParticleSystemViews;
    Transfer temp{PxGetVulkanDevice(ctx).device};
    bool init() { return allocateReadback(ctx,temp,sizeof(sample)); }
    bool capture(const View& v,VkCommandBuffer cmd,PxU32 slot)
    {
#ifdef TEST_PARTICLE_GRID
        if(v.gridSizeX!=24 || v.gridSizeY!=40 || v.gridSizeZ!=56) return false;
#endif
        if(!v.hasState || v.nbParticles!=live || v.maxNeighborhood!=96 || v.neighborStride!=live) return false;
        auto& out=sample[slot];
        auto copy=[&](const PxVulkanParticleRange& src,auto& dst) {
            if(!src.buffer || src.bytes!=sizeof(dst)) return false;
            const auto offset=static_cast<VkDeviceSize>(reinterpret_cast<char*>(dst)-reinterpret_cast<char*>(sample));
            const VkBufferCopy region={src.offset,offset,src.bytes};
            vkCmdCopyBuffer(cmd,src.buffer,temp.staging,1,&region);
            return true;
        };
        return copy(v.positionInvMass,out.position) && copy(v.velocity,out.velocity) &&
               copy(v.sortedPositionInvMass,out.sortedPosition) && copy(v.sortedVelocity,out.sortedVelocity) &&
               copy(v.phase,out.phase) && copy(v.sortedPhase,out.sortedPhase) &&
               copy(v.unsortedToSorted,out.forward) && copy(v.sortedToUnsorted,out.reverse) &&
               copy(v.neighborCount,out.neighbors) && copy(v.neighborIndices,out.indices);
    }
    bool update(const View& view,VkCommandBuffer cmd,bool sorted)
    {
        const auto dst=sorted?view.sortedVelocity:view.velocity;
        const auto v=velocity(sorted);
        if(!view.hasState || !dst.buffer || dst.bytes<sizeof(v)) return false;
        vkCmdUpdateBuffer(cmd,dst.buffer,dst.offset,sizeof(v),&v);
        return true;
    }
    bool onBegin(const View& view,VkCommandBuffer cmd) override
    {
        if(!rejectPrediction) ++begins;
        if(hasPrevious() && !capture(view,cmd,0)) return false;
        if(!beginWrite()) return true;
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        return update(view,cmd,false);
    }
    bool onAdvance(const View& view,VkCommandBuffer cmd) override
    {
        if(!rejectPrediction) ++advances;
        return !(mode&Write) || update(view,cmd,true);
    }
    bool onPostSolve(const View& view,VkCommandBuffer cmd) override
    {
        if(rejectPrediction) return false;
        ++posts;
        return capture(view,cmd,1);
    }
    bool download()
    {
        void* data=nullptr;
        if(vkMapMemory(temp.device,temp.memory,0,sizeof(sample),0,&data)!=VK_SUCCESS) return false;
        PxMemCopy(sample,data,sizeof(sample));
        vkUnmapMemory(temp.device,temp.memory);
        return true;
    }
#endif
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&Temporal?PxSolverType::eTGS:PxSolverType::ePGS;
    if(mode&Temporal) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0,-1,0);
    Probe probe(ctx,mode);
    Multi chain;
    User* users[2]={};
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* smooth=PxGetPhysicsGpu()->createSmoothedPositionGenerator(&ctx,capacity);
    auto* axes=PxGetPhysicsGpu()->createAnisotropyGenerator(&ctx,capacity);
    auto* host=Ext::PxCudaHelpersExt::allocPinnedHostBuffer<PxVec4>(ctx,4*capacity);
    PxSmoothedPositionCallback sc;
    PxAnisotropyCallback ac;
    for(auto& user:users) user=sdk.createParticleBuffer(count+1,&ctx);
#else
#ifdef TEST_PARTICLE_CALLBACK_FEM_RETRY
    desc.gpuDynamicsConfig.maxDeformableSurfaceContacts=1;
    desc.filterShader=floorFilter;
#endif
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* smooth=PxCreateVulkanSmoothedPositionGenerator(ctx,capacity);
    auto* axes=PxCreateVulkanAnisotropyGenerator(ctx,capacity);
    for(auto& user:users) user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* mat=sdk.createPBDMaterial(.2f,.125f,0,.25f,0,.125f,.0625f,0,0);
    auto* other=sdk.createPBDMaterial(.25f,.25f,0,.125f,0,0,.125f,0,0);
#if defined(TEST_PARTICLE_CALLBACK_RETRY) && !defined(TEST_CUDA)
    PxRigidStatic* wall=nullptr;
    {
        wall=sdk.createRigidStatic(PxTransform(PxVec3(0,-8,0)));
        auto* solid=sdk.createMaterial(.5f,.25f,0);
        if(!wall || !solid || !PxRigidActorExt::createExclusiveShape(*wall,PxBoxGeometry(1.f,1.f,1.f),*solid) ||
           !scene->addActor(*wall)) return false;
        solid->release();
    }
#endif
    auto simulate=[&]() {
#ifdef TEST_PARTICLE_GRID
        if(!system) return false;
        system->setGridSizeX(24);
        system->setGridSizeY(40);
        system->setGridSizeZ(56);
        if(system->getGridSizeX()!=24 || system->getGridSizeY()!=40 || system->getGridSizeZ()!=56) return false;
#endif
        if(!scene || !system || !mat || !other || !smooth || !axes || !probe.init() || !chain.addCallback(&probe) ||
           !users[0] || !users[1] || !scene->addActor(*system)) return false;
        system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,(mode&Off)!=0);
        system->setContactOffset(.125f);
        const PxParticlePhaseFlags flags=PxParticlePhaseFlags(PxParticlePhaseFlag::eParticlePhaseSelfCollide)|
                                         PxParticlePhaseFlag::eParticlePhaseFluid;
        const PxU32 first=system->createPhase(mat,flags);
        Particles data[2];
        for(PxU32 j=0;j<2;++j)
        {
            for(PxU32 i=0;i<count;++i)
            {
                data[j].position[i]=PxVec4(.09375f*(i%3),.015625f*((i+j)%3),.09375f*(i/3+2*j),1);
#ifdef TEST_PARTICLE_GRID
                // Cross a bit discarded by the mask in both directions.
                if(mode&Reorder) data[j].position[i]+=PxVec4(1.625f,-1.625f,1.625f,0);
#endif
                data[j].velocity[i]=PxVec4(.03125f*i,.0625f*j,0,0);
                data[j].phase[i]=first;
            }
            if(!transfer(ctx,*users[j],data[j],true)) return false;
            users[j]->setNbActiveParticles(count);
            users[j]->raiseFlags(PxParticleBufferFlag::eALL);
            system->addParticleBuffer(users[j]);
        }
#ifdef TEST_CUDA
        if(!host || !chain.addCallback(&sc) || !chain.addCallback(&ac)) return false;
        smooth->setResultBufferHost(host);
        axes->setResultBufferHost(host+capacity,host+2*capacity,host+3*capacity);
        sc.initialize(smooth);
        ac.initialize(axes);
        system->setParticleSystemCallback(&chain);
#else
        if(!smooth->setResultBufferHost() || !axes->setResultBufferHost() ||
           !chain.addCallback(smooth) || !chain.addCallback(axes) || !PxSetVulkanParticleSystemCallback(*system,&chain)) return false;
#endif
        for(PxU32 f=0;f<7;++f)
        {
            probe.frame=f;
#if defined(TEST_PARTICLE_CALLBACK_FEM_RETRY) && !defined(TEST_CUDA)
            if(f==2)
            {
                auto* cloth=PxCreateVulkanDeformableSurface(sdk,ctx);
                PxVec4 state[9];
                const PxVulkanSurfaceHostData fields={state,state+3,state+6,3};
                if(!cloth || !setupPinnedSurface(sdk,*cloth,*scene,mode,state,6) ||
                   !PxUploadVulkanSurfaceData(*cloth,fields,PxDeformableSurfaceDataFlag::eALL)) return false;
                auto changed=data[0];
                changed.position[0]=PxVec4(.25f,.25f,.0625f,1);
                changed.position[1]=PxVec4(.625f,.25f,.0625f,1);
                if(!transfer(ctx,*users[0],changed,true)) return false;
                users[0]->raiseFlags(PxParticleBufferFlag::eUPDATE_POSITION);
                probe.rejectPrediction=true;
                if((mode&Temporal) && !PxSetVulkanParticleSystemCallback(*system,nullptr)) return false;
                for(PxU32 attempt=0;attempt<2;++attempt)
                {
                    PxU32 error=0;
                    if(!scene->simulate(.03125f) || !scene->fetchResults(true,&error) ||
                       error!=PxU32(PxErrorCode::eINTERNAL_ERROR)) return false;
                    scene->fetchResultsParticleSystem();
                }
                if(!PxSetVulkanParticleSystemCallback(*system,&chain)) return false;
                probe.rejectPrediction=false;
                cloth->release();
                if(!transfer(ctx,*users[0],data[0],true)) return false;
                users[0]->raiseFlags(PxParticleBufferFlag::eUPDATE_POSITION);
            }
#endif
#if defined(TEST_PARTICLE_CALLBACK_RETRY) && !defined(TEST_CUDA)
            if(f==2)
            {
                PxVulkanParticleBuffer* growth=nullptr;
                // Trigger reallocation of the sorted and contact buffers
                // without adding a live particle. A membership change forces
                // full upload, so keep it separate from clean onBegin writes.
                if((mode&Temporal) && !(mode&Write))
                {
                    growth=PxCreateVulkanParticleBuffer(sdk,31,ctx);
                    if(!growth) return false;
                    system->addParticleBuffer(growth);
                }
                probe.rejectPrediction=true;
                const PxU32 original=data[0].phase[0];
                data[0].phase[0]=0x000fffffu;
                if(!transfer(ctx,*users[0],data[0],true)) return false;
                users[0]->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
                // A static actor enables the split GPU prediction submit.
                // An invalid phase rejects that step before scene dispatch.
                // Exercise a late observer as well as callbacks that
                // ran during one or both rejected predictions.
                const bool unbind=(mode&Temporal)!=0;
                if(unbind && !PxSetVulkanParticleSystemCallback(*system,nullptr)) return false;
                if(scene->simulate(.03125f)) return false;
                if(unbind && !(mode&Write) && !PxSetVulkanParticleSystemCallback(*system,&chain)) return false;
                if(scene->simulate(.03125f)) return false;
                if(unbind && (mode&Write) && !PxSetVulkanParticleSystemCallback(*system,&chain)) return false;
                probe.rejectPrediction=false;
                if(growth)
                {
                    system->removeParticleBuffer(growth);
                    growth->release();
                }
                data[0].phase[0]=original;
                if(!transfer(ctx,*users[0],data[0],true)) return false;
                users[0]->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
            }
#endif
            if((mode&Toggle) && (f==2 || f==5))
                system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,(f==2)!=bool(mode&Off));
            if((mode&Phase) && f==2)
            {
                const auto second=system->createPhase(other,flags);
                const auto third=system->createPhase(mat,flags);
                PxPBDMaterial* selected=nullptr;
                if(system->getNbParticleMaterials()!=2 || system->getParticleMaterials(&selected,1,1)!=1 ||
                   selected!=other || (second&0xfffff)!=1 || (third&0xfffff)!=2) return false;
                for(PxU32 i=0;i<count;++i) data[1].phase[i]=i%2?second:third;
                if(!transfer(ctx,*users[1],data[1],true)) return false;
                users[1]->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
            }
            if((mode&Migrate) && f==4)
            {
                for(auto* user:users) system->removeParticleBuffer(user);
                scene->removeActor(*system);
                if(!scene->addActor(*system)) return false;
                system->createPhase(mat,flags);
                for(auto* user:users)
                {
                    user->raiseFlags(PxParticleBufferFlag::eALL);
                    system->addParticleBuffer(user);
                }
            }
            if((mode&Reorder) && f==3)
            {
                system->removeParticleBuffer(users[0]);
                system->addParticleBuffer(users[0]);
            }
            PxU32 error=0;
            if(!scene->simulate(.03125f) || !scene->fetchResults(true,&error) || error) return false;
            scene->fetchResultsParticleSystem();
            if(!probe.read() || probe.begins!=f+1 || probe.advances!=f+1 || probe.posts!=f+1) return false;
            PxVec4 counts[live/4];
            for(PxU32 i=0;i<live;++i) counts[i/4][i%4]=float(probe.prior.neighbors[i]);
            if(!trace.compare(counts,live/4,f,"neighbors")) return false;
            for(PxU32 j=0;j<2;++j)
            {
                if(!transfer(ctx,*users[j],data[j],false) || !trace.compare(data[j].position,count,f,"position") ||
                   !trace.compare(data[j].velocity,count,f,"velocity")) return false;
            }
            for(PxU32 j=0;j<4;++j)
            {
#ifdef TEST_CUDA
                const auto* row=host+j*capacity;
#else
                const auto* row=j?axes->getAnisotropyHost(j-1):smooth->getSmoothedPositionsHost();
#endif
                if(!trace.compare(row,live,f,j?"axes":"smoothing")) return false;
            }
        }
#if defined(TEST_PARTICLE_CALLBACK_FAILURE) && !defined(TEST_CUDA)
        // Without any rigid actor, the error reaches the submitted solve.
        // A failed scene must reject the next step before any callback.
        probe.frame=7;
        if((mode&Temporal) && !PxSetVulkanParticleSystemCallback(*system,nullptr)) return false;
        data[0].phase[0]=0x000fffffu;
        if(!transfer(ctx,*users[0],data[0],true)) return false;
        users[0]->raiseFlags(PxParticleBufferFlag::eUPDATE_PHASE);
        PxU32 failure=0;
        if(!scene->simulate(.03125f) || !scene->fetchResults(true,&failure) ||
           failure!=PxU32(PxErrorCode::eINTERNAL_ERROR)) return false;
        const auto before=probe.begins;
        if(before!=(mode&Temporal?7u:8u) || !PxSetVulkanParticleSystemCallback(*system,&chain) ||
           scene->simulate(.03125f) || probe.begins!=before) return false;
#endif
        return true;
    };
    const bool ok=simulate();
#if defined(TEST_PARTICLE_CALLBACK_RETRY) && !defined(TEST_CUDA)
    if(wall) wall->release();
#endif
    if(system) system->release();
    for(auto* user:users) if(user) user->release();
    if(mat) mat->release();
    if(other) other->release();
    if(scene) scene->release();
    if(smooth) smooth->release();
    if(axes) axes->release();
#ifdef TEST_CUDA
    if(host) Ext::PxCudaHelpersExt::freePinnedHostBuffer(ctx,host);
#endif
    return ok;
}
}
int main(int argc,char** argv)
{
    const PxU32 modes[]={
#ifdef TEST_PARTICLE_CALLBACK_DIAGNOSTIC
        Toggle,Toggle|Temporal,Off|Toggle,Off|Toggle|Temporal,
        Migrate,Migrate|Temporal,Migrate|Write,Migrate|Write|Temporal,
        Migrate|Write|Phase,Migrate|Write|Phase|Temporal
#else
        0,Temporal,Off,Off|Temporal,Reorder,Reorder|Temporal,
        Write,Write|Temporal,Phase,Phase|Temporal,
        Write|Phase,Write|Phase|Temporal,Write|Phase|Reorder,Write|Phase|Reorder|Temporal
#endif
    };
    return sceneTraceMain(argc,argv,"Particle callback chain",modes,run);
}
