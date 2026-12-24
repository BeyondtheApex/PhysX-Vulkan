// SPDX-License-Identifier: Apache-2.0
#include "SurfaceMembrane.h"
#include "SurfaceShell.h"
#include "SurfaceMotion.h"
#include "SurfaceTopology.h"
#include "SurfaceDamping.h"
#include "SurfaceContact.h"
#include "VolumeMotion.h"
#include "VolumeStress.h"
#include "VolumeTree.h"
#include "VolumeResponse.h"
#include "VolumeSelf.h"
#include "GuBV32.h"
#include <limits>
#include "PxPhysicsAPI.h"
#include "extensions/PxDeformableVolumeExt.h"
#include "VolumePlan.h"
#include "VolumeStreams.h"
#include "PxVulkanDeformableVolume.h"
#include "PxVulkanDeformableSurface.h"
#include "extensions/PxDefaultSimulationFilterShader.h"
#include "GuTriangleMesh.h"
#include "extensions/PxTetMakerExt.h"
#include "ParticleDensity.h"
#include "ParticleFrame.h"
#include "ParticleTransfer.h"
#include "ParticleSimulation.h"
#include "ParticleBindings.h"
#include "ParticleIsland.h"
#include "ParticleParameters.h"
#include "ParticleMaterials.h"
#include "PxPBDMaterial.h"
#include "PxPBDParticleSystem.h"
#include "PxScene.h"
#include "task/PxCpuDispatcher.h"
#include "task/PxTask.h"
#include "ParticleBounds.h"
#include "RigidShapeBroadPhase.h"
#include "BpBroadPhase.h"
#include <memory>
#include "ParticleBoundsCases.h"
#include "PxPhysics.h"
#include "common/PxTolerancesScale.h"
#include "ParticleTransferCases.h"
#include "RegressionDevice.h"
#include "ParticleCases.h"
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <fstream>
#include <string>
#include <cmath>
#include <algorithm>

using namespace physx;
using namespace particleFixture;
namespace {
struct Errors : PxErrorCallback
{
    bool failed=false;
    const char* expected=nullptr;
    PxErrorCode::Enum expectedCode=PxErrorCode::eINVALID_OPERATION;
    void reportError(PxErrorCode::Enum code,const char* msg,const char*,int) override
    {
        if(expected && code==expectedCode && std::strstr(msg,expected))
        {
            expected=nullptr;
            return;
        }
        failed=true;
        std::fprintf(stderr,"%s\n",msg);
    }
};

#include "ParticleDensityRegression.h"
#include "ParticleFrameRegression.h"
#include "SurfaceMembraneRegression.h"
#include "SurfaceShellRegression.h"
#include "SurfaceTopologyRegression.h"
#include "SurfaceSceneRegression.h"
#include "SurfaceSelfRegression.h"
#include "SurfacePairRegression.h"
#include "SurfacePinRegression.h"
#include "FemRigidGroups.h"
#include "SurfaceMotionRegression.h"
#include "SurfaceDampingRegression.h"
#include "SurfaceContactRegression.h"
#include "VolumeMotionRegression.h"
#include "VolumeImpulseRegression.h"
#include "VolumeElasticRegression.h"
#include "VolumeVoxelRegression.h"
#include "VolumeStressRegression.h"
#include "VolumeTreeRegression.h"
#include "VolumeResponseRegression.h"
#include "VolumeCook.h"
#include "VolumePartners.h"
#include "ParticleTransferRegression.h"
#include "ParticleBoundsRegression.h"
#include "ParticlePrimitiveRegression.h"
#include "ParticleIslandRegression.h"
#include "ParticleConstraintRegression.h"
#include "ParticleSharedBodyRegression.h"
#include "ParticleBroadPhaseRegression.h"
#include "ParticleSceneMaterialRegression.h"
#include "VolumeSceneMaterials.h"
#include "VolumeCookedRegression.h"
#include "VolumePartnerRegression.h"
#include "VolumeSignedField.h"
#include "SDFTextureRegression.h"
#include "ParticleDiffuseRegression.h"
#include "ParticleActorRegression.h"

struct FluidChecks
{
    struct Metric
    {
        U checked=0,different=0,above=0;
        float maxAbs=0,maxScaled=0;
    };
    Metric derived,normals,divergence,voidFraction,constraints,raw,jacobi,accumulator,impulses;
    U adjusted=0,sticky=0;
    bool compare(Case& c,Case& ref,std::istream& input)
    {
        if(c.diffuse()) return c.fluid==ref.fluid;
        const U n=c.n,first=4+4*groups;
        std::vector<U> corrected(2*n);
        if(!input.read(reinterpret_cast<char*>(ref.fluid.data()),4*ref.fluid.size()) ||
           !input.read(reinterpret_cast<char*>(corrected.data()),8*n)) return false;
        const auto compareValue=[](Metric& metric,U actual,U expected)
        {
            ++metric.checked;
            if(actual==expected) return;
            ++metric.different;
            float a,b;
            std::memcpy(&a,&actual,4);
            std::memcpy(&b,&expected,4);
            const float diff=std::fabs(a-b),scaled=diff/std::max(1.f,std::fabs(b));
            if(!std::isfinite(scaled) || scaled>8*FLT_EPSILON) ++metric.above;
            metric.maxAbs=std::max(metric.maxAbs,diff);
            metric.maxScaled=std::max(metric.maxScaled,scaled);
        };
        if(!input.read(reinterpret_cast<char*>(ref.solved.data()),4*ref.solved.size())) return false;
        for(U i=0;i<c.solved.size();++i)
        {
            Metric& metric=i<4*n?jacobi:i<8*n?accumulator:impulses;
            compareValue(metric,c.solved[i],ref.solved[i]);
            if(c.solved[i]!=ref.solved[i] && metric.different<=3)
                std::printf("Solve n=%u mode=%u i=%u got %08x expected %08x\n",n,c.mode,i,c.solved[i],ref.solved[i]);
        }
        for(U i=0;i<c.fluid.size();++i)
        {
            const U value=c.fluid[i],expected=ref.fluid[i];
            if(i<4 || i>=first+7*n || expected==0xbaadf00du)
            {
                if(i>=first+8*n && i<c.fluid.size()-4) continue;
                if(value!=expected)
                {
                    std::printf("Fluid guard n=%u mode=%u offset=%u got %08x expected %08x\n",n,c.mode,i,value,expected);
                    return false;
                }
                ++sticky;
            }
            else if(i<first) compareValue(derived,value,expected);
            else if(i<first+4*n) compareValue(normals,value,expected);
            else if(i<first+6*n)
            {
                const U target=corrected[i-first-4*n];
                if(i&1) compareValue(voidFraction,value,expected);
                else
                {
                    adjusted+=target!=expected;
                    compareValue(raw,value,expected);
                    compareValue(divergence,value,target);
                }
            }
            else compareValue(constraints,value,expected);
        }
        return true;
    }
    bool report()
    {
        auto print=[](const char* name,const Metric& m)
        {
            std::printf("Particle %s: %u/%u differ, max %.9g scaled %.9g above %u\n",name,m.different,m.checked,m.maxAbs,m.maxScaled,m.above);
        };
        print("Jacobi",jacobi);
        print("accumulator",accumulator);
        print("impulses",impulses);
        print("materials",derived);
        print("normals",normals);
        print("density",constraints);
        print("raw divergence",raw);
        print("corrected divergence",divergence);
        print("void fraction",voidFraction);
        std::printf("CUDA divergence correction changes %u slots, %u protected words\n",adjusted,sticky);
        return !jacobi.different && !accumulator.different && !impulses.different && adjusted && sticky && raw.different==adjusted && derived.checked && normals.checked &&
               constraints.checked && divergence.checked && voidFraction.checked &&
               !derived.different && !normals.different && !constraints.different &&
               !divergence.different && !voidFraction.different;
    }
};

struct Batch
{
    vk::ParticlePredict& pass;
    vk::ParticleDensity& density;
    vk::Buffer host[8],gpu[6];
    Batch(vk::ParticlePredict& p,vk::ParticleDensity& d):pass(p),density(d) {}
    ~Batch()
    {
        for(auto& b:gpu) b.destroy(pass.device);
        for(auto& b:host) b.destroy(pass.device);
    }
    enum Mode { Single,Repeat,Frame };
    bool execute(Case& c,Mode mode=Single)
    {
        using G=vk::ParticleGrid;
        const U flags=c.diffuse() ? G::eDIFFUSE|(c.mode==4?0u:U(G::eDIFFUSE_CONTACTS)) : c.mode;
        G g={c.n,groups,materials,stride,c.x(),c.y(),c.z(),flags,c.gravity.x,c.gravity.y,c.gravity.z,c.dt,c.cell};
        const size_t bytes[]={16*c.state.size(),4*c.meta.size(),4*c.aux.size(),4*c.sorted.size(),4*c.neighbors.size(),4*c.fluid.size()};
        void* streams[]={c.state.data(),c.meta.data(),c.aux.data(),c.sorted.data(),c.neighbors.data(),c.fluid.data()};
        ParticleUsers users(pass.ctx);
        if(!pass.begin()) return false;
        for(U i=0;i<6;++i)
        {
            if(!host[i].create(pass.ctx,bytes[i],true,false,true) || !gpu[i].create(pass.ctx,bytes[i],false)) return false;
            std::memcpy(host[i].mapped,streams[i],bytes[i]);
            if(mode==Frame)
            {
                if(i==0) std::memset(host[i].mapped,0xee,32*c.n);
                if(i==1)
                {
                    std::memset(host[i].mapped,0xdd,4*(1+c.n));
                    if(c.hasRest()) std::memset(static_cast<U*>(host[i].mapped)+c.restBase(),0xcc,16*c.n);
                }
            }
            const VkBufferCopy copy={0,0,bytes[i]};
            vkCmdCopyBuffer(pass.cmd,host[i].handle,gpu[i].handle,1,&copy);
        }
        if(mode==Frame && !users.frame(pass.cmd,c,g,gpu)) return false;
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
        g.y=0;
        if(record()) return false;
        g.y=PX_MAX_U32;
        if(record()) return false;
        g.y=63;
        // The SDK accepts a non-power-of-two axis. Require sufficient
        // cell storage and run the accepted case in its own submission.
        const bool fits=sortedBytes>=4ull*(20ull*c.n+2ull*g.x*g.y*g.z);
        U alternateStatus=0;
        if(!fits)
        {
            if(record()) return false;
        }
        else if(mode==Single)
        {
            if(!record()) return false;
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            const VkBufferCopy status={0,0,4};
            vkCmdCopyBuffer(pass.cmd,gpu[2].handle,host[2].handle,1,&status);
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            if(!pass.finish() || !pass.begin()) return false;
            std::memcpy(&alternateStatus,host[2].mapped,4);
            std::memcpy(host[2].mapped,c.aux.data(),4);
            // Restore all inputs before starting the original CUDA trace.
            for(U i=0;i<6;++i)
            {
                const VkBufferCopy copy={0,0,bytes[i]};
                vkCmdCopyBuffer(pass.cmd,host[i].handle,gpu[i].handle,1,&copy);
            }
        }
        g.y=c.y();
        if(!record()) return false;
        if(!c.diffuse())
        {
            const vk::ParticleFluid settings={c.radius(),c.restOffset(),c.restDensity(),c.surfaceScale(),
                c.spiky1(),c.spiky2(),c.lambda(),c.boundary(),c.potentials() && c.enableDiffuse(),c.disabled()};
            auto simulate=[&](const vk::Buffer& dest) {
                return density.record(pass.cmd,g,settings,gpu[3],gpu[1],gpu[2],job,dest);
            };
            if(simulate(gpu[4])) return false;
            const auto fullSize=gpu[5].size;
            gpu[5].size=4*(4+8*groups+15*c.n)-4;
            if(simulate(gpu[5])) return false;
            gpu[5].size=fullSize;
            // Preserve the pre-solve values for separate CUDA comparisons.
            VkMemoryBarrier copyBarrier={};
            copyBarrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            copyBarrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            copyBarrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&copyBarrier,0,nullptr,0,nullptr);
            for(U j=0;j<2;++j)
            {
                const U src=j*4;
                if(!host[6+j].create(pass.ctx,bytes[src],true,false,true)) return false;
                const VkBufferCopy copy={0,0,bytes[src]};
                vkCmdCopyBuffer(pass.cmd,gpu[src].handle,host[6+j].handle,1,&copy);
            }
            vk::ParticleIteration it={c.step(),c.coefficient(),c.relaxation()};
            if(mode!=Single)
            {
                it.updates=c.iterations();
                it.skipPosition=mode==Repeat && c.skipPosition();
            }
            const vk::ParticleMotion motion={c.step(),c.maxVelocity(),c.mixing(),c.epsilon(),c.locks(),c.steps()};
            auto solve=[&](const vk::Buffer& state) {
                return density.solve(pass.cmd,g,settings,it,gpu[3],gpu[1],gpu[2],job,gpu[5],state,mode==Frame?&motion:nullptr);
            };
            gpu[5].size=4*c.workspace()-4;
            if(solve(gpu[0])) return false;
            gpu[5].size=fullSize;
            if(solve(gpu[3]) || !solve(gpu[0])) return false;
            if(mode==Frame) users.transfer.publish();
        }
        VkMemoryBarrier b={};
        b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        for(U i=0;i<6;++i)
        {
            const VkBufferCopy copy={0,0,bytes[i]};
            vkCmdCopyBuffer(pass.cmd,gpu[i].handle,host[i].handle,1,&copy);
        }
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                             0,1,&b,0,nullptr,0,nullptr);
        if(!pass.finish() || std::memcmp(c.meta.data(),host[1].mapped,bytes[1])) return false;
        if(fits && mode==Single && std::memcmp(&alternateStatus,host[2].mapped,4)) return false;
        for(U i=0;i<6;++i) std::memcpy(streams[i],host[i].mapped,bytes[i]);
        if(!c.diffuse())
        {
            const U capacity=c.n,forceWords=2*capacity*c.limit();
            const auto* before=static_cast<const U*>(host[7].mapped);
            if((mode!=Frame && std::memcmp(c.state.data(),host[6].mapped,48*capacity)) ||
               std::memcmp(c.state.data()+4*capacity,static_cast<const V*>(host[6].mapped)+4*capacity,16) ||
               !std::equal(c.neighbors.begin()+forceWords,c.neighbors.end(),before+forceWords)) return false;
            if(mode==Frame) return users.published(c);
            if(mode==Repeat)
            {
                if(c.fluid[0] || c.aux[0]) return false;
                std::copy_n(c.sorted.data(),16*capacity,c.updated.data());
                std::memcpy(c.updated.data()+16*capacity,c.state.data()+3*capacity,16*capacity);
                std::copy_n(c.neighbors.data(),forceWords,c.updated.data()+20*capacity);
                return true;
            }
            if(c.aux[0] || c.disabled())
            {
                if(std::memcmp(c.state.data(),host[6].mapped,bytes[0]) ||
                   std::memcmp(c.neighbors.data(),before,bytes[4])) return false;
            }
            else std::copy_n(c.fluid.data()+4+4*groups+8*capacity,4*capacity,c.solved.data());
            std::memcpy(c.solved.data()+4*capacity,c.state.data()+3*capacity,16*capacity);
            std::copy_n(c.neighbors.data(),forceWords,c.solved.data()+8*capacity);
            std::memcpy(c.state.data(),host[6].mapped,bytes[0]);
            std::memcpy(c.neighbors.data(),before,bytes[4]);
        }
        return true;
    }
};

#include "ParticleParameterRegression.h"
#include "ParticleStressRegression.h"
#include "ParticleBindingRegression.h"
#include "ParticleSimulationRegression.h"

bool test(vk::Context& ctx,std::ifstream& input,const char* reference)
{
    vk::ParticlePredict probe(ctx);
    if(!probe.init() || !PrimitiveChecks(probe).run(reference)) { std::puts("Particle primitives failed"); return false; }
    if(!ConstraintChecks(probe).run(reference)) { std::puts("Particle constraints failed"); return false; }
    if(!SharedBodyChecks(probe).run()) return false;
    if(!ParticleActors(ctx).run()) return false;
    if(!ParticleSceneMaterials(ctx).run()) { std::puts("Particle scene materials failed"); return false; }
    if(!ParticlePairs(ctx).run()) { std::puts("Particle broad phase failed"); return false; }
    if(!checkParticleParameters() || !stressParticles(ctx,PxGetPhysics())) return false;
    vk::ParticlePredict pass(ctx);
    vk::ParticleDensity density(ctx);
    FluidChecks fluid;
    FrameChecks frames(ctx);
    if(!pass.init()) return false;
    if(!density.init() || !FluidFixture(density).run()) return false;
    U byMode[7][2]={};
    U entries=0,full=0,over32=0,neighborErrors=0;
    U iterations=0,updated=0,changed=0,positionChanges=0,friction=0;
    U frameWords=0,frameErrors=0;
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
        Batch batch(pass,density);
        if(!batch.execute(c) || !fluid.compare(c,ref,input)) return false;
        if(c.iterations())
        {
            if(!input.read(reinterpret_cast<char*>(ref.updated.data()),4*ref.updated.size())) return false;
            Case repeated(n,m);
            Batch again(pass,density);
            if(!again.execute(repeated,Batch::Repeat)) return false;
            iterations+=c.iterations();
            updated+=U(c.updated.size());
            const U start=4+4*groups+4*n;
            if(!std::equal(c.fluid.begin()+start,c.fluid.begin()+start+2*n,repeated.fluid.begin()+start) ||
               !std::equal(c.sorted.begin()+16*n,c.sorted.end(),repeated.sorted.begin()+16*n)) return false;
            for(U i=0;i<repeated.updated.size();++i)
            {
                if(i<4*n && repeated.updated[i]!=c.sorted[i])
                {
                    if(c.skipPosition() || i%4==3) return false;
                    ++positionChanges;
                }
                if(i>=16*n && i<20*n && repeated.updated[i]) return false;
                if(repeated.updated[i]!=ref.updated[i] && changed++<6)
                    std::printf("Iteration n=%u m=%u i=%u %08x vs %08x\n",n,m,i,repeated.updated[i],ref.updated[i]);
            }
        }
        if(c.iterations())
        {
            Case integrated(n,m);
            Batch chain(pass,density);
            if(!chain.execute(integrated,Batch::Frame) || integrated.aux[0] || integrated.fluid[0]) return false;
            if(!ResidentChecks(ctx).run(pass,density,integrated))
            {
                std::printf("Resident chain failed n=%u mode=%u\n",n,m);
                return false;
            }
            std::vector<U> curl(4*n);
            if(!input.read(reinterpret_cast<char*>(curl.data()),16*n)) return false;
            for(U i=0;i<4*n;++i)
            {
                const U actualCurl=integrated.fluid[4+4*groups+8*n+i];
                if(actualCurl!=curl[i] && frameErrors++<6)
                    std::printf("Particle chain curl n=%u m=%u i=%u %08x vs %08x\n",n,m,i,actualCurl,curl[i]);
            }
            frameWords+=4*n;
            const U count=32*n+2*n*c.limit();
            std::vector<U> expected(count),actual(count);
            if(!input.read(reinterpret_cast<char*>(expected.data()),4*count)) return false;
            std::copy_n(integrated.sorted.data(),16*n,actual.data());
            std::memcpy(actual.data()+16*n,integrated.state.data(),64*n);
            std::copy_n(integrated.neighbors.data(),2*n*c.limit(),actual.data()+32*n);
            frameWords+=count;
            for(U i=0;i<count;++i)
                if(actual[i]!=expected[i] && frameErrors++<6)
                    std::printf("Particle chain n=%u m=%u i=%u %08x vs %08x\n",n,m,i,actual[i],expected[i]);
        }
        if(!frames.run(c,input,density)) return false;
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
                friction+=c.solved[8*n+2*slot+1]!=0;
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
    std::printf("Particle iterations: %u, %u/%u differ, %u position changes, %u friction impulses\n",
                iterations,changed,updated,positionChanges,friction);
    std::puts("Particle SDK: 3 mixed-buffer systems, exact scatter, pending flags, retry, resize and detach passed");
    std::puts("Particle residency: 12 multi-frame systems, cancellation, GPU rejection, recovery and empty layout passed");
    const bool fluidOK=fluid.report();
    if(!TransferChecks(ctx).run(pass,input)) { std::puts("Particle transfers failed"); return false; }
    if(!BoundsChecks(pass).run(input)) { std::puts("Particle bounds failed"); return false; }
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
        ref.fluid[0]=ref.fluid[1]=ref.fluid[2]=error;
        Batch batch(pass,density);
        if(!batch.execute(c)) return false;
        if(c.fluid!=ref.fluid) { std::printf("Fluid upstream failure %u got %u %u\n",error,c.fluid[0],c.fluid[1]); return false; }
        if(c.aux!=ref.aux || c.sorted!=ref.sorted || c.neighbors!=ref.neighbors || std::memcmp(c.state.data(),ref.state.data(),16*c.state.size())) return false;
    }
    for(U mode:{0u,1u,2u,3u})
    {
        Case c(128,mode);
        c.meta[1]=groups;
        const Case pristine=c;
        if(!Batch(pass,density).execute(c,Batch::Frame) || c.aux[0]!=4 || c.fluid[0]!=4 ||
           c.sorted!=pristine.sorted || c.neighbors!=pristine.neighbors ||
           std::memcmp(c.state.data(),pristine.state.data(),16*c.state.size())) return false;
    }
    std::puts("Particle validation: 9 rejected batches and 4 frame failures, previous state and work retained");
    std::printf("Particle chain: %u/%u differ\n",frameErrors,frameWords);
    return frames.report() && frameWords && !frameErrors && iterations && !changed && positionChanges && friction && fluidOK && full && over32 && !neighborErrors && !gridMismatch && !differ && !above && !gridErrors;
}
}

bool particlePublicScenes(PxPhysics&,PxVulkanContext&,const char*);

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
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    PxU32 trajectoryDifferences=0;
    const bool ok=physics && surfaceSharedRigidCapacity(*physics,*ctx,errors) &&
                  surfaceTerrainPairs(*physics,*ctx,errors) &&
                  volumeTexture::FilterPass(static_cast<vk::Context&>(*ctx)).compare(argv[1]) &&
                  VolumeImpulseChecks(static_cast<vk::Context&>(*ctx)).check() &&
                  surfaceMembrane(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  surfaceTopology(*physics,static_cast<vk::Context&>(*ctx)) &&
                  surfaceScenes(*physics,*ctx,argv[1]) &&
                  surfacePairScenes(*physics,*ctx,argv[1],0,trajectoryDifferences) &&
                  surfacePairScenes(*physics,*ctx,argv[1],1,trajectoryDifferences) &&
                  surfacePairScenes(*physics,*ctx,argv[1],2,trajectoryDifferences) &&
                  surfacePairScenes(*physics,*ctx,argv[1],3,trajectoryDifferences) &&
                  surfacePairScenes(*physics,*ctx,argv[1],4,trajectoryDifferences) &&
                  surfaceFilterScope(*physics,*ctx,argv[1]) &&
                  surfacePinScenes(*physics,*ctx,argv[1],0,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],1,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],2,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],3,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],4,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],5,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],6,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],7,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],8,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],9,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],10,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],11,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],12,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],13,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],14,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],15,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],16,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],17,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],18,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],19,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],20,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],21,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],22,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],23,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],24,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],25,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],26,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],27,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],28,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],29,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],30,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],31,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],32,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],33,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],34,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],35,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],36,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],37,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],38,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],39,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],40,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],41,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],42,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],43,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],44,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],45,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],46,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],47,trajectoryDifferences) &&
                  surfacePinScenes(*physics,*ctx,argv[1],48,trajectoryDifferences) &&
                  femRigidGroups(*physics,*ctx,errors) &&
                  surfaceRigidRollback(*physics,*ctx,errors,3) &&
                  surfaceRigidRollback(*physics,*ctx,errors,15) &&
                  surfaceRigidRollback(*physics,*ctx,errors,22) &&
                  surfaceRigidRollback(*physics,*ctx,errors,24) &&
                  surfaceRigidRollback(*physics,*ctx,errors,32) &&
                  surfaceRigidRollback(*physics,*ctx,errors,34) &&
                  surfaceGroundReflections(*physics,*ctx) &&

                  surfaceSelfScenes(*physics,*ctx,argv[1],trajectoryDifferences,0) &&
                  surfaceSelfRepeat(*physics,*ctx,argv[1],trajectoryDifferences,1) &&
                  surfaceSelfRepeat(*physics,*ctx,argv[1],trajectoryDifferences,3) &&
                  surfaceSelfScenes(*physics,*ctx,argv[1],trajectoryDifferences,5) &&
                  surfaceShell(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  surfaceMotion(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  surfaceContact(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  surfaceDamping(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeMotion(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeElastic(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeSelf(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeTree(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeStress(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumeVoxel(static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1]) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Plane) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Sphere) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Mixed) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Filtered) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Capsule) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Box) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Hull) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::HullPair) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Interior) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Sdf) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Kinematic) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Dynamic) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Compound) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::AnchorPair) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Moving) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Anchor,&trajectoryDifferences) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::DriverFilter,&trajectoryDifferences) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::SdfPair,&trajectoryDifferences) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Mesh,&trajectoryDifferences) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::Field,&trajectoryDifferences) &&
                  volumePartners(*physics,static_cast<vk::Context&>(*ctx),argv[1],VolumePartner::TetPair,&trajectoryDifferences) &&
                  tetPairLifetime(*physics,static_cast<vk::Context&>(*ctx),errors) &&
                  volumeGuard(*physics,static_cast<vk::Context&>(*ctx),errors) &&
                  signedVolumeField(*physics,static_cast<vk::Context&>(*ctx)) &&
                  volumeCooked(*physics,static_cast<vk::Context&>(*ctx),argv[1]) &&
                  particlePublicScenes(*physics,*ctx,argv[1]) && test(static_cast<vk::Context&>(*ctx),input,argv[1]);
    if(physics) physics->release();
    ctx->release();
    foundation->release();
    if(!ok || errors.failed) return 6;
    return trajectoryDifferences?7:0;
}
