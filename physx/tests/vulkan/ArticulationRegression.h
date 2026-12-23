// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationInertia.h"
#include "TgsBodies.h"
#include "TgsJointData.h"
#include "PxConstraintDesc.h"
#include "ArticulationCases.h"
#include "ArticulationContactCases.h"
#include <algorithm>
#include <istream>
#include <cstdio>
#include <cstring>
#include <limits>

namespace regression { namespace articulation {
struct DeviceBatch
{
    physx::vk::ArticulationInertia& pass;
    physx::vk::Buffer ranges,links,dofs,scratch,queries,joints,banks;
    VkQueryPool timestamps=VK_NULL_HANDLE;
    explicit DeviceBatch(physx::vk::ArticulationInertia& owner):pass(owner){}
    ~DeviceBatch()
    {
        if(timestamps) vkDestroyQueryPool(pass.device,timestamps,nullptr);
        ranges.destroy(pass.device);
        links.destroy(pass.device);
        dofs.destroy(pass.device);
        scratch.destroy(pass.device);
        queries.destroy(pass.device);
        joints.destroy(pass.device);
        banks.destroy(pass.device);
    }
    bool matches(const Batch& b) const
    {
        return !(std::memcmp(joints.mapped,b.frames.data(),b.frames.size()*sizeof(Frame)) ||
           (!b.controls.empty() && std::memcmp(static_cast<const Frame*>(joints.mapped)+b.frames.size(),
                                              b.controls.data(),b.controls.size()*sizeof(Control))) ||
           std::memcmp(queries.mapped,b.requests.data(),size_t(queries.size)) ||
           std::memcmp(links.mapped,b.links.data(),size_t(links.size)) ||
           std::memcmp(ranges.mapped,b.trees.data(),size_t(ranges.size)) ||
           (!b.dofs.empty() && std::memcmp(dofs.mapped,b.dofs.data(),size_t(dofs.size))));
    }
    void resetBanks(const Batch& b)
    {
        std::memset(banks.mapped,0xff,size_t(banks.size));
        auto* dest=static_cast<unsigned char*>(banks.mapped)+(b.secondBank?size_t(banks.size)/2:0);
        std::memcpy(dest,b.sleep.data(),b.sleep.size()*sizeof(TreeSleep));
        std::memcpy(dest+b.sleep.size()*sizeof(TreeSleep),b.initial.data(),b.initial.size()*sizeof(PublishedLink));
    }
    bool init(const Batch& b)
    {
        if(!ranges.create(pass.ctx,b.trees.size()*sizeof(Tree),true) ||
           !links.create(pass.ctx,b.links.size()*sizeof(Link),true) ||
           !dofs.create(pass.ctx,(b.dofs.empty()?1:b.dofs.size())*sizeof(Dof),true) ||
           !joints.create(pass.ctx,b.frames.size()*sizeof(Frame)+b.controls.size()*sizeof(Control),true) ||
           !queries.create(pass.ctx,b.requests.size()*sizeof(SelfImpulse),true) ||
           !scratch.create(pass.ctx,pass.bytes(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                                              b.local,uint32_t(b.requests.size()),b.pathCells,true,true,b.integrate || b.finalize),true)) return false;
        if(b.finalize)
        {
            if(!banks.create(pass.ctx,pass.stateBytes(uint32_t(b.trees.size()),uint32_t(b.links.size())),true)) return false;
            resetBanks(b);
        }
        std::memcpy(joints.mapped,b.frames.data(),b.frames.size()*sizeof(Frame));
        if(!b.controls.empty()) std::memcpy(static_cast<Frame*>(joints.mapped)+b.frames.size(),b.controls.data(),b.controls.size()*sizeof(Control));
        std::memcpy(queries.mapped,b.requests.data(),size_t(queries.size));
        std::memcpy(ranges.mapped,b.trees.data(),size_t(ranges.size));
        std::memcpy(links.mapped,b.links.data(),size_t(links.size));
        if(!b.dofs.empty()) std::memcpy(dofs.mapped,b.dofs.data(),size_t(dofs.size));
        return true;
    }
    bool bind(const Batch& b,const physx::vk::Buffer& output,bool integrate=false,const physx::vk::Buffer* state=nullptr)
    {
        physx::vk::ArticulationInertia::JointSetup setup={joints,b.stepDt,b.tgs,true,integrate,state};
        return pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                            b.gravityDt,b.substeps,b.local,ranges,links,dofs,output,
                            &queries,uint32_t(b.requests.size()),b.pathCells,&setup);
    }
    bool dispatch(uint32_t expected)
    {
        if(!pass.begin()) return false;
        pass.record(pass.cmd);
        if(!pass.finish()) return false;
        uint32_t status=*static_cast<const uint32_t*>(scratch.mapped);
        if(status!=expected) std::fprintf(stderr,"Inertia status %u expected %u\n",status,expected);
        return status==expected;
    }
    template<typename Check> bool solverSequence(const Batch& b,bool integrate,Check check,bool finalize=false,unsigned frame=0)
    {
        if(!frame) pass.record(pass.cmd);
        else if(!pass.recordNextFrame(pass.cmd)) return false;
        bool saved=false;
        for(const auto& it:b.iterations)
        {
            if(!b.tgs && it.velocity && !saved)
            {
                if(!pass.recordSaveVelocity(pass.cmd) ||
                   (!finalize && (!pass.recordOutputVelocity(pass.cmd) || !check("save",true,false)))) return false;
                saved=true;
            }
            if(b.substeps && !it.velocity && it.order!=AfterContacts &&
               (!pass.recordSubstepForces(pass.cmd) || !check("force",false,false))) return false;
            if(!pass.recordIteration(pass.cmd,it) || !check("iteration",false,false)) return false;
            if(b.tgs && !it.velocity && it.order!=BeforeContacts &&
               ((integrate && !pass.recordStep(pass.cmd)) ||
                (!finalize && (!pass.recordOutputVelocity(pass.cmd) || !check("velocity",true,false))))) return false;
        }
        if(finalize && (!pass.recordFinalize(pass.cmd) || !pass.recordPublish(pass.cmd,b.secondBank!=bool(frame&1),b.disableSleep))) return false;
        return pass.recordOutputVelocity(pass.cmd) && check("final",true,true);
    }
    bool resident(const Batch& b,const DeviceBatch& staging,const std::vector<unsigned char>& prior,
                  bool sequence=false,bool integrate=false,bool finalize=false)
    {
        using physx::vk::Buffer;
        if(!ranges.create(pass.ctx,staging.ranges.size,false) || !links.create(pass.ctx,staging.links.size,false) ||
           !joints.create(pass.ctx,staging.joints.size,false) ||
           !queries.create(pass.ctx,staging.queries.size,false) ||
           !dofs.create(pass.ctx,staging.dofs.size,false) || !scratch.create(pass.ctx,staging.scratch.size,false) ||
           (finalize && !banks.create(pass.ctx,staging.banks.size,false)) ||
           !bind(b,scratch,integrate,finalize?&banks:nullptr)) return false;
        uint32_t count=0;
        vkGetPhysicalDeviceQueueFamilyProperties(pass.ctx.physical,&count,nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(pass.ctx.physical,&count,families.data());
        if(pass.ctx.family>=count) return false;
        const uint32_t bits=sequence && !finalize?0:families[pass.ctx.family].timestampValidBits;
        if(bits)
        {
            VkQueryPoolCreateInfo ci={};
            ci.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            ci.queryType=VK_QUERY_TYPE_TIMESTAMP;
            ci.queryCount=2;
            if(vkCreateQueryPool(pass.device,&ci,nullptr,&timestamps)!=VK_SUCCESS) return false;
        }
        if(!pass.begin()) return false;
        auto copy=[&](const Buffer& from,const Buffer& into)
        {
            VkBufferCopy region={0,0,from.size};
            vkCmdCopyBuffer(pass.cmd,from.handle,into.handle,1,&region);
        };
        copy(staging.ranges,ranges);
        copy(staging.links,links);
        copy(staging.dofs,dofs);
        copy(staging.queries,queries);
        copy(staging.joints,joints);
        if(finalize) copy(staging.banks,banks);
        auto download=[&]()
        {
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
            copy(scratch,staging.scratch);
            if(finalize) copy(banks,staging.banks);
        };
        if(sequence)
        {
            if(bits)
            {
                vkCmdResetQueryPool(pass.cmd,timestamps,0,2);
                vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,0);
            }
            for(unsigned frame=0;frame<(finalize?frameCount:1u);++frame)
                if(!solverSequence(b,integrate,[](const char*,bool,bool){return true;},finalize,frame)) return false;
            if(bits) vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
            download();
            return pass.finish() && !std::memcmp(prior.data(),staging.scratch.mapped,prior.size()) &&
                   reportTime(b,bits,frameCount,true);
        }
        if(bits) vkCmdResetQueryPool(pass.cmd,timestamps,0,2);
        auto solve=[&]()
        {
            pass.record(pass.cmd);
            for(const auto& it:b.iterations) if(!pass.recordIteration(pass.cmd,it)) return false;
            return true;
        };
        if(!solve()) return false;
        // One warm-up, then consecutive reuse with no intermediate host wait or copy.
        constexpr uint32_t rounds=8;
        if(bits) vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,0);
        for(uint32_t i=0;i<rounds;++i) if(!solve()) return false;
        if(bits) vkCmdWriteTimestamp(pass.cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,timestamps,1);
        download();
        if(!pass.finish() || std::memcmp(prior.data(),staging.scratch.mapped,prior.size())) return false;
        // Keep the timed sweeps comparable. Test all exports back to back
        // on their resident result, without reuploading any solver state.
        if(!pass.begin()) return false;
        for(unsigned read=0;read<b.velocityReads;++read)
        {
            if(read==2 && !pass.recordIteration(pass.cmd,b.iterations.back())) return false;
            if(!pass.recordOutputVelocity(pass.cmd)) return false;
        }
        download();
        if(!pass.finish() || *static_cast<const uint32_t*>(staging.scratch.mapped)) return false;
        return reportTime(b,bits,rounds,false);
    }
    bool reportTime(const Batch& b,uint32_t bits,unsigned rounds,bool timeline) const
    {
        if(bits)
        {
            uint64_t stamps[2]={};
            if(vkGetQueryPoolResults(pass.device,timestamps,0,2,sizeof(stamps),stamps,sizeof(uint64_t),
                                     VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS) return false;
            const uint64_t elapsed=(stamps[1]-stamps[0]) & (UINT64_MAX>>(64-bits));
            std::printf("Articulation %s: %zu trees, %zu links, %zu axes, %u repeats, mean %.3f us\n",
                        timeline?(b.tgs?"timeline TGS":"timeline PGS"):"device local",
                        b.trees.size(),b.links.size(),b.dofs.size(),rounds,
                        double(elapsed)*pass.ctx.properties.limits.timestampPeriod/(1000.0*rounds));
        }
        return true;
    }
    bool withoutPairs(const Batch& b)
    {
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const size_t offset=size_t(pass.bytes(nt,nl,nd,b.local));
        const auto* raw=static_cast<const unsigned char*>(scratch.mapped);
        const auto* start=raw+offset+sizeof(SelfDelta)*b.requests.size();
        std::vector<unsigned char> reference(start,start+sizeof(JointRow)*nd);
        auto check=[&](const physx::vk::Buffer& input,float step,bool tgs)
        {
            physx::vk::ArticulationInertia::JointSetup setup={input,step,tgs};
            return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,ranges,links,dofs,scratch,nullptr,0,0,&setup);
        };
        auto truncated=joints;
        --truncated.size;
        if(check(truncated,b.stepDt,b.tgs) || check(scratch,b.stepDt,b.tgs) || check(joints,0,true) ||
           check(joints,b.gravityDt.w/2,false) || check(joints,std::numeric_limits<float>::quiet_NaN(),true) ||
           !check(joints,b.stepDt,b.tgs)) return false;
        std::memset(scratch.mapped,0xff,size_t(scratch.size));
        if(pass.recordSubstepForces(pass.cmd) || pass.recordSaveVelocity(pass.cmd) || pass.recordOutputVelocity(pass.cmd)) return false;
        return dispatch(0) && !std::memcmp(raw+offset,reference.data(),reference.size()) &&
               bind(b,scratch) && dispatch(0);
    }
    bool mimicGuards(const Batch& b)
    {
        // Keep the existing pair stack live and address a distant ancestor
        // on a 128-link chain. Both tables have their exact required sizes.
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const uint32_t np=uint32_t(b.requests.size()),tree=9;
        const auto& t=b.trees[tree];
        const uint32_t a=t.first+1,z=t.first+t.count-1;
        if(t.count!=128 || !b.links[a].dofs || !b.links[z].dofs) return false;
        DeviceBatch extra(pass);
        if(!extra.joints.create(pass.ctx,pass.inputBytes(nt,nl,nd,1),true) ||
           !extra.scratch.create(pass.ctx,pass.bytes(nt,nl,nd,true,np,b.pathCells,true,true,true,1),true)) return false;
        std::memcpy(extra.joints.mapped,joints.mapped,size_t(joints.size));
        auto* table=reinterpret_cast<MimicRange*>(static_cast<unsigned char*>(extra.joints.mapped)+joints.size);
        for(uint32_t i=0;i<nt;++i) table[i]={uint32_t(i>tree),uint32_t(i==tree),0,0};
        auto& m=*reinterpret_cast<Mimic*>(table+nt);
        const Mimic valid={a,b.controls[b.links[a].dof].axis,z,b.controls[b.links[z].dof].axis,{-1,.25f,7,.5f}};
        m=valid;
        auto prepare=[&](const physx::vk::Buffer& input,const physx::vk::Buffer& output,bool integrate)
        {
            physx::vk::ArticulationInertia::JointSetup setup={input,b.stepDt,b.tgs,true,integrate,nullptr,1};
            return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,true,ranges,links,dofs,output,
                                &queries,np,b.pathCells,&setup);
        };
        auto shortInput=extra.joints,shortOutput=extra.scratch;
        --shortInput.size;
        --shortOutput.size;
        if(prepare(shortInput,extra.scratch,true) || prepare(extra.joints,shortOutput,true) ||
           prepare(extra.joints,extra.scratch,false) || !prepare(extra.joints,extra.scratch,true) ||
           !extra.dispatch(0)) return false;
        auto* end=static_cast<const unsigned char*>(extra.scratch.mapped)+extra.scratch.size;
        const auto* response=reinterpret_cast<const Vec*>(end)-1;
        if(!(response->z>0) || !std::isfinite(response->z)) return false;
        table[tree+1].first=0; // overlapping output ranges
        if(!extra.dispatch(BadMimic)) return false;
        table[tree+1].first=1;
        m.linkB=z+1; // other tree
        if(!extra.dispatch(BadMimic)) return false;
        m.linkB=t.first; // root
        if(!extra.dispatch(BadMimic)) return false;
        m.linkB=a;
        m.axisB=m.axisA;
        if(!extra.dispatch(BadMimic)) return false;
        m=valid;
        m.axisB=m.axisB>=3?0u:3u; // locked axis
        if(!extra.dispatch(BadMimic)) return false;
        m=valid;
        m.parameters.w=std::numeric_limits<float>::quiet_NaN();
        if(!extra.dispatch(BadMimic)) return false;
        m=valid;
        if(!extra.dispatch(0) || !pass.begin() ||
           !pass.recordIteration(pass.cmd,{0,.8f,Combined,false}) || !pass.recordStep(pass.cmd) ||
           !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
        std::puts("Mimic joint ranges, DOFs, 128-link traversal and recovery passed");
        return bind(b,scratch) && dispatch(0);
    }
    bool tendonGuards(const Batch& b)
    {
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const uint32_t np=uint32_t(b.requests.size()),tree=9,n=64;
        const auto& t=b.trees[tree];
        if(t.count!=128) return false;
        DeviceBatch extra(pass);
        if(!extra.joints.create(pass.ctx,pass.inputBytes(nt,nl,nd,0,1,n),true) ||
           !extra.scratch.create(pass.ctx,pass.bytes(nt,nl,nd,true,np,b.pathCells,true,true,true,0,n),true)) return false;
        std::memcpy(extra.joints.mapped,joints.mapped,size_t(joints.size));
        auto* table=reinterpret_cast<TendonRange*>(static_cast<unsigned char*>(extra.joints.mapped)+joints.size);
        for(uint32_t i=0;i<nt;++i) table[i]={uint32_t(i>tree),uint32_t(i==tree),i>tree?n:0,i==tree?n:0};
        auto* spring=reinterpret_cast<Tendon*>(table+nt);
        *spring={0,n,0,0,{12,2,8,.125f}};
        auto* v=reinterpret_cast<Attachment*>(spring+1);
        // Mask bits 31, 32 and 63 plus a 127-edge response path.
        for(uint32_t i=0;i<n;++i)
        {
            const uint64_t children=i==n-1?0:uint64_t(1)<<(i+1);
            v[i]={t.first+(i==n-1?127:2*i),i-1,uint32_t(children),uint32_t(children>>32),
                  {.125f,.25f,0,1},{1,.5f,1.5f,0}};
        }
        auto prepare=[&](const physx::vk::Buffer& input,const physx::vk::Buffer& output,bool integrate)
        {
            physx::vk::ArticulationInertia::JointSetup setup={input,b.stepDt,b.tgs,true,integrate,nullptr,0,1,n};
            return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,true,ranges,links,dofs,output,
                                &queries,np,b.pathCells,&setup);
        };
        auto shortInput=extra.joints,shortOutput=extra.scratch;
        --shortInput.size;
        --shortOutput.size;
        if(prepare(shortInput,extra.scratch,true) || prepare(extra.joints,shortOutput,true) ||
           prepare(extra.joints,extra.scratch,false) || !prepare(extra.joints,extra.scratch,true) ||
           !extra.dispatch(0)) return false;
        table[tree+1].begin=0;
        if(!extra.dispatch(BadTendon)) return false;
        table[tree+1].begin=n;
        spring->count=n-1; // edge to a point outside this slice
        if(!extra.dispatch(BadTendon)) return false;
        spring->count=n;
        v[63].childrenLow=1; // cycle
        if(!extra.dispatch(BadTendon)) return false;
        v[63].childrenLow=0;
        v[31].childrenHigh=0; // disconnected
        if(!extra.dispatch(BadTendon)) return false;
        v[31].childrenHigh=1;
        v[32].parent=0;
        if(!extra.dispatch(BadTendon)) return false;
        v[32].parent=31;
        ++v[63].link;
        if(!extra.dispatch(BadTendon)) return false;
        --v[63].link;
        v[63].relativeCoefficient.x=std::numeric_limits<float>::quiet_NaN();
        if(!extra.dispatch(BadTendon)) return false;
        v[63].relativeCoefficient.x=.125f;
        if(!extra.dispatch(0) || !pass.begin() ||
           !pass.recordIteration(pass.cmd,{0,.8f,Combined,false}) || !pass.recordStep(pass.cmd) ||
           !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
        const auto* end=static_cast<const unsigned char*>(extra.scratch.mapped)+extra.scratch.size;
        const auto& impulses=reinterpret_cast<const Vec*>(end)[-1];
        if(!std::isfinite(impulses.x) || !std::isfinite(impulses.y) || !impulses.x || !impulses.y) return false;
        std::puts("Spatial tendon ranges, 64 attachments, 128-link traversal and recovery passed");

        // Keep the same mask and response slices for a 64-node fixed
        // tendon. Start halfway down the chain, below the floating root.
        spring->kind=2;
        if(!extra.dispatch(BadTendon)) return false;
        spring->kind=FixedTendon;
        for(uint32_t i=0;i<n;++i)
        {
            const uint32_t link=t.first+64+i;
            if(!b.links[link].dofs) return false;
            v[i].link=link;
            v[i].relativeCoefficient={.75f,float(b.controls[b.links[link].dof].axis),0,1.25f};
        }
        if(!extra.dispatch(0)) return false;
        --v[32].link; // no longer a direct child of the specified parent
        if(!extra.dispatch(BadTendon)) return false;
        ++v[32].link;
        const auto params=v[63].relativeCoefficient;
        v[63].relativeCoefficient.y=6;
        if(!extra.dispatch(BadTendon)) return false;
        v[63].relativeCoefficient.y=.5f;
        if(!extra.dispatch(BadTendon)) return false;
        v[63].relativeCoefficient.y=params.y>=3?0.f:3.f; // locked axis
        if(!extra.dispatch(BadTendon)) return false;
        v[63].relativeCoefficient=params;
        v[63].relativeCoefficient.x=std::numeric_limits<float>::infinity();
        if(!extra.dispatch(BadTendon)) return false;
        v[63].relativeCoefficient=params;
        if(!extra.dispatch(0) || !pass.begin() ||
           !pass.recordIteration(pass.cmd,{0,.8f,Combined,false}) || !pass.recordStep(pass.cmd) ||
           !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
        if(!std::isfinite(impulses.x) || !impulses.x) return false;
        std::puts("Fixed tendon 64 nodes, ancestor propagation, axis validation and recovery passed");
        return bind(b,scratch) && dispatch(0);
    }
    bool invalidStep(const Batch& b)
    {
        auto small=scratch;
        --small.size;
        auto verify=[&](bool local,bool tgs,bool solve)
        {
            physx::vk::ArticulationInertia::JointSetup setup={joints,tgs?b.stepDt:b.gravityDt.w,tgs,solve,true};
            return pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                                b.gravityDt,tgs && b.substeps,local,ranges,links,dofs,scratch,
                                &queries,uint32_t(b.requests.size()),b.pathCells,&setup);
        };
        if(verify(false,true,true) || !verify(true,false,true) || pass.recordStep(pass.cmd) || verify(true,true,false) ||
           bind(b,small,true) || pass.recordStep(pass.cmd) || !bind(b,scratch,true)) return false;
        // A fixed joint has no constraint rows. Its frames still determine its pose.
        auto& frame=static_cast<Frame*>(joints.mapped)[1];
        frame.childQ={};
        if(!dispatch(BadControl)) return false;
        frame=b.frames[1];
        frame.parentP.z=std::numeric_limits<float>::infinity();
        if(!dispatch(BadControl)) return false;
        frame=b.frames[1];
        return bind(b,scratch) && dispatch(0);
    }
    bool invalid(const Batch& b)
    {
        auto small=scratch;
        --small.size;
        if(bind(b,small) ||
           pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                        b.gravityDt,b.substeps,b.local,links,links,dofs,scratch) || !bind(b,scratch)) return false;
        auto* q=static_cast<SelfImpulse*>(queries.mapped);
        q[0].b=~0u;
        if(!dispatch(BadPair)) return false;
        q[0].b=0; // different tree
        if(!dispatch(BadPair)) return false;
        q[0]=b.requests[0];
        q[0].impulse0.bottom.y=std::numeric_limits<float>::infinity();
        if(!dispatch(BadNumber)) return false;
        q[0]=b.requests[0];
        auto prepare=[&](const physx::vk::Buffer* requests,uint32_t count,uint32_t capacity)
        {
            return pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                                b.gravityDt,b.substeps,b.local,ranges,links,dofs,scratch,requests,count,capacity);
        };
        const uint32_t count=uint32_t(b.requests.size());
        auto truncated=queries;
        --truncated.size;
        if(prepare(&truncated,count,b.pathCells) || prepare(&links,count,b.pathCells) ||
           prepare(&queries,~0u,~0u) || prepare(nullptr,count,b.pathCells) ||
           !prepare(nullptr,0,0) || !dispatch(0) ||
           !prepare(&queries,count,b.pathCells-1) || !dispatch(PathOverflow) || !bind(b,scratch)) return false;
        auto* stack=static_cast<unsigned char*>(scratch.mapped)+scratch.size-sizeof(Vec)*b.pathCells;
        std::memset(stack,0xa5,sizeof(Vec)*b.pathCells);
        q[1].pathBegin=q[0].pathBegin;
        if(!dispatch(BadPair)) return false;
        q[1]=b.requests[1];
        q[0].pathCount=~0u;
        if(!dispatch(PathOverflow)) return false;
        q[0].pathCount=0;
        if(!dispatch(PathOverflow)) return false;
        q[0]=b.requests[0];
        for(size_t i=0;i<sizeof(Vec)*b.pathCells;++i) if(stack[i]!=0xa5) return false;
        auto* ctrl=reinterpret_cast<Control*>(static_cast<Frame*>(joints.mapped)+b.frames.size());
        ctrl[0].friction.x=-1;
        if(!dispatch(BadControl)) return false;
        ctrl[0]=b.controls[0];
        ctrl[0].limits.z=std::numeric_limits<float>::quiet_NaN();
        if(!dispatch(BadControl)) return false;
        ctrl[0]=b.controls[0];
        if(!pass.begin()) return false;
        if(pass.recordIteration(pass.cmd,{-1,.8f,Combined,false}) ||
           pass.recordIteration(pass.cmd,{0,-1,Combined,true}) ||
           pass.recordIteration(pass.cmd,{0,.8f,SolveOrder(3),true}) || !pass.finish()) return false;
        ctrl[1].axis=ctrl[0].axis;
        if(!dispatch(BadControl)) return false;
        ctrl[1]=b.controls[1];
        ctrl[0].axis=6;
        if(!dispatch(BadControl)) return false;
        ctrl[0]=b.controls[0];
        ctrl[0].gains.x=-1;
        if(!dispatch(BadControl)) return false;
        ctrl[0]=b.controls[0];
        ctrl[0].motion=1;
        ctrl[0].limits.y=ctrl[0].limits.x;
        if(!dispatch(BadControl)) return false;
        ctrl[0]=b.controls[0];
        auto* frames=static_cast<Frame*>(joints.mapped);
        frames[2].parentQ.w=std::numeric_limits<float>::infinity();
        if(!dispatch(BadControl)) return false;
        frames[2]=b.frames[2];
        auto* t=static_cast<Tree*>(ranges.mapped);
        auto* l=static_cast<Link*>(links.mapped);
        auto* d=static_cast<Dof*>(dofs.mapped);
        t[0].count=~0u;
        if(!dispatch(BadTree)) return false;
        t[0]=b.trees[0];
        if(b.local)
        {
            // Both ranges fit individually, but the second tree would overwrite the first.
            t[1].first=0;
            if(!dispatch(BadTree)) return false;
            t[1]=b.trees[1];
            d[0].linear.w=-1;
            if(!dispatch(BadNumber)) return false;
            d[0]=b.dofs[0];
        }
        l[2].parent=0;
        if(!dispatch(BadLink)) return false;
        l[2]=b.links[2];
        l[2].dofs=~0u;
        if(!dispatch(BadDof)) return false;
        l[2]=b.links[2];
        d[0].angularSpeed.w=std::numeric_limits<float>::quiet_NaN();
        if(!dispatch(BadNumber)) return false;
        d[0]=b.dofs[0];
        l[2].jointType=1;
        if(!dispatch(BadJoint)) return false;
        l[2]=b.links[2];
        d[0].armatureEffort.x=-1;
        if(!dispatch(BadJoint)) return false;
        d[0]=b.dofs[0];
        l[0].cfmScale=-1;
        if(!dispatch(BadNumber)) return false;
        l[0]=b.links[0];
        l[0].inverseInertiaMass.w=0;
        if(!dispatch(BadMass)) return false;
        l[0]=b.links[0];
        std::memset(scratch.mapped,0xff,size_t(scratch.size));
        return dispatch(0);
    }
};

struct FrameTrace
{
    uint32_t activated=0,deactivated=0,partialWake=0,publishedValues=0;
    uint32_t frames=0,frameValues=0,frameBad=0,aliases=0;

    bool replay(unsigned mode,const Batch& b,DeviceBatch& gpu,std::istream& ref,size_t motionOffset,size_t resultBytes)
    {
        auto& pass=gpu.pass;
        const size_t linkCount=b.links.size(),dofCount=b.dofs.size();
        const size_t feedbackBytes=linkCount*sizeof(SolverFeedback);
        if(!gpu.bind(b,gpu.scratch,true) || pass.recordNextFrame(pass.cmd)) return false;
        auto small=gpu.banks;
        --small.size;
        if(gpu.bind(b,gpu.scratch,true,&small) || gpu.bind(b,gpu.scratch,true,&gpu.scratch) ||
           gpu.bind(b,gpu.scratch,false,&gpu.banks) || !gpu.bind(b,gpu.scratch,true,&gpu.banks)) return false;
        auto rejectFinalize=[&]()
        {
            return pass.begin() && pass.recordFinalize(pass.cmd) && pass.finish() &&
                   *static_cast<const uint32_t*>(gpu.scratch.mapped)==BadSequence;
        };
        if(mode==10 || mode==11)
        {
            if(!gpu.dispatch(0) || !pass.begin() || !pass.recordNextFrame(pass.cmd) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSequence || !gpu.matches(b)) return false;
            if(!gpu.dispatch(0) || !rejectFinalize() || !gpu.dispatch(0) || !pass.begin() ||
               !pass.recordPublish(pass.cmd,b.secondBank,b.disableSleep) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSequence) return false;
            const size_t bankBytes=size_t(gpu.banks.size)/2;
            auto* input=static_cast<unsigned char*>(gpu.banks.mapped)+(b.secondBank?bankBytes:0);
            auto* tree=reinterpret_cast<TreeSleep*>(input);
            auto* link=reinterpret_cast<PublishedLink*>(tree+b.trees.size());
            if(mode==10) link[1].sleepLinearWake.w=-1;
            else tree[1].wake=std::numeric_limits<float>::infinity();
            std::vector<unsigned char> untouched(input,input+bankBytes);
            if(!pass.begin() || !gpu.solverSequence(b,true,[](const char*,bool,bool){return true;},true) ||
               !pass.finish() || *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSleep ||
               std::memcmp(input,untouched.data(),bankBytes)) return false;
            if(!pass.begin() || !pass.recordNextFrame(pass.cmd) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSleep || !gpu.matches(b)) return false;
            gpu.resetBanks(b);
        }
        const size_t stride=size_t(gpu.banks.size)/2;
        const auto* data=static_cast<const unsigned char*>(gpu.scratch.mapped);
        const auto* state=static_cast<const unsigned char*>(gpu.banks.mapped);
        const size_t poseOffset=resultBytes+feedbackBytes+4*linkCount*sizeof(Vec);
        Batch expectedInputs=b;
        for(unsigned frame=0;frame<frameCount;++frame)
        {
            if(!pass.begin() || !gpu.solverSequence(b,true,[](const char*,bool,bool){return true;},true,frame) ||
               !pass.finish() || *static_cast<const uint32_t*>(gpu.scratch.mapped)) return false;
            if(!gpu.matches(expectedInputs)) return false;

            const auto* pose=reinterpret_cast<const StepState*>(data+poseOffset);
            const auto* feedback=reinterpret_cast<const SolverFeedback*>(data+resultBytes);
            const auto* motion=reinterpret_cast<const Acceleration*>(data+motionOffset);
            const auto* joint=reinterpret_cast<const Vec*>(motion+linkCount);
            const auto* inertia=reinterpret_cast<const Inertia*>(data+(1+b.trees.size())*sizeof(Vec));
            std::vector<FrameSample> samples(linkCount);
            std::vector<Vec> results(dofCount);
            if(!ref.read(reinterpret_cast<char*>(samples.data()),linkCount*sizeof(FrameSample)) ||
               !ref.read(reinterpret_cast<char*>(results.data()),dofCount*sizeof(Vec))) return false;
            auto compare=[&](const char* kind,size_t i,size_t slot,float x,float y)
            {
                ++frameValues;
                if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
                {
                    if(++frameBad<=16) std::fprintf(stderr,"Frame mode %u step %u %s %zu slot %zu: %.9g vs CUDA %.9g\n",
                                                    mode,frame,kind,i,slot,double(x),double(y));
                }
            };
            std::vector<bool> alias(dofCount);
            for(size_t i=0;i<linkCount;++i)
            {
                const FrameSample actual={pose[i].position,pose[i].rotation,motion[i].velocity,feedback[i].deltaVelocity,
                                          feedback[i].constraintForces,inertia[i].isolatedZ};
                float x[sizeof(FrameSample)/4],y[sizeof(FrameSample)/4];
                std::memcpy(x,&actual,sizeof(actual));
                std::memcpy(y,&samples[i],sizeof(actual));
                for(size_t k=0;k<sizeof(actual)/4;++k) compare("link",i,k,x[k],y[k]);
                const Link& l=b.links[i];
                const uint32_t offset=l.dof-b.trees[l.tree].dof;
                if(b.tgs && offset>=256 && (l.jointType==2 || l.jointType==4))
                    for(uint32_t k=0;k<l.dofs;++k)
                        alias[l.dof+k]=alias[l.dof-(offset&~255u)+k]=true;
            }
            for(size_t j=0;j<dofCount;++j)
            {
                const Vec r=results[j];
                compare("joint",j,0,joint[j].w,r.x);
                compare("joint",j,1,joint[j].y,r.y);
                compare("joint",j,2,joint[j].x,r.z);
                // The only permitted raw vs isolated CUDA discrepancy is
                // in the source or destination of an 8-bit offset alias.
                if(!std::isfinite(r.w)) return false;
                if(r.x!=r.w)
                {
                    if(!alias[j]) return false;
                    ++aliases;
                }
            }
            const uint32_t startValues=frameValues;
            std::vector<TreeSleep> sleep(b.trees.size());
            std::vector<PublishedLink> bodies(linkCount);
            if(!ref.read(reinterpret_cast<char*>(sleep.data()),sleep.size()*sizeof(TreeSleep)) ||
               !ref.read(reinterpret_cast<char*>(bodies.data()),linkCount*sizeof(PublishedLink))) return false;

            const auto* original=state+((b.secondBank!=bool(frame&1))?stride:0);
            const auto* output=state+((b.secondBank!=bool(frame&1))?0:stride);
            const auto* actualTree=reinterpret_cast<const TreeSleep*>(output);
            const auto* actualBody=reinterpret_cast<const PublishedLink*>(actualTree+sleep.size());
            if(std::memcmp(original,expectedInputs.sleep.data(),sleep.size()*sizeof(TreeSleep)) ||
               std::memcmp(original+sleep.size()*sizeof(TreeSleep),expectedInputs.initial.data(),linkCount*sizeof(PublishedLink))) return false;
            for(size_t i=0;i<sleep.size();++i)
            {
                const auto& r=sleep[i];
                if(actualTree[i].flags!=r.flags || actualTree[i].reserved!=r.reserved) return false;
                compare("tree",i,0,actualTree[i].threshold,r.threshold);
                compare("tree",i,1,actualTree[i].wake,r.wake);
                float maximum=0;
                const Tree& t=b.trees[i];
                for(uint32_t j=t.first;j<t.first+t.count;++j)
                    maximum=std::max(maximum,actualBody[j].sleepLinearWake.w);
                const uint32_t transition=expectedInputs.sleep[i].wake==0 ? (maximum!=0 ? 8u : 0u) : (maximum==0 ? 16u : 0u);
                if(actualTree[i].wake!=maximum || r.flags!=((expectedInputs.sleep[i].flags&~24u)|transition)) return false;
                if(r.flags&8u) ++activated;
                if(r.flags&16u) ++deactivated;
            }
            for(size_t i=0;i<linkCount;++i)
            {
                float x[sizeof(PublishedLink)/4],y[sizeof(PublishedLink)/4];
                std::memcpy(x,&actualBody[i],sizeof(x));
                std::memcpy(y,&bodies[i],sizeof(y));
                for(size_t k=0;k<sizeof(x)/4;++k) compare("body",i,k,x[k],y[k]);
                if(b.disableSleep && (std::memcmp(&actualBody[i].sleepLinearWake,&expectedInputs.initial[i].sleepLinearWake,sizeof(Vec)) ||
                                      std::memcmp(&actualBody[i].sleepAngular,&expectedInputs.initial[i].sleepAngular,sizeof(Vec)))) return false;
                const float wake=bodies[i].sleepLinearWake.w;
                if(wake>expectedInputs.initial[i].sleepLinearWake.w && wake<20.f*.02f) ++partialWake;
            }
            publishedValues+=frameValues-startValues;
            ++frames;
            if(frame+1==frameCount) break;
            expectedInputs.sleep.assign(actualTree,actualTree+sleep.size());
            expectedInputs.initial.assign(actualBody,actualBody+linkCount);
            for(size_t i=0;i<linkCount;++i)
            {
                auto& l=expectedInputs.links[i];
                l.position=actualBody[i].position;
                l.rotation=actualBody[i].rotation;
                l.angular=motion[i].velocity.top;
                l.linear=motion[i].velocity.bottom;
                l.externalLinear=inertia[i].nextAcceleration.top;
                l.externalAngular=inertia[i].nextAcceleration.bottom;
                expectedInputs.frames[i].deltaMotion={};
            }
            for(size_t j=0;j<dofCount;++j)
            {
                expectedInputs.dofs[j].angularSpeed.w=joint[j].y;
                expectedInputs.controls[j].state.x=joint[j].w;
            }
        }
        std::vector<unsigned char> finalState(data,data+poseOffset+linkCount*sizeof(StepState));
        std::vector<unsigned char> published(state,state+2*stride);
        if(mode==15)
        {
            // Reject a second publication even with the opposite bank selected.
            if(!pass.begin() || !pass.recordPublish(pass.cmd,!b.secondBank,false) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSequence) return false;
            if(std::memcmp(state,published.data(),2*stride)) return false;
        }
        if(mode<=11 && !rejectFinalize()) return false;
        if(mode==12 || mode==13)
        {
            if(!pass.begin() || !pass.recordIteration(pass.cmd,b.iterations.back()) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSequence) return false;
        }
        if(!gpu.matches(expectedInputs)) return false;
        if(mode==14)
        {
            // Repeat the previous source-bank index on purpose. Neither bank
            // may be overwritten, even when thousands of trees are in flight.
            if(!pass.begin() || !gpu.solverSequence(b,true,[](const char*,bool,bool){return true;},true,frameCount-1) ||
               !pass.finish() || *static_cast<const uint32_t*>(gpu.scratch.mapped)!=BadSequence ||
               std::memcmp(state,published.data(),published.size())) return false;
        }
        DeviceBatch staging(pass),device(pass);
        if(!staging.init(b) || !device.resident(b,staging,finalState,true,true,true) ||
           std::memcmp(published.data(),staging.banks.mapped,published.size())) return false;
        return true;
    }
    bool check() const
    {
        std::printf("Articulation frame: %u steps, %u/%u differences, %u raw CUDA offset aliases\n",frames,frameBad,frameValues,aliases);
        std::printf("Articulation publication: %u values, %u activated, %u deactivated, %u partial resets\n",
                    publishedValues,activated,deactivated,partialWake);
        return frames==6*frameCount && frameValues-publishedValues==896033*frameCount && publishedValues==815498*frameCount &&
               activated && deactivated && partialWake && !frameBad && aliases;
    }
};

struct InternalContactTrace
{
    size_t batches=0,sweeps=0,patches=0,normal=0,friction=0,broken=0,active=0;
    size_t values=0,differences=0,prepValues=0,prepDiff=0;
    float peak=0;
    bool run(unsigned mode,DeviceBatch& gpu,const Batch& b,std::istream& ref,bool oblique,bool self=false,bool fixed=false)
    {
        auto& pass=gpu.pass;
        ContactCases cases(b,oblique);
        cases.makeInternal(b,self);
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const uint32_t np=uint32_t(b.requests.size()),nb=uint32_t(cases.bodies.size());
        const uint32_t nc=uint32_t(cases.patches.size()),n=uint32_t(cases.points.size());
        const uint32_t capacity=fixed?nc*ContactCases::maximum:n;
        if(fixed)
        {
            const auto points=cases.points;
            cases.points.resize(capacity);
            std::memset(cases.points.data(),0xff,capacity*sizeof(cases.points[0]));
            for(uint32_t i=0;i<nc;++i)
            {
                auto& m=cases.patches[i];
                const uint32_t first=i*ContactCases::maximum;
                std::copy_n(points.begin()+m.firstPoint,m.count,cases.points.begin()+first);
                m.firstPoint=first;
                m.firstRow=first+4*i;
            }
        }
        const auto head=pass.bytes(nt,nl,nd,b.local,np,b.pathCells,true,true);
        const auto tail=pass.contactBytes(nc,capacity,self?0:nl,self?nt:0);
        const auto stateOffset=pass.bytes(nt,nl,nd,b.local,np,0,true);
        const auto stateBytes=nl*sizeof(SolverLink)+nd*sizeof(Vec);
        DeviceBatch extra(pass);
        if(!extra.joints.create(pass.ctx,pass.contactInputBytes(nl,nb,nc,capacity),true) ||
           !extra.scratch.create(pass.ctx,head+tail,true)) return false;
        auto* input=static_cast<unsigned char*>(extra.joints.mapped);
        size_t cursor=0;
        auto append=[&](const auto& items)
        {
            const size_t bytes=items.size()*sizeof(items[0]);
            std::memcpy(input+cursor,items.data(),bytes);
            cursor+=bytes;
        };
        append(cases.bodies);
        append(cases.properties);
        auto* stream=reinterpret_cast<physx::vk::TgsManifold*>(input+cursor);
        append(cases.patches);
        append(cases.points);
        append(cases.anchors);
        if(cursor!=extra.joints.size) return false;
        physx::vk::ArticulationInertia::ContactSetup contacts={extra.joints,nb,nc,capacity,cases.bounce,cases.bias};
        contacts.pointStride=fixed?ContactCases::maximum:0;
        auto prepare=[&]()
        {
            physx::vk::ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true};
            setup.contacts=&contacts;
            return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                                extra.scratch,&gpu.queries,np,b.pathCells,&setup);
        };
        uint32_t& count=self?contacts.selfCount:contacts.staticCount;
        count=nc+1;
        if(prepare()) return false;
        count=nc;
        if(fixed)
        {
            contacts.pointStride=UINT32_MAX;
            if(prepare()) return false;
            contacts.pointStride=ContactCases::maximum;
        }
        --extra.scratch.size;
        if(prepare()) return false;
        ++extra.scratch.size;
        if(!prepare()) return false;
        if(fixed && mode==10)
        {
            --stream[1].firstPoint;
            if(!extra.dispatch(BadContact)) return false;
            stream[1]=cases.patches[1];
            stream[0].count=ContactCases::maximum+1;
            if(!extra.dispatch(BadContact)) return false;
            stream[0]=cases.patches[0];
        }
        if(self && (mode==10 || mode==11))
        {
            stream[0].bodyB=nb+b.trees[1].first;
            if(!extra.dispatch(BadContact)) return false;
            stream[0].bodyA=stream[0].bodyB+1;
            if(!extra.dispatch(BadContact)) return false;
            stream[0]=cases.patches[0];
            stream[0].bodyB=0;
            if(!extra.dispatch(BadContact)) return false;
            stream[0]=cases.patches[0];
        }
        else if(mode==10 || mode==11)
        {
            stream[0].bodyB=ContactCases::dynamicId;
            if(!extra.dispatch(BadContact)) return false;
            stream[0].bodyB=nb+1;
            if(!extra.dispatch(BadContact)) return false;
            stream[0]=cases.patches[0];
            stream[0].bodyA=nb+1;
            if(!extra.dispatch(BadContact)) return false;
            stream[0]=cases.patches[0];
        }
        if(!extra.dispatch(0)) return false;
        ++batches;
        auto* bytes=static_cast<const unsigned char*>(extra.scratch.mapped);
        auto* state=reinterpret_cast<const float*>(bytes+stateOffset);
        auto* headers=reinterpret_cast<const ContactPatch*>(bytes+head);
        auto* rows=reinterpret_cast<const ContactRow*>(headers+nc);
        std::vector<ContactPatch> prepared(nc);
        std::vector<ContactRow> constraints(n+4*nc);
        if(!ref.read(reinterpret_cast<char*>(prepared.data()),nc*sizeof(ContactPatch)) ||
           !ref.read(reinterpret_cast<char*>(constraints.data()),constraints.size()*sizeof(ContactRow))) return false;
        auto check=[&](const void* vk,const void* cuda,size_t first,size_t count,uint32_t patch,uint32_t row)
        {
            const auto* x=static_cast<const float*>(vk);
            const auto* y=static_cast<const float*>(cuda);
            for(size_t k=first;k<count;++k)
            {
                if(!std::isfinite(x[k]) || !std::isfinite(y[k])) return false;
                ++prepValues;
                if(x[k]!=y[k] && ++prepDiff<=10)
                    std::fprintf(stderr,"%s prep mode %u ob %d patch %u row %u component %zu: %.9g vs CUDA %.9g\n",
                                 self?"Self":"Static",mode,int(oblique),patch,row,k,double(x[k]),double(y[k]));
            }
            return true;
        };
        for(uint32_t j=0;j<nc;++j)
        {
            auto& h=prepared[j].data;
            const uint32_t original=h.firstRow;
            if(fixed) h.firstRow=cases.patches[j].firstRow;
            if(std::memcmp(headers+j,prepared.data()+j,48) ||
               !check(headers+j,prepared.data()+j,12,sizeof(ContactPatch)/4,j,UINT32_MAX)) return false;
            for(uint32_t k=0;k<h.normalCount+h.frictionCount;++k)
                if(!check(rows+h.firstRow+k,constraints.data()+original+k,0,sizeof(ContactRow)/4,j,k)) return false;
        }
        auto* indices=reinterpret_cast<const uint32_t*>(rows+capacity+4*nc);
        uint32_t next=0;
        for(uint32_t i=0;i<(self?nt:nl);++i)
        {
            if(indices[4*i]!=next) return false;
            while(next<nc)
            {
                uint32_t link=std::max(stream[next].bodyA,stream[next].bodyB)-nb;
                if((self?b.links[link].tree:link)!=i) break;
                ++next;
            }
            if(indices[4*i+1]!=next) return false;
        }
        if(next!=nc) return false;
        std::vector<float> expected(stateBytes/4);
        unsigned step=0,phase=0;
        auto compare=[&](float x,float y,size_t at)
        {
            ++values;
            if(!std::isfinite(x) || !std::isfinite(y)) return false;
            if(x==y) return true;
            peak=std::max(peak,std::abs(x-y));
            if(++differences<=12)
                std::fprintf(stderr,"%s contacts mode %u oblique %d phase %u slot %zu: %.9g vs CUDA %.9g\n",
                             self?"Self":"Static",mode,int(oblique),phase,at,double(x),double(y));
            return true;
        };
        for(const auto& it:b.iterations)
        {
            if(!pass.begin() || (b.tgs && pass.recordIteration(pass.cmd,it,false)) ||
               !pass.recordIteration(pass.cmd,it,b.tgs || step!=0) || !pass.finish() ||
               *reinterpret_cast<const uint32_t*>(bytes) ||
               !ref.read(reinterpret_cast<char*>(expected.data()),stateBytes)) return false;
            ++sweeps;
            for(size_t j=0;j<expected.size();++j) if(!compare(state[j],expected[j],j)) return false;
            for(uint32_t j=0;j<nc;++j)
            {
                uint32_t counts[3];
                if(!ref.read(reinterpret_cast<char*>(counts),sizeof(counts))) return false;
                const auto& h=headers[j].data;
                if(h.normalCount!=counts[0] || h.frictionCount!=counts[1] || h.broken!=counts[2]) return false;
                ++patches;
                normal+=h.normalCount;
                friction+=h.frictionCount;
                broken+=h.broken;
                for(uint32_t k=0;k<h.normalCount+h.frictionCount;++k)
                {
                    float force;
                    if(!ref.read(reinterpret_cast<char*>(&force),sizeof(force)) ||
                       !compare(rows[h.firstRow+k].data.impulse,force,expected.size()+16*j+k)) return false;
                    if(force!=0) ++active;
                }
            }
            if(it.order!=BeforeContacts) ++step;
            ++phase;
        }
        return gpu.bind(b,gpu.scratch);
    }
    bool report(bool self=false,bool fixed=false) const
    {
        const char* label=fixed?(self?"Fixed-slot self":"Fixed-slot static"):(self?"Self":"Static");
        std::printf("%s contact prep: %zu/%zu differences\n",label,prepDiff,prepValues);
        std::printf("%s link contacts: %zu batches, %zu sweeps, %zu patches, %zu normals, %zu friction, %zu nonzero, %zu broken, %zu/%zu differences, max %.9g\n",
                    label,batches,sweeps,patches,normal,friction,active,broken,differences,values,double(peak));
        if(self) return batches==10 && sweeps==84 && patches==8064 && normal==28812 && friction==16560 &&
                        active==26979 && broken==3519 && values==1737132 && prepValues==196032 && !prepDiff && !differences;
        return batches==10 && sweeps==84 && patches==6720 && normal==26124 && friction==13560 &&
               active==21154 && broken==3004 && values==1731444 && prepValues==170496 && !prepDiff && !differences;
    }
};

struct ContactTrace
{
    size_t patches=0,points=0,friction=0,torsion=0,values=0,different=0;
    float peak=0.f;
    size_t linkValues=0,linkDifferences=0,rawDifferences=0,rawValues=0,rawBroken=0,preGap=0;
    float rawPeak=0.f;
    float linkPeak=0;
    size_t schedules=0,ordinaryActive=0,poolSteps=0,poolPartitions=0,poolEdges=0,terminalSlots=0;
    size_t originalMarks=0,originalHigh=0,originalBroken=0;
    size_t activeMarks=0,highMarks=0,maskWords=0;
    size_t routed=0,selfSlots=0,solves=0,broken=0,solvedValues=0,solveDifferences=0;
    float solvePeak=0;
    bool run(unsigned mode,DeviceBatch& gpu,const Batch& b,std::istream& ref,bool oblique,bool coupled=false,physx::vk::TgsBodies* scene=nullptr)
    {
        auto& pass=gpu.pass;
        const bool mixed=scene!=nullptr;
        const ContactCases cases(b,oblique,coupled,mixed);
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const uint32_t np=uint32_t(b.requests.size()),nb=uint32_t(cases.bodies.size());
        const uint32_t nc=uint32_t(cases.patches.size()),n=uint32_t(cases.points.size());
        const auto head=pass.bytes(nt,nl,nd,b.local,np,b.pathCells,true,true,mixed);
        const auto tail=pass.contactBytes(nc,n);
        DeviceBatch extra(pass);
        if(!extra.joints.create(pass.ctx,pass.contactInputBytes(nl,nb,nc,n),true) ||
           !extra.scratch.create(pass.ctx,head+tail,true)) return false;
        const uint32_t ns=cases.slabs;
        const uint32_t stride=nb+nt;
        const size_t maskBytes=size_t(pass.contactActiveBytes(nb,nt,cases.groups));
        const uint32_t slots=uint32_t(cases.firstLane.size()),id=ContactCases::dynamicId;
        const uint32_t base=192*(mixed?uint32_t(cases.ordinary.size()):(nc+31)/32),outBase=base+96*((slots+31)/32);
        uint32_t lanes=1;
        while(lanes<cases.groups && lanes<32) lanes*=2;
        if(!extra.links.create(pass.ctx,(outBase+3*nb)*sizeof(Vec),true) ||
           !extra.dofs.create(pass.ctx,slots*sizeof(uint32_t),true) ||
           !extra.queries.create(pass.ctx,maskBytes,true) ||
           !extra.banks.create(pass.ctx,pass.contactWorkBytes(nb,nc,ns,nt,true),true) ||
           !extra.ranges.create(pass.ctx,nt*sizeof(ImpulseRange)+ns*sizeof(ImpulseSlab),true)) return false;
        auto* pool=static_cast<Vec*>(extra.links.mapped);
        const auto& start=cases.rigid[id];
        const auto& v=start.velocity;
        const auto& d=start.displacement;
        std::memset(pool,0xff,size_t(extra.links.size));
        pool[outBase+id]={v.bottom.x,v.bottom.y,v.bottom.z,v.top.x};
        pool[outBase+id+nb]={v.top.y,v.top.z,d.bottom.x,d.bottom.y};
        pool[outBase+id+2*nb]={d.bottom.z,d.top.x,d.top.y,d.top.z};
        physx::vk::ArticulationInertia::RigidPool layout={extra.links,extra.dofs,
            {nb-id,id,nt,cases.groups,base,outBase,lanes},cases.ends.data(),uint32_t(cases.ends.size()),cases.ring,mixed,mixed};
        auto* mask=static_cast<uint32_t*>(extra.queries.mapped);
        std::vector<uint32_t> goldBits(maskBytes/4);
        auto* rigid=static_cast<ContactRigid*>(extra.banks.mapped);
        auto* task=reinterpret_cast<ContactTask*>(rigid+nb);
        auto* solved=reinterpret_cast<ContactResult*>(task+nc);
        auto* ranges=static_cast<ImpulseRange*>(extra.ranges.mapped);
        auto* slabs=reinterpret_cast<ImpulseSlab*>(ranges+nt);
        if(layout.generateSlots)
        {
            // No host-provided link ownership, reference counts or clean slots.
            std::memset(extra.ranges.mapped,0xab,size_t(extra.ranges.size));
            std::memset(extra.banks.mapped,0xcd,size_t(extra.banks.size));
        }
        else
        {
            std::memcpy(rigid,cases.rigid.data(),nb*sizeof(ContactRigid));
            std::memcpy(task,cases.tasks.data(),nc*sizeof(ContactTask));
            std::memcpy(ranges,cases.ranges.data(),nt*sizeof(ImpulseRange));
            for(uint32_t i=0;i<ns;++i)
                slabs[i]={UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,{},{}};
        }
        auto* input=static_cast<unsigned char*>(extra.joints.mapped);
        size_t cursor=0;
        auto append=[&](const auto& items)
        {
            const size_t bytes=items.size()*sizeof(items[0]);
            std::memcpy(input+cursor,items.data(),bytes);
            cursor+=bytes;
        };
        append(cases.bodies);
        append(cases.properties);
        append(cases.patches);
        append(cases.points);
        append(cases.anchors);
        if(cursor!=extra.joints.size) return false;
        auto prepare=[&](const physx::vk::Buffer& src,const physx::vk::Buffer& dst,const physx::vk::Buffer* work=nullptr,
                         const physx::vk::Buffer* bits=nullptr,bool shortPool=false)
        {
            physx::vk::ArticulationInertia::ContactSetup contacts={src,nb,nc,n,cases.bounce,cases.bias,work?work:&extra.banks,
                                                                bits?bits:&extra.queries,cases.groups,&layout};
            physx::vk::ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true,mixed};
            if(mixed && b.finalize) setup.state=&gpu.banks;
            setup.contacts=&contacts;
            setup.externalImpulses=&extra.ranges;
            setup.slabs=ns-uint32_t(shortPool);
            return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                                dst,&gpu.queries,np,b.pathCells,&setup);
        };
        if(mixed && prepare(extra.joints,extra.scratch,nullptr,nullptr,true)) return false;
        --extra.links.size;
        if(prepare(extra.joints,extra.scratch)) return false;
        ++extra.links.size;
        --extra.dofs.size;
        if(prepare(extra.joints,extra.scratch)) return false;
        ++extra.dofs.size;
        if(prepare(extra.joints,extra.scratch,nullptr,&extra.links)) return false;
        const uint32_t incomplete=nc-1;
        layout.ends=&incomplete;
        layout.partitions=1;
        if(prepare(extra.joints,extra.scratch)) return false;
        layout.ends=cases.ends.data();
        layout.partitions=uint32_t(cases.ends.size());
        ++layout.layout.outputBase;
        if(prepare(extra.joints,extra.scratch)) return false;
        --layout.layout.outputBase;
        layout.ring=3;
        if(prepare(extra.joints,extra.scratch)) return false;
        layout.ring=cases.ring;
        auto smallIn=extra.joints,smallOut=extra.scratch,smallWork=extra.banks,smallMask=extra.queries;
        --smallMask.size;
        --smallWork.size;
        --smallIn.size;
        --smallOut.size;
        if(prepare(smallIn,extra.scratch) || prepare(extra.joints,smallOut) ||
           prepare(extra.joints,extra.scratch,nullptr,&smallMask) ||
           prepare(extra.joints,extra.scratch,nullptr,&extra.banks) ||
           prepare(extra.joints,extra.scratch,&smallWork) || prepare(extra.joints,extra.scratch,&extra.scratch) ||
           prepare(extra.scratch,extra.scratch) || !prepare(extra.joints,extra.scratch)) return false;
        const auto* result=static_cast<const unsigned char*>(extra.scratch.mapped)+head;
        if(mode==0 || mode==11)
        {
            auto* m=reinterpret_cast<physx::vk::TgsManifold*>(input+nb*sizeof(physx::vk::TgsPrepBody)+nl*sizeof(LinkContact));
            auto* pt=reinterpret_cast<physx::vk::TgsPoint*>(m+nc);
            auto* anchor=reinterpret_cast<physx::vk::TgsFrictionCache*>(pt+n);
            std::memset(extra.scratch.mapped,0xfe,size_t(head+tail));
            auto reject=[&]()
            {
                return extra.dispatch(BadContact) &&
                    std::all_of(result,result+tail,[](unsigned char x){return x==0xfe;});
            };
            m[nc-1].bodyA=nb+nl;
            if(!reject()) return false;
            m[nc-1]=cases.patches.back();
            ++m[nc-1].firstPoint;
            if(!reject()) return false;
            m[nc-1]=cases.patches.back();
            anchor[1].id0=m[1].count;
            if(!reject()) return false;
            anchor[1]=cases.anchors[1];
            pt[n-1].targetImpulse.w=-1;
            if(!reject()) return false;
            pt[n-1]=cases.points.back();
            m[1].normalRestitution={};
            if(!reject()) return false;
            m[1]=cases.patches[1];
            m[1].material.y=std::numeric_limits<float>::quiet_NaN();
            if(!reject()) return false;
            m[1]=cases.patches[1];
        }
        if(!extra.dispatch(0)) return false;
        if(layout.generateSlots)
        {
            if(std::memcmp(ranges,cases.ranges.data(),nt*sizeof(ImpulseRange))) return false;
            const ImpulseSlab empty={UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,{},{}};
            for(uint32_t j=0;j<ns;++j)
                if(std::memcmp(slabs+j,&empty,sizeof(empty))) return false;
            for(uint32_t j=0;j<nc;++j)
            {
                const ContactTask inactive={1,1,UINT32_MAX,UINT32_MAX};
                const auto& expected=cases.patches[j].count?cases.tasks[j]:inactive;
                if(std::memcmp(task+j,&expected,sizeof(expected))) return false;
            }
        }
        DeviceBatch regular(pass);
        const uint32_t rounds=uint32_t(cases.ordinary.size());
        std::vector<uint32_t> ends(rounds);
        physx::vk::ContactStream ordinaryStream={regular.links,rounds,rounds,ends.data()};
        auto* rowsRigid=static_cast<physx::vk::TgsContactRow*>(nullptr);
        if(mixed)
        {
            using namespace physx::vk;
            const auto& p=layout.layout;
            if(!regular.links.create(pass.ctx,rounds*(32*sizeof(TgsContactPatch)+sizeof(TgsContactRow)),true) ||
               !regular.dofs.create(pass.ctx,extra.dofs.size,true) ||
               !regular.banks.create(pass.ctx,nb*sizeof(TgsBodyData),true) ||
               !regular.scratch.create(pass.ctx,TgsBodies::statusBytes(p,&ordinaryStream),true)) return false;
            auto* refs=static_cast<uint32_t*>(regular.dofs.mapped);
            auto* patchesRigid=static_cast<TgsContactPatch*>(regular.links.mapped);
            rowsRigid=reinterpret_cast<TgsContactRow*>(patchesRigid+32*rounds);
            std::memset(regular.banks.mapped,0,size_t(regular.banks.size));
            std::memset(regular.links.mapped,0,size_t(regular.links.size));
            std::memset(refs,0xff,size_t(regular.dofs.size));
            for(uint32_t i=0;i<32*rounds;++i) patchesRigid[i].bodyA=UINT32_MAX;
            for(uint32_t i=rounds;i--;)
            {
                ends[i]=i+1;
                const uint32_t s=cases.ordinary[i];
                auto route=[&](uint32_t key,uint32_t lane)
                {
                    uint32_t next=refs[key];
                    refs[key]=lane;
                    return next==UINT32_MAX?base+96*(key/32)+key%32:next;
                };
                auto& h=patchesRigid[32*i];
                h.bodyA=id; h.bodyB=id+1; h.slab=s;
                h.outA=route(s,192*i); h.outB=route(s+cases.groups,192*i+96);
                h.normalCount=1; h.firstRow=i;
                h.mass={.5f,.5f,1,1}; h.normal={1,0,0,0};
                h.bias={-10,0,cases.bias,0};
                auto& r=rowsRigid[i];
                r.responseA=r.responseB=.5f;
                if(b.tgs) { r.rb.w=cases.target; r.maxImpulse=cases.cap; }
                else { r.ra.w=r.separation=r.maxImpulse=cases.target; r.rb.w=cases.cap; }
            }
            auto initialize=[&](const Buffer& table)
            {
                return scene->initialize(p,extra.links,table,extra.queries,regular.banks,regular.scratch,
                    {0,0,0,b.stepDt},1.f/b.gravityDt.w,&ordinaryStream,nullptr,nullptr,&pass);
            };
            if(mode==8 || mode==9)
            {
                auto* m=reinterpret_cast<TgsManifold*>(input+nb*sizeof(TgsPrepBody)+nl*sizeof(LinkContact));
                m[1].slab=cases.groups;
                if(!extra.dispatch(BadContact)) return false;
                m[1].slab=cases.ordinary[0];
                if(!extra.dispatch(0) || !scene->begin() || initialize(extra.dofs) || !initialize(regular.dofs) ||
                   !scene->finish() || *static_cast<uint32_t*>(regular.scratch.mapped)!=2048 ||
                   *static_cast<uint32_t*>(extra.scratch.mapped)!=BadContact) return false;
                m[1]=cases.patches[1];
                if(!extra.dispatch(0)) return false;
            }
            if(mode>=10 && mode<=13)
            {
                // Internal contacts must not change dynamic activation or slot
                // ownership. Exercise both index tables in the same allocation.
                std::vector<unsigned char> previousLinks;
                auto checkSchedule=[&](bool withStatic,bool withSelf)
                {
                    DeviceBatch both(pass);
                    auto& batch=withStatic?both:extra;
                    uint32_t allPatches=nc,selfEnd=nc;
                    if(withStatic)
                    {
                        ContactCases statics=cases;
                        statics.makeInternal(b);
                        ContactCases pairs=cases;
                        if(withSelf) pairs.makeInternal(b,true);
                        const uint32_t pairCount=withSelf?uint32_t(pairs.patches.size()):0;
                        const uint32_t pairPoints=withSelf?uint32_t(pairs.points.size()):0;
                        selfEnd+=pairCount;
                        allPatches=selfEnd+uint32_t(statics.patches.size());
                        const uint32_t allPoints=n+pairPoints+uint32_t(statics.points.size());
                        if(withSelf) for(auto& h:pairs.patches) h.firstPoint+=n;
                        for(auto& h:statics.patches) h.firstPoint+=n+pairPoints;
                        if(!both.joints.create(pass.ctx,pass.contactInputBytes(nl,nb,allPatches,allPoints),true) ||
                           !both.scratch.create(pass.ctx,head+pass.contactBytes(allPatches,allPoints,nl,withSelf?nt:0),true) ||
                           !both.banks.create(pass.ctx,pass.contactWorkBytes(nb,allPatches,ns,nt,true),true)) return false;
                        auto* combined=static_cast<unsigned char*>(both.joints.mapped);
                        size_t used=0;
                        auto copy=[&](const auto& xs)
                        {
                            std::memcpy(combined+used,xs.data(),xs.size()*sizeof(xs[0]));
                            used+=xs.size()*sizeof(xs[0]);
                        };
                        copy(cases.bodies); copy(cases.properties);
                        copy(cases.patches); if(withSelf) copy(pairs.patches); copy(statics.patches);
                        copy(cases.points); if(withSelf) copy(pairs.points); copy(statics.points);
                        copy(cases.anchors); if(withSelf) copy(pairs.anchors); copy(statics.anchors);
                        if(used!=both.joints.size) return false;
                        ArticulationInertia::ContactSetup desc={both.joints,nb,allPatches,allPoints,cases.bounce,cases.bias,
                            &both.banks,&extra.queries,cases.groups,&layout,allPatches-selfEnd,pairCount};
                        ArticulationInertia::JointSetup joint={gpu.joints,b.stepDt,b.tgs,true,true,&gpu.banks};
                        joint.contacts=&desc;
                        joint.externalImpulses=&extra.ranges;
                        joint.slabs=ns;
                        if(!pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,
                                         both.scratch,&gpu.queries,np,b.pathCells,&joint)) return false;
                    }
                    // Compare the complete island loop in one submission to
                    // explicitly interleaved position and velocity iterations.
                    // Rebuild both route tables after each new preparation.
                    const ArticulationIterations schedule={&pass,b.tgs?.7f:.8f,b.tgs,b.substeps,mode>=12};
                    std::vector<unsigned char> snapshot;
                    for(bool single:{false,true})
                    {
                        auto* bodyData=static_cast<TgsBodyData*>(regular.banks.mapped);
                        for(uint32_t i=0;i<nb;++i)
                        {
                            auto& body=bodyData[i];
                            body={};
                            body.rotation.w=body.deltaScale.w=1;
                            body.inertia0.x=body.inertia1.y=body.inertia2.z=1;
                            if(i<id) continue;
                            body.linear.x=float(i)*.125f;
                            body.angular.z=-.25f;
                            body.externalLinear.y=-1.25f;
                        }
                        for(uint32_t i=0;i<rounds;++i) rowsRigid[i].impulse=0;
                        if(!scene->begin()) return false;
                        pass.record(scene->cmd);
                        if(scene->solveContactIsland(4,2,b.substeps,&schedule) ||
                           !initialize(regular.dofs) || scene->solveContactIsland(4,2,b.substeps)) return false;
                        if(single)
                        {
                            if(!scene->solveContactIsland(4,2,b.substeps,&schedule)) return false;
                        }
                        else
                        {
                            for(unsigned i=0;i<6;++i)
                            {
                                const bool velocity=i>=4;
                                const float time=b.tgs?b.stepDt*float(std::min(i,4u)):0.f;
                                if(!velocity && b.substeps)
                                {
                                    scene->accelerate();
                                    if(!pass.recordSubstepForces(scene->cmd)) return false;
                                }
                                if(schedule.split && !pass.recordIteration(scene->cmd,{time,schedule.bias,BeforeContacts,velocity})) return false;
                                if(!pass.recordOutputVelocity(scene->cmd) ||
                                   !scene->solveMixedContacts(time,velocity,b.tgs || i!=0) ||
                                   !pass.recordIteration(scene->cmd,{time,schedule.bias,schedule.split?AfterContacts:Combined,velocity},b.tgs || i!=0)) return false;
                                if(!velocity && b.tgs && !pass.recordStep(scene->cmd)) return false;
                                if(i==3 && !b.tgs && !pass.recordSaveVelocity(scene->cmd)) return false;
                                scene->propagate(velocity);
                                if(i==3) scene->writeBack();
                                if(!scene->finish() || !scene->begin()) return false;
                            }
                        }
                        if(!pass.recordOutputVelocity(scene->cmd) || !scene->finish() ||
                           *static_cast<uint32_t*>(regular.scratch.mapped) || *static_cast<uint32_t*>(batch.scratch.mapped)) return false;
                        std::vector<unsigned char> observed;
                        auto capture=[&](const void* addr,size_t size)
                        {
                            const auto* ptr=static_cast<const unsigned char*>(addr);
                            observed.insert(observed.end(),ptr,ptr+size);
                        };
                        const auto plane=pass.bytes(nt,nl,nd,b.local,np,0,true)+nl*(sizeof(SolverLink)+sizeof(SolverFeedback))+nd*sizeof(Vec);
                        const auto* exportedLinks=static_cast<const unsigned char*>(batch.scratch.mapped)+plane;
                        const auto* speeds=reinterpret_cast<const float*>(exportedLinks);
                        for(uint32_t j=0;j<nl*(b.tgs?16u:8u);++j) if(!std::isfinite(speeds[j])) return false;
                        const auto linkBytes=nl*(b.tgs?4:2)*sizeof(Vec);
                        if(!single && withStatic && !std::memcmp(previousLinks.data(),exportedLinks,linkBytes)) return false;
                        if(single) previousLinks.assign(exportedLinks,exportedLinks+linkBytes);
                        capture(exportedLinks,linkBytes);
                        if(withStatic)
                        {
                            const auto* h=reinterpret_cast<const ContactPatch*>(static_cast<unsigned char*>(batch.scratch.mapped)+head);
                            const auto* r=reinterpret_cast<const ContactRow*>(h+allPatches);
                            unsigned nonzero=0,selfActive=0;
                            for(uint32_t j=nc;j<allPatches;++j)
                            {
                                const auto& patch=h[j].data;
                                capture(&patch.broken,sizeof(patch.broken));
                                for(uint32_t k=0;k<patch.normalCount+patch.frictionCount;++k)
                                {
                                    const float f=r[patch.firstRow+k].data.impulse;
                                    if(!std::isfinite(f)) return false;
                                    capture(&f,sizeof(f));
                                    if(f!=0) ++(j<selfEnd?selfActive:nonzero);
                                }
                            }
                            if(!nonzero || (withSelf && !selfActive)) return false;
                        }
                        capture(pool+outBase,nb*3*sizeof(Vec));
                        capture(regular.banks.mapped,size_t(regular.banks.size));
                        capture(rowsRigid,rounds*sizeof(TgsContactRow));
                        const auto* tasks=reinterpret_cast<const ContactTask*>(static_cast<const ContactRigid*>(batch.banks.mapped)+nb);
                        capture(tasks+(withStatic?allPatches:nc),nc*sizeof(ContactResult));
                        if(!single) snapshot.swap(observed);
                        else if(snapshot!=observed) return false;
                    }
                    // Continuing a frame may never erase an unconsumed impulse.
                    // Only an explicit fresh record discards the failed batch.
                    slabs[ns-1].link0=0;
                    slabs[ns-1].z0.top.x=1.5f;
                    if(!pass.begin() || !pass.recordNextFrame(pass.cmd) || !pass.finish() ||
                       *static_cast<const uint32_t*>(batch.scratch.mapped)!=BadImpulse ||
                       slabs[ns-1].link0!=0 || slabs[ns-1].z0.top.x!=1.5f || !gpu.matches(b)) return false;
                    ++schedules;
                    return true;
                };
                if(!checkSchedule(false,false) || !checkSchedule(true,false) || !checkSchedule(true,true) ||
                   !prepare(extra.joints,extra.scratch)) return false;
                for(uint32_t i=0;i<rounds;++i) rowsRigid[i].impulse=0;
                if(!extra.dispatch(0)) return false;
            }
            if(!scene->begin() || !initialize(regular.dofs) || !scene->finish() ||
               *static_cast<uint32_t*>(regular.scratch.mapped) || *static_cast<uint32_t*>(extra.scratch.mapped)) return false;
            const auto* merged=static_cast<const uint32_t*>(extra.dofs.mapped);
            for(uint32_t i=0;i<slots;++i)
            {
                uint32_t j=cases.successor[i];
                if(merged[i]!=(cases.firstLane[i]==UINT32_MAX?UINT32_MAX:base+96*(j/32)+j%32)) return false;
            }
            // Install the same post-integration state as the isolated SDK pass.
            for(uint32_t i=id;i<nb;++i)
            {
                const auto& a=cases.rigid[i].velocity;
                const auto& q=cases.rigid[i].displacement;
                pool[outBase+i]={a.bottom.x,a.bottom.y,a.bottom.z,a.top.x};
                pool[outBase+i+nb]={a.top.y,a.top.z,q.bottom.x,q.bottom.y};
                pool[outBase+i+2*nb]={q.bottom.z,q.top.x,q.top.y,q.top.z};
            }
        }
        else if(std::memcmp(extra.dofs.mapped,cases.firstLane.data(),size_t(extra.dofs.size))) return false;
        auto& queue=mixed?static_cast<physx::vk::ComputePass&>(*scene):static_cast<physx::vk::ComputePass&>(pass);
        struct Raw
        {
            std::vector<ContactSample> samples;
            Spatial velocity;
            std::vector<float> planes;
        } raw[2];
        uint32_t firstGap=nc;
        if(coupled && !mixed)
        {
            // Preserve the raw SDK trajectory alongside the replay with
            // deferred paths. A discrepancy before any tree returns after
            // a skipped partition cannot be attributed to the path table.
            std::vector<uint32_t> last(nt,UINT32_MAX);
            for(uint32_t i=0;i<nc;++i)
            {
                const auto& m=cases.patches[i];
                if(!m.count) continue;
                for(uint32_t body:{m.bodyA,m.bodyB})
                {
                    if(body<nb) continue;
                    auto& prev=last[b.links[body-nb].tree];
                    const uint32_t partition=i/cases.groups;
                    if(prev!=UINT32_MAX && partition>prev+1) firstGap=std::min(firstGap,partition*cases.groups);
                    prev=partition;
                }
            }
            for(auto& trace:raw)
            {
                trace.samples.resize(nc);
                trace.planes.resize(nl*(b.tgs?16:8));
                if(!ref.read(reinterpret_cast<char*>(trace.samples.data()),nc*sizeof(ContactSample)) ||
                   !ref.read(reinterpret_cast<char*>(&trace.velocity),sizeof(Spatial)) ||
                   !ref.read(reinterpret_cast<char*>(trace.planes.data()),trace.planes.size()*4)) return false;
            }
        }
        auto checkRaw=[&](float x,float y,bool exact)
        {
            if(!std::isfinite(x) || !std::isfinite(y)) return false;
            ++rawValues;
            if(exact) ++preGap;
            if(x!=y)
            {
                ++rawDifferences;
                rawPeak=std::max(rawPeak,std::abs(x-y));
                if(exact) return false;
            }
            return true;
        };
        std::vector<ContactPatch> headers(nc);
        std::vector<ContactRow> rows(size_t(n)+4*nc);
        if(!ref.read(reinterpret_cast<char*>(headers.data()),nc*sizeof(ContactPatch)) ||
           !ref.read(reinterpret_cast<char*>(rows.data()),rows.size()*sizeof(ContactRow))) return false;
        const auto* actual=reinterpret_cast<const ContactPatch*>(result);
        const auto* data=reinterpret_cast<const ContactRow*>(actual+nc);
        auto check=[&](const void* output,const void* expected,size_t bytes,bool header,uint32_t i)
        {
            const auto* x=static_cast<const float*>(output);
            const auto* y=static_cast<const float*>(expected);
            for(size_t j=header?12:0;j<bytes/4;++j)
            {
                if(!std::isfinite(x[j]) || !std::isfinite(y[j])) return false;
                ++values;
                if(x[j]==y[j]) continue;
                const float diff=std::abs(x[j]-y[j]);
                peak=std::max(peak,diff);
                if(++different<=10)
                    std::fprintf(stderr,"Contact %u oblique %d header %d index %u slot %zu: %.9g vs CUDA %.9g\n",
                                 mode,int(oblique),int(header),i,j,double(x[j]),double(y[j]));
            }
            return true;
        };
        for(uint32_t i=0;i<nc;++i)
        {
            const auto& h=headers[i].data;
            if(std::memcmp(&actual[i],&headers[i],48) ||
               !check(actual+i,headers.data()+i,sizeof(ContactPatch),true,i)) return false;
            ++patches;
            points+=h.normalCount;
            friction+=h.frictionCount;
            torsion+=h.frictionCount&1;
            for(uint32_t j=h.firstRow;j<h.firstRow+h.normalCount+h.frictionCount;++j)
                if(!check(data+j,rows.data()+j,sizeof(ContactRow),false,j)) return false;
        }
        std::vector<ContactSample> samples(nc);
        std::vector<float> referenceLinks(coupled?nl*(b.tgs?16:8):0);
        for(unsigned iter=coupled?1:0;iter<(coupled?3:ContactCases::iterations);++iter)
        {
            if(!ref.read(reinterpret_cast<char*>(goldBits.data()),maskBytes) ||
               !ref.read(reinterpret_cast<char*>(samples.data()),nc*sizeof(ContactSample)) || !queue.begin()) return false;
            if(iter==(coupled?1u:0u))
            {
                if(pass.recordCoupledContacts(queue.cmd,0,false,true) ||
                   pass.recordRigidContacts(queue.cmd,0,false,true,false) ||
                   pass.recordContactReferences(queue.cmd,0,false,true) ||
                   pass.recordContactIteration(queue.cmd,0,nc,0,false,true,false) ||
                   !pass.recordOutputVelocity(queue.cmd) ||
                   pass.recordContactReferences(queue.cmd,-1,false,true) ||
                   pass.recordContactReferences(queue.cmd,std::numeric_limits<float>::quiet_NaN(),false,true) ||
                   pass.recordContactIteration(queue.cmd,1,nc,0,false,true,false) ||
                   pass.recordContactIteration(queue.cmd,0,0,0,false,true,false) ||
                   pass.recordContactIteration(queue.cmd,0,nc,-1,false,true,false) ||
                   (b.tgs && pass.recordContactIteration(queue.cmd,0,nc,0,false,false,false))) return false;
            }
            const float elapsed=std::min(iter,4u)*b.stepDt;
            if(iter==5)
            {
                std::memset(mask,0,maskBytes);
                cases.seed(mask,stride);
            }
            else std::memset(mask,0xff,maskBytes);
            const bool packed=coupled || iter>=6;
            Spatial expectedBody={};
            if(packed)
            {
                if(!ref.read(reinterpret_cast<char*>(&expectedBody),sizeof(Spatial)) ||
                   !ref.read(reinterpret_cast<char*>(goldBits.data()),maskBytes)) return false;
                if(coupled)
                {
                    if(!ref.read(reinterpret_cast<char*>(referenceLinks.data()),referenceLinks.size()*4) ||
                       !(mixed?scene->solveMixedContacts(elapsed,iter>=2,true):pass.recordCoupledContacts(queue.cmd,elapsed,iter>=2,true)) ||
                       pass.recordCoupledContacts(queue.cmd,elapsed,iter>=2,true) ||
                       !pass.recordOutputVelocity(queue.cmd)) return false;
                }
                else if(!pass.recordRigidContacts(queue.cmd,elapsed,true,true,iter==7)) return false;
            }
            else if(!pass.recordContactReferences(queue.cmd,elapsed,iter>=2,iter!=5)) return false;
            auto checkCounts=[&]()
            {
                if(std::memcmp(mask,goldBits.data(),maskBytes)) return false;
                maskWords+=maskBytes/4;
                for(uint32_t i=0;i<nc;++i)
                {
                    const auto& s=samples[i];
                    const auto& m=cases.patches[i];
                    if(actual[i].data.reserved0!=s.active) return false;
                    if(!packed)
                    {
                        originalMarks+=s.active;
                        originalHigh+=s.active && m.slab>=32;
                        originalBroken+=s.broken;
                    }
                    activeMarks+=s.active;
                    highMarks+=s.active && m.slab>=32;
                    if(!m.count) continue;
                    if(task[i].references0!=s.ref0 || task[i].references1!=s.ref1 ||
                       task[i].slot0!=cases.tasks[i].slot0 || task[i].slot1!=cases.tasks[i].slot1) return false;
                    auto match=[&](uint32_t id,uint32_t refs)
                    {
                        return id<nb || ranges[b.links[id-nb].tree].references==refs;
                    };
                    if(!match(m.bodyA,s.ref0) || !match(m.bodyB,s.ref1)) return false;
                }
                return true;
            };
            if(!coupled && iter<4)
            {
                // Preserve the four independent reference-factor controls.
                // The final two iterations consume GPU counts in the same submission.
                if(!queue.finish() || !checkCounts() || !queue.begin()) return false;
                for(uint32_t i=0;i<nc;++i)
                {
                    task[i].references0=iter==3?cases.tasks[i].references0:1+i%3;
                    task[i].references1=iter==3?cases.tasks[i].references1:1+i%4;
                }
            }
            const uint32_t split=nc/2;
            const auto solve=[&](uint32_t first,uint32_t count)
            {
                return pass.recordContactIteration(queue.cmd,first,count,elapsed,iter>=2,b.tgs || iter!=0,false);
            };
            if((!packed && (!solve(split,nc-split) || !solve(0,split))) || !queue.finish() ||
               *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
            if((coupled || iter>=4) && !checkCounts()) return false;
            if(coupled)
            {
                const auto plane=pass.bytes(nt,nl,nd,b.local,np,0,true)+nl*(sizeof(SolverLink)+sizeof(SolverFeedback))+nd*sizeof(Vec);
                const auto* output=static_cast<const float*>(extra.scratch.mapped)+plane/4;
                for(size_t k=0;k<referenceLinks.size();++k)
                {
                    float x=output[k],y=referenceLinks[k];
                    if(!std::isfinite(x) || !std::isfinite(y)) return false;
                    if(!mixed && !checkRaw(x,raw[iter-1].planes[k],false)) return false;
                    ++linkValues;
                    if(x==y) continue;
                    linkPeak=std::max(linkPeak,std::abs(x-y));
                    if(++linkDifferences<=8)
                        std::fprintf(stderr,"Coupled links mode %u oblique %d iter %u scalar %zu: %.9g vs CUDA %.9g\n",
                                     mode,int(oblique),iter,k,double(x),double(y));
                }
                for(uint32_t i=0;i<ns;++i)
                {
                    const auto& x=slabs[i];
                    if(x.link0!=UINT32_MAX || x.link1!=UINT32_MAX || x.next0!=UINT32_MAX || x.next1!=UINT32_MAX)
                        return false;
                }
            }
            auto compare=[&](float x,float y,uint32_t i,unsigned j)
            {
                if(!std::isfinite(x) || !std::isfinite(y)) return false;
                ++solvedValues;
                if(x==y) return true;
                if(++solveDifferences<=10)
                    std::fprintf(stderr,"Contact solve %u oblique %d iter %u patch %u slot %u: %.9g vs CUDA %.9g\n",
                                 mode,int(oblique),iter,i,j,double(x),double(y));
                solvePeak=std::max(solvePeak,std::abs(x-y));
                return true;
            };
            if(packed)
            {
                ++poolSteps;
                poolPartitions+=cases.ends.size();
                const Vec x=pool[outBase+id],y=pool[outBase+id+nb],z=pool[outBase+id+2*nb];
                const float a[]={x.x,x.y,x.z,x.w,y.x,y.y};
                const auto& e=expectedBody;
                const float gold[]={e.bottom.x,e.bottom.y,e.bottom.z,e.top.x,e.top.y,e.top.z};
                for(unsigned j=0;j<6;++j) if(!compare(a[j],gold[j],nc,j)) return false;
                if(coupled && !mixed)
                {
                    const Spatial& r=raw[iter-1].velocity;
                    const float control[]={r.bottom.x,r.bottom.y,r.bottom.z,r.top.x,r.top.y,r.top.z};
                    for(unsigned j=0;j<6;++j) if(!checkRaw(a[j],control[j],false)) return false;
                }
                if(y.z!=d.bottom.x || y.w!=d.bottom.y || z.x!=d.bottom.z || z.y!=d.top.x ||
                   z.z!=d.top.y || z.w!=d.top.z) return false;
                if(mixed)
                {
                    if(*static_cast<uint32_t*>(regular.scratch.mapped)) return false;
                    auto velocity=[&](uint32_t at,uint32_t step,const Spatial& delta)
                    {
                        Spatial target;
                        if(!ref.read(reinterpret_cast<char*>(&target),sizeof(target))) return false;
                        const Vec u=pool[at],r=pool[at+step],q=pool[at+2*step];
                        const auto l=target.bottom,w=target.top;
                        const float actualV[]={u.x,u.y,u.z,u.w,r.x,r.y};
                        const float expectedV[]={l.x,l.y,l.z,w.x,w.y,w.z};
                        for(unsigned k=0;k<6;++k) if(!compare(actualV[k],expectedV[k],at,k)) return false;
                        return r.z==delta.bottom.x && r.w==delta.bottom.y && q.x==delta.bottom.z &&
                               q.y==delta.top.x && q.z==delta.top.y && q.w==delta.top.z;
                    };
                    if(!velocity(outBase+id+1,nb,cases.rigid[id+1].displacement)) return false;
                    for(uint32_t i=0;i<slots;++i)
                    {
                        if(cases.firstLane[i]==UINT32_MAX) continue;
                        uint32_t slot=cases.successor[i];
                        if(!velocity(base+96*(slot/32)+slot%32,32,cases.rigid[id+i/cases.groups].displacement)) return false;
                        ++terminalSlots;
                    }
                    for(uint32_t i=0;i<rounds;++i)
                    {
                        float force;
                        if(!ref.read(reinterpret_cast<char*>(&force),sizeof(force)) ||
                           !compare(rowsRigid[i].impulse,force,i,99)) return false;
                        if(force!=0) ++ordinaryActive;
                    }
                }
                else
                {
                    auto packedMatch=[&](uint32_t at,uint32_t owner)
                    {
                        const auto& patch=cases.patches[owner];
                        const auto& dst=samples[owner].result;
                        const auto& expected=patch.bodyA==id?dst.velocity0:dst.velocity1;
                        const auto l=expected.bottom,w=expected.top;
                        const Vec u=pool[at],r=pool[at+32],q=pool[at+64];
                        return u.x==l.x && u.y==l.y && u.z==l.z && u.w==w.x && r.x==w.y && r.y==w.z &&
                               r.z==d.bottom.x && r.w==d.bottom.y && q.x==d.bottom.z &&
                               q.y==d.top.x && q.z==d.top.y && q.w==d.top.z;
                    };
                    std::vector<uint32_t> previous(cases.groups,UINT32_MAX);
                    for(uint32_t i=0;i<nc;++i)
                    {
                        const auto& m=cases.patches[i];
                        if(!m.count || (m.bodyA!=id && m.bodyB!=id)) continue;
                        if(previous[m.slab]!=UINT32_MAX)
                        {
                            if(!packedMatch(192*(i/32)+i%32+(m.bodyA==id?0:96),previous[m.slab])) return false;
                            ++poolEdges;
                        }
                        previous[m.slab]=i;
                    }
                    for(uint32_t i=0;i<cases.groups;++i)
                    {
                        if(previous[i]==UINT32_MAX) continue;
                        uint32_t slot=cases.successor[i];
                        if(!packedMatch(base+96*(slot/32)+slot%32,previous[i])) return false;
                        ++terminalSlots;
                    }
                }
            }
            for(uint32_t i=0;i<nc;++i)
            {
                const auto& h=headers[i].data;
                if(actual[i].data.broken!=samples[i].broken) return false;
                broken+=samples[i].broken;
                ++solves;
                float x[32],y[32];
                std::memcpy(x,solved+i,sizeof(x));
                std::memcpy(y,&samples[i].result,sizeof(y));
                if(coupled && !mixed)
                {
                    const auto& baseline=raw[iter-1].samples[i];
                    const bool exact=iter==1 && i<firstGap;
                    if(actual[i].data.broken!=baseline.broken)
                    {
                        if(exact) return false;
                        ++rawBroken;
                    }
                    float z[32];
                    std::memcpy(z,&baseline.result,sizeof(z));
                    for(unsigned j=0;j<32;++j) if(!checkRaw(x[j],z[j],exact)) return false;
                    for(unsigned j=0;j<h.normalCount+h.frictionCount;++j)
                        if(!checkRaw(data[h.firstRow+j].data.impulse,baseline.forces[j],exact)) return false;
                }
                for(unsigned j=0;j<32;++j) if(!compare(x[j],y[j],i,j)) return false;
                for(unsigned j=0;j<h.normalCount+h.frictionCount;++j)
                    if(!compare(data[h.firstRow+j].data.impulse,samples[i].forces[j],i,j+32)) return false;
            }
        }
        if(coupled)
        {
            if(!mixed && (mode==8 || mode==9))
            {
                const Vec current[]={pool[outBase+id],pool[outBase+id+nb],pool[outBase+id+2*nb]};
                auto reject=[&]()
                {
                    if(!pass.begin()) return false;
                    pass.record(pass.cmd);
                    if(!pass.recordOutputVelocity(pass.cmd) || !pass.recordCoupledContacts(pass.cmd,0,false,true) ||
                       !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)!=BadImpulse) return false;
                    for(unsigned j=0;j<3;++j)
                        if(std::memcmp(&current[j],pool+outBase+id+nb*j,sizeof(Vec))) return false;
                    return true;
                };
                // A live slot cannot be discarded on entry, even for a
                // tree with no pending readers in the first partition.
                slabs[ns-1].link0=0;
                if(!reject() || slabs[ns-1].link0!=0) return false;
                slabs[ns-1].link0=UINT32_MAX;
                // The first reader of partition two cannot claim a slot
                // outside the owning tree's span. Catch it before preview.
                const uint32_t next=cases.ends[0];
                if(cases.patches[next].bodyA>=nb) task[next].slot0=ns;
                else task[next].slot1=ns;
                if(!reject()) return false;
                task[next]=cases.tasks[next];
                for(uint32_t i=0;i<ns;++i) slabs[i]={UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,{},{}};
                if(!pass.begin()) return false;
                pass.record(pass.cmd);
                if(!pass.recordOutputVelocity(pass.cmd) || !pass.recordCoupledContacts(pass.cmd,0,false,true) ||
                   !pass.recordOutputVelocity(pass.cmd) || !pass.finish() ||
                   *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
            }
            return gpu.bind(b,gpu.scratch);
        }
        // Compare every live external slot with the CUDA result before
        // the tree sweep consumes and clears it.
        std::vector<ImpulseSlab> expected(ns,{UINT32_MAX,UINT32_MAX,UINT32_MAX,UINT32_MAX,{},{}});
        for(uint32_t i=0;i<nc;++i)
        {
            const auto& m=cases.patches[i];
            if(!m.count) continue;
            auto assign=[&](uint32_t id,uint32_t slot,bool second,Spatial z)
            {
                if(id<nb) return;
                uint32_t link=id-nb;
                uint32_t local=link-b.trees[b.links[link].tree].first;
                if(second) {expected[slot].link1=local; expected[slot].z1=z; ++selfSlots;}
                else {expected[slot].link0=local; expected[slot].z0=z; ++routed;}
            };
            assign(m.bodyA,task[i].slot0,false,samples[i].result.impulse0);
            assign(m.bodyB,task[i].slot1,task[i].slot0==task[i].slot1,samples[i].result.impulse1);
        }
        // Signed zero is immaterial in both force and torque.
        auto same=[](Spatial x,Spatial y)
        {
            return x.top.x==y.top.x && x.top.y==y.top.y && x.top.z==y.top.z &&
                   x.bottom.x==y.bottom.x && x.bottom.y==y.bottom.y && x.bottom.z==y.bottom.z;
        };
        for(uint32_t i=0;i<ns;++i)
        {
            const auto& x=slabs[i];
            const auto& y=expected[i];
            if(x.link0!=y.link0 || x.link1!=y.link1 || x.next0!=UINT32_MAX || x.next1!=UINT32_MAX ||
               !same(x.z0,y.z0) || !same(x.z1,y.z1)) return false;
        }
        const auto consume=[&]()
        {
            if(!pass.recordExternalImpulses(pass.cmd) || !pass.recordOutputVelocity(pass.cmd) ||
               !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)) return false;
            for(uint32_t i=0;i<ns;++i)
                if(slabs[i].link0!=UINT32_MAX || slabs[i].link1!=UINT32_MAX ||
                   !same(slabs[i].z0,{}) || !same(slabs[i].z1,{})) return false;
            return true;
        };
        if(!pass.begin() || !consume()) return false;
        if(mode==0 || mode==1)
        {
            const auto plane=pass.bytes(nt,nl,nd,b.local,np,0,true)+nl*(sizeof(SolverLink)+sizeof(SolverFeedback))+nd*sizeof(Vec);
            const auto* published=static_cast<const unsigned char*>(extra.scratch.mapped)+plane;
            // Feed the same reducer from CUDA's impulses. Confirm the solver's
            // output reaches the identical set of published link velocities.
            std::vector<unsigned char> snapshot(published,published+2*nl*sizeof(Vec));
            std::memcpy(slabs,expected.data(),ns*sizeof(ImpulseSlab));
            if(!pass.begin()) return false;
            pass.record(pass.cmd);
            if(!pass.recordOutputVelocity(pass.cmd) || !consume() ||
               std::memcmp(snapshot.data(),published,snapshot.size())) return false;
            if(!pass.begin()) return false;
            pass.record(pass.cmd);
            if(!pass.recordOutputVelocity(pass.cmd) ||
               !pass.recordContactIteration(pass.cmd,0,nc,b.stepDt*3,true,true,true) ||
               !consume()) return false;
            // Compare single submission with a split at the solver/reducer boundary.
            snapshot.assign(published,published+2*nl*sizeof(Vec));
            if(!pass.begin()) return false;
            pass.record(pass.cmd);
            if(!pass.recordOutputVelocity(pass.cmd) ||
               !pass.recordContactIteration(pass.cmd,0,nc,b.stepDt*3,true,true,true) ||
               !pass.finish() || !pass.begin() || !consume() ||
               std::memcmp(snapshot.data(),published,snapshot.size())) return false;
            auto reject=[&](uint32_t status)
            {
                if(!pass.begin()) return false;
                pass.record(pass.cmd);
                std::memset(solved,0xfe,nc*sizeof(ContactResult));
                if(!pass.recordOutputVelocity(pass.cmd) ||
                   !pass.recordContactIteration(pass.cmd,0,nc,0,false,true,true) || !pass.finish() ||
                   *static_cast<const uint32_t*>(extra.scratch.mapped)!=status) return false;
                const auto* dst=reinterpret_cast<const unsigned char*>(solved);
                if(!std::all_of(dst,dst+nc*sizeof(ContactResult),[](unsigned char x){return x==0xfe;})) return false;
                for(uint32_t i=0;i<ns;++i)
                    if(slabs[i].link0!=UINT32_MAX || slabs[i].link1!=UINT32_MAX) return false;
                return true;
            };
            auto rejectMask=[&](bool clear)
            {
                const std::vector<uint32_t> original(mask,mask+maskBytes/4);
                const std::vector<ContactTask> tasks(task,task+nc);
                const std::vector<ImpulseRange> spans(ranges,ranges+nt);
                if(!pass.begin()) return false;
                pass.record(pass.cmd);
                if(!pass.recordOutputVelocity(pass.cmd) ||
                   !pass.recordContactReferences(pass.cmd,0,false,clear) || !pass.finish()) return false;
                return *static_cast<const uint32_t*>(extra.scratch.mapped)==BadContact &&
                    !std::memcmp(mask,original.data(),maskBytes) &&
                    !std::memcmp(task,tasks.data(),nc*sizeof(ContactTask)) &&
                    !std::memcmp(ranges,spans.data(),nt*sizeof(ImpulseRange));
            };
            auto* stream=reinterpret_cast<physx::vk::TgsManifold*>(input+nb*sizeof(physx::vk::TgsPrepBody)+nl*sizeof(LinkContact));
            // Both dynamic endpoints now own the same slab in one partition.
            stream[6].slab=stream[1].slab;
            if(!extra.dispatch(BadContact)) return false;
            stream[6]=cases.patches[6];
            auto* bodies=reinterpret_cast<physx::vk::TgsPrepBody*>(input);
            bodies[id].kinematic=1;
            if(!extra.dispatch(BadContact)) return false;
            bodies[id]=cases.bodies[id];
            const Vec previous=pool[outBase+id];
            pool[outBase+id].w=std::numeric_limits<float>::infinity();
            if(!pass.begin()) return false;
            pass.record(pass.cmd);
            if(!pass.recordOutputVelocity(pass.cmd) || !pass.recordRigidContacts(pass.cmd,0,false,true,false) ||
               !pass.finish() || *static_cast<const uint32_t*>(extra.scratch.mapped)!=BadNumber ||
               !std::isinf(pool[outBase+id].w)) return false;
            pool[outBase+id]=previous;
            stream[1].slab=cases.groups;
            if(!rejectMask(true)) return false;
            stream[1]=cases.patches[1];
            mask[maskBytes/4-1]|=0x80000000u; // 37 and 65 groups both leave a partial final word.
            if(!rejectMask(false)) return false;
            task[1].references0=0;
            if(!reject(BadContact)) return false;
            task[1]=cases.tasks[1];
            task[1].slot1=ns;
            if(!reject(BadImpulse)) return false;
            task[1]=cases.tasks[1];
            // Patches 1 and 2 address different links on the same tree.
            task[2].slot0=task[1].slot1;
            if(!reject(BadImpulse)) return false;
            task[2]=cases.tasks[2];
        }
        return gpu.bind(b,gpu.scratch);
    }
    bool reportMixed() const
    {
        std::printf("Mixed contact feedback: %zu schedules, %zu steps, %zu partitions, %zu nonzero rigid impulses, %zu terminal, %zu extended patches, %zu broken, %zu/%zu differences, max %.9g\n",
                    schedules,poolSteps,poolPartitions,ordinaryActive,terminalSlots,solves,broken,solveDifferences,solvedValues,double(solvePeak));
        std::printf("Mixed link output: %zu/%zu differences, max %.9g, %zu active, %zu high, %zu words\n",
                    linkDifferences,linkValues,double(linkPeak),activeMarks,highMarks,maskWords);
        return !different && !solveDifferences && !linkDifferences && poolSteps==28 &&
               poolPartitions==518 && ordinaryActive==237 && terminalSlots==798 && solves==21784 &&
               broken==10963 && solvedValues==832106 && linkValues==273856 && activeMarks==14625 &&
               highMarks==3828 && maskWords==896 && schedules==24;
    }
    bool reportCoupled() const
    {
        std::printf("Coupled contact feedback: %zu steps, %zu partitions, %zu forwarded, %zu terminal, %zu patches, %zu broken, %zu/%zu differences, max %.9g\n",
                    poolSteps,poolPartitions,poolEdges,terminalSlots,solves,broken,solveDifferences,solvedValues,double(solvePeak));
        std::printf("Coupled link output: %zu/%zu differences, max %.9g, %zu active, %zu high, %zu words\n",
                    linkDifferences,linkValues,double(linkPeak),activeMarks,highMarks,maskWords);
        std::printf("Coupled raw SDK: %zu/%zu differences, max %.9g, %zu broken changes, %zu pre-gap equal\n",
                    rawDifferences,rawValues,double(rawPeak),rawBroken,preGap);
        return !different && !solveDifferences && !linkDifferences && poolSteps==28 &&
               poolPartitions==518 && poolEdges==3626 && terminalSlots==630 && solves==21784 && broken==10953 &&
               activeMarks==14625 && highMarks==3830 && maskWords==840 &&
               solvedValues==826632 && linkValues==273856 && rawValues==solvedValues+linkValues && preGap>0;
    }
    bool report() const
    {
        std::printf("Articulation rigid pool: %zu steps, %zu partitions, %zu forwarded lanes, %zu terminal slots\n",poolSteps,poolPartitions,poolEdges,terminalSlots);
        std::printf("Articulation contact masks: %zu active, %zu above 31, %zu words\n",activeMarks,highMarks,maskWords);
        std::printf("Articulation contact routing: %zu slots, %zu self pairs\n",routed,selfSlots);
        std::printf("Articulation contact solve: %zu patches, %zu broken, %zu/%zu differences, max %.9g\n",
                    solves,broken,solveDifferences,solvedValues,double(solvePeak));
        std::printf("Articulation contact prep: %zu patches, %zu points, %zu friction, %zu torsion, %zu/%zu differences, max %.9g\n",
                    patches,points,friction,torsion,different,values,double(peak));
        return poolSteps==64 && poolPartitions==1632 && poolEdges==28930 && terminalSlots==1146 &&
               originalMarks==243249 && originalHigh==76625 && originalBroken==197498 &&
               activeMarks==315219 && highMarks==98991 && maskWords==97408 &&
               routed==91176 && selfSlots==14076 && solves==616608 && broken==267505 &&
               solvedValues==23369376 && !solveDifferences && patches==77076 && points==300584 &&
               friction==154108 && torsion==3732 && values==16399968 && !different;
    }
};

struct ImpulseTrace
{
    size_t values=0,errors=0,slots=0,pairs=0,active=0,padded=0;
    bool run(unsigned mode,DeviceBatch& gpu,const Batch& b,std::istream& ref,size_t baseBytes,
             size_t motionOffset,size_t motionBytes,size_t stateBytes,std::vector<float>& reference)
    {
        auto& pass=gpu.pass;
        const auto* raw=static_cast<const float*>(gpu.scratch.mapped);
        if(pass.recordExternalImpulses(pass.cmd)) return false;
        for(unsigned round=0;round<SlabCases::rounds;++round)
        {
            SlabCases batch(b,round);
            const size_t head=batch.spans.size()*sizeof(ImpulseRange),body=batch.slots.size()*sizeof(ImpulseSlab);
            const uint32_t count=uint32_t(batch.slots.size());
            slots+=count;
            padded+=size_t(batch.width)*b.trees.size();
            DeviceBatch extra(pass);
            if(!extra.joints.create(pass.ctx,head+body,true) ||
               !extra.queries.create(pass.ctx,head+body,false)) return false;
            auto bind=[&](const physx::vk::Buffer* input,uint32_t capacity,bool solve=true)
            {
                physx::vk::ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,solve};
                setup.externalImpulses=input;
                setup.slabs=capacity;
                return pass.prepare(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                    b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,gpu.scratch,
                    &gpu.queries,uint32_t(b.requests.size()),b.pathCells,&setup);
            };
            auto small=extra.queries;
            --small.size;
            if(bind(nullptr,count) || bind(&extra.queries,0) || bind(&gpu.scratch,count) ||
               bind(&small,count) || bind(&extra.queries,count,false) || !bind(&extra.queries,count)) return false;

            auto* bytes=static_cast<unsigned char*>(extra.joints.mapped);
            auto submit=[&](bool malformed)
            {
                std::memcpy(bytes,batch.spans.data(),head);
                std::memcpy(bytes+head,batch.slots.data(),body);
                if(!pass.begin()) return false;
                const VkBufferCopy copy={0,0,head+body};
                vkCmdCopyBuffer(pass.cmd,extra.joints.handle,extra.queries.handle,1,&copy);
                if(!malformed && !round && !pass.recordIteration(pass.cmd,b.iterations.back())) return false;
                if(!pass.recordExternalImpulses(pass.cmd) || !pass.recordExternalImpulses(pass.cmd)) return false;
                VkMemoryBarrier barrier={};
                barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
                vkCmdCopyBuffer(pass.cmd,extra.queries.handle,extra.joints.handle,1,&copy);
                if(!pass.finish() || *static_cast<uint32_t*>(gpu.scratch.mapped)!=(malformed?uint32_t(BadImpulse):0u))
                    return false;
                return !std::memcmp(bytes,batch.spans.data(),head) &&
                       (!malformed || !std::memcmp(bytes+head,batch.slots.data(),body));
            };
            if(mode==11 && !round)
            {
                // An invalid entry in the last tree must leave every other
                // tree's pending slots and solver state untouched.
                const auto state=std::vector<float>(raw+baseBytes/4,raw+(baseBytes+stateBytes)/4);
                auto reject=[&]()
                {
                    if(!submit(true) || std::memcmp(state.data(),raw+baseBytes/4,stateBytes)) return false;
                    *static_cast<uint32_t*>(gpu.scratch.mapped)=0;
                    return true;
                };
                auto& span=batch.spans.back();
                auto& slot=batch.slots[batch.spans[1].first];
                ++span.first;
                if(!reject()) return false;
                --span.first;
                span.references=span.count+1;
                if(!reject()) return false;
                span.references=0;
                const auto prior=slot;
                slot.link1=b.trees[1].count;
                if(!reject()) return false;
                slot.link1=slot.link0;
                if(!reject()) return false;
                slot=prior;
                slot.z1.bottom.z=std::numeric_limits<float>::quiet_NaN();
                if(!reject()) return false;
                slot=prior;
            }
            if(!submit(false)) return false;
            for(auto& slot:batch.slots)
            {
                if(slot.link0!=UINT32_MAX || slot.link1!=UINT32_MAX) ++active;
                if(slot.link0!=UINT32_MAX && slot.link1!=UINT32_MAX) ++pairs;
                slot={};
                slot.link0=slot.link1=UINT32_MAX;
            }
            if(std::memcmp(bytes+head,batch.slots.data(),body)) return false;
            auto check=[&](unsigned read)
            {
                const size_t n=read?reference.size():stateBytes/4;
                if(!ref.read(reinterpret_cast<char*>(reference.data()),n*4)) return false;
                for(size_t i=0;i<n;++i)
                {
                    const size_t at=!read?baseBytes+i*4:i*4<motionBytes?motionOffset+i*4:baseBytes+i*4-motionBytes;
                    const float x=raw[at/4],y=reference[i];
                    if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
                    {
                        if(++errors<=10) std::fprintf(stderr,"External mode %u round %u read %u slot %zu: %.9g vs CUDA %.9g\n",
                                                     mode,round,read,i,double(x),double(y));
                    }
                    ++values;
                }
                return true;
            };
            if(!check(0)) return false;
            if(!round) continue;
            for(unsigned read=1;read<=2;++read)
            {
                if(!pass.begin() || (round==1 && read==1 && !pass.recordIteration(pass.cmd,b.iterations.back())) ||
                   !pass.recordOutputVelocity(pass.cmd) || !pass.finish() ||
                   *static_cast<uint32_t*>(gpu.scratch.mapped) || !check(read)) return false;
            }
        }
        return gpu.bind(b,gpu.scratch);
    }
};

struct PartitionTrace
{
    size_t values=0,errors=0,gaps=0,held=0,readers=0,changes=0;
    bool run(unsigned mode,DeviceBatch& gpu,const Batch& b,std::istream& ref,size_t baseBytes,
             size_t motionOffset,size_t motionBytes,size_t stateBytes,std::vector<float>& reference)
    {
        PartitionCases batch(b);
        auto& pass=gpu.pass;
        if(pass.recordPartitionVelocities(pass.cmd)) return false;
        const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
        const uint32_t count=uint32_t(batch.slots[0].size());
        const size_t head=nt*sizeof(ImpulseRange),body=count*sizeof(ImpulseSlab),bytes=head+body;
        const size_t plane=baseBytes+stateBytes+nl*sizeof(SolverFeedback);
        const size_t stack=plane+4*nl*sizeof(Vec)+nt*sizeof(Tree);
        const size_t capture=stack+5*nl*sizeof(Vec);
        const unsigned rounds=batch.rounds;
        DeviceBatch extra(pass);
        if(capture>gpu.scratch.size ||
           !extra.queries.create(pass.ctx,bytes,false) ||
           !extra.joints.create(pass.ctx,rounds*bytes,true) ||
           !extra.dofs.create(pass.ctx,rounds*bytes,true) ||
           !extra.scratch.create(pass.ctx,(rounds+2)*capture,true)) return false;
        physx::vk::ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true};
        setup.externalImpulses=&extra.queries;
        setup.slabs=count;
        if(!pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,gpu.scratch,
                         &gpu.queries,uint32_t(b.requests.size()),b.pathCells,&setup)) return false;
        auto* upload=static_cast<unsigned char*>(extra.joints.mapped);
        auto* result=static_cast<const unsigned char*>(extra.scratch.mapped);
        for(unsigned r=0;r<rounds;++r)
        {
            // No solver writes during the gap. Keep the pending endpoint
            // values and supply just the new readers on the next transition.
            for(uint32_t a=0;a<nt;++a)
            {
                if(!batch.gap(a,r)) continue;
                const auto& span=batch.spans[a];
                for(uint32_t s=span.first;s<span.first+span.count;++s)
                {
                    auto& slot=batch.slots[r][s];
                    const auto prior=batch.slots[r-1][s];
                    slot.link0=prior.link0;
                    slot.link1=prior.link1;
                    slot.z0=prior.z0;
                    slot.z1=prior.z1;
                }
            }
            std::memcpy(upload+r*bytes,batch.spans.data(),head);
            std::memcpy(upload+r*bytes+head,batch.slots[r].data(),body);
        }
        auto copy=[&](const physx::vk::Buffer& from,size_t src,const physx::vk::Buffer& to,size_t dst,size_t size)
        {
            const VkBufferCopy region={src,dst,size};
            vkCmdCopyBuffer(pass.cmd,from.handle,to.handle,1,&region);
        };
        auto barrier=[&]()
        {
            VkMemoryBarrier memory={};
            memory.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            memory.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
            memory.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&memory,0,nullptr,0,nullptr);
        };
        const auto* initial=static_cast<const unsigned char*>(gpu.scratch.mapped);
        const auto* initialPlanes=reinterpret_cast<const Vec*>(initial+plane);
        std::vector<Vec> expectedPlanes(initialPlanes,initialPlanes+(b.tgs?4:2)*nl);
        const std::vector<unsigned char> unconstrained(initial+motionOffset,initial+motionOffset+motionBytes);
        // One submission covers every partition, terminal reduction and
        // both velocity exports. Snapshot in-stream without a host wait.
        if(!pass.begin()) return false;
        for(unsigned r=0;r<rounds+2;++r)
        {
            if(r<rounds)
            {
                if(r) barrier();
                copy(extra.joints,r*bytes,extra.queries,0,bytes);
                if(r+1<rounds?!pass.recordPartitionVelocities(pass.cmd):!pass.recordExternalImpulses(pass.cmd))
                    return false;
            }
            else if(!pass.recordOutputVelocity(pass.cmd)) return false;
            barrier();
            if(r<rounds) copy(extra.queries,0,extra.dofs,r*bytes,bytes);
            copy(gpu.scratch,0,extra.scratch,r*capture,capture);
        }
        if(!pass.finish()) return false;
        std::vector<uint32_t> holding(nt),prior(nt,UINT32_MAX);
        for(unsigned r=0;r<rounds+2;++r)
        {
            const auto* raw=result+r*capture;
            if(*reinterpret_cast<const uint32_t*>(raw)) return false;
            auto check=[&](const float* x,const float* y,size_t size,const char* field)
            {
                for(size_t j=0;j<size;++j)
                    if(!std::isfinite(x[j]) || !std::isfinite(y[j]) || x[j]!=y[j])
                    {
                        if(++errors<=12) std::fprintf(stderr,"Partition mode %u round %u %s slot %zu: %.9g vs CUDA %.9g\n",
                            mode,r,field,j,double(x[j]),double(y[j]));
                    }
                values+=size;
            };
            const bool output=r>=rounds;
            const size_t n=output?reference.size()*4:stateBytes;
            if(!ref.read(reinterpret_cast<char*>(reference.data()),n)) return false;
            if(output) check(reinterpret_cast<const float*>(raw+motionOffset),reference.data(),motionBytes/4,"motion");
            const size_t start=output?motionBytes:0;
            check(reinterpret_cast<const float*>(raw+baseBytes),reference.data()+start/4,(n-start)/4,"state");
            if(output) continue;
            if(std::memcmp(raw+motionOffset,unconstrained.data(),motionBytes)) return false;
            const bool preview=r+1<rounds;
            if(preview && !ref.read(reinterpret_cast<char*>(holding.data()),nt*4)) return false;
            const auto* planes=reinterpret_cast<const Vec*>(raw+plane);
            const auto* frames=reinterpret_cast<const uint32_t*>(raw+stack);
            const auto* consumed=static_cast<const unsigned char*>(extra.dofs.mapped)+r*bytes;
            if(std::memcmp(consumed,batch.spans.data(),head)) return false;
            std::vector<Spatial> samples;
            for(uint32_t a=0;a<nt;++a)
            {
                const auto& span=batch.spans[a];
                const uint32_t first=b.trees[a].first;
                const uint32_t dirty=frames[first*20+2];
                const bool skipped=preview && batch.gap(a,r+1);
                if(skipped)
                {
                    if(holding[a]!=UINT32_MAX || dirty!=0x80000000u) return false;
                    ++gaps;
                    continue;
                }
                if(preview)
                {
                    const uint32_t link=holding[a];
                    if(link>=b.trees[a].count || dirty!=link+2)
                    {
                        std::fprintf(stderr,"Partition mode %u round %u tree %u tag %u CUDA link %u\n",mode,r,a,dirty,link);
                        return false;
                    }
                    if(prior[a]!=UINT32_MAX && prior[a]!=link) ++changes;
                    prior[a]=link;
                    if(link) ++held;
                    Spatial impulse;
                    std::memcpy(&impulse,frames+20*(first+link)+12,sizeof(impulse));
                    samples.push_back(impulse);
                }
                else if(dirty!=1) return false;
                for(uint32_t s=span.first;s<span.first+span.count;++s)
                {
                    auto& slot=batch.slots[r][s];
                    slot.link0=slot.link1=UINT32_MAX;
                    slot.z0=slot.z1={};
                    if(!preview) continue;
                    for(uint32_t i:{slot.next0,slot.next1})
                    {
                        if(i==UINT32_MAX) continue;
                        ++readers;
                        expectedPlanes[first+i]=planes[first+i];
                        expectedPlanes[nl+first+i]=planes[nl+first+i];
                        samples.push_back({planes[nl+first+i],planes[first+i]});
                        if(b.tgs) samples.push_back({planes[3*nl+first+i],planes[2*nl+first+i]});
                    }
                }
            }
            if(std::memcmp(planes,expectedPlanes.data(),expectedPlanes.size()*sizeof(Vec)) ||
               std::memcmp(consumed+head,batch.slots[r].data(),body)) return false;
            if(!preview) continue;
            std::vector<float> expected(samples.size()*sizeof(Spatial)/4);
            if(!ref.read(reinterpret_cast<char*>(expected.data()),expected.size()*4)) return false;
            check(reinterpret_cast<const float*>(samples.data()),expected.data(),expected.size(),"preview");
        }
        if(mode==11 || mode==12)
        {
            // Start a fresh batch for each negative test. An invalid
            // reader on the final tree cannot consume earlier valid slots.
            auto* slot=reinterpret_cast<ImpulseSlab*>(upload+head);
            auto& last=slot[batch.spans.back().first];
            const auto good=last;
            for(unsigned test=0;test<8;++test)
            {
                last=good;
                if(test>=6)
                    for(uint32_t i=0;i<count;++i) slot[i].next0=slot[i].next1=UINT32_MAX;
                if(test==0) last.next1=b.trees.back().count;
                if(!pass.begin()) return false;
                pass.record(pass.cmd);
                if(!pass.recordOutputVelocity(pass.cmd)) return false;
                copy(extra.joints,0,extra.queries,0,bytes);
                if(test==1 && !pass.recordIteration(pass.cmd,b.iterations.back())) return false;
                if(!pass.recordPartitionVelocities(pass.cmd)) return false;
                if((test==2 || test==6) && !pass.recordOutputVelocity(pass.cmd)) return false;
                if(test==7)
                {
                    // Simulate a producer that loses a skipped tree's
                    // endpoints before the final sweep.
                    barrier();
                    vkCmdFillBuffer(pass.cmd,extra.queries.handle,head,8,UINT32_MAX);
                    if(!pass.recordExternalImpulses(pass.cmd)) return false;
                }
                if(test==3 && !pass.recordIteration(pass.cmd,b.iterations.back())) return false;
                if(test==4 && !(b.tgs?pass.recordSubstepForces(pass.cmd):pass.recordSaveVelocity(pass.cmd))) return false;
                if(test==5 && (!pass.recordExternalImpulses(pass.cmd) || !pass.recordOutputVelocity(pass.cmd))) return false;
                barrier();
                copy(extra.queries,0,extra.dofs,0,bytes);
                const uint32_t expected=(test==0 || test==7)?uint32_t(BadImpulse):test==5?0u:uint32_t(BadSequence);
                if(!pass.finish() || *static_cast<const uint32_t*>(gpu.scratch.mapped)!=expected ||
                   (test<=1 && std::memcmp(upload,extra.dofs.mapped,bytes))) return false;
            }
        }
        return gpu.bind(b,gpu.scratch);
    }
};

// Exercise the entire Px1DConstraint capacity, including a degenerate
// row. Solver storage is disjoint even if raw inputs are out of order.
static bool validateLinkJoints(DeviceBatch& gpu,const Batch& b)
{
    using namespace physx::vk;
    auto& pass=gpu.pass;
    DeviceBatch batch(pass);
    constexpr uint32_t count=2,rows=21;
    const uint32_t nt=uint32_t(b.trees.size()),nl=uint32_t(b.links.size()),nd=uint32_t(b.dofs.size());
    const uint32_t pairs=uint32_t(b.requests.size());
    const auto head=pass.bytes(nt,nl,nd,b.local,pairs,b.pathCells,true,true,true);
    const auto tail=pass.contactBytes(count,count,nl,0,rows);
    const auto bytes=pass.contactInputBytes(nl,1,count,count);
    if(!batch.joints.create(pass.ctx,bytes,true) || !batch.banks.create(pass.ctx,count*sizeof(TgsFrictionCache),true) ||
       !batch.scratch.create(pass.ctx,head+tail,true) ||
       !batch.queries.create(pass.ctx,count*sizeof(TgsJointInput)+rows*sizeof(physx::Px1DConstraint),true)) return false;
    std::memset(batch.joints.mapped,0,size_t(bytes));
    std::memset(batch.queries.mapped,0,size_t(batch.queries.size));
    auto* world=static_cast<TgsPrepBody*>(batch.joints.mapped);
    world->rotation.w=1;
    auto* patches=reinterpret_cast<TgsManifold*>(reinterpret_cast<LinkContact*>(world+1)+nl);
    auto* jobs=static_cast<TgsJointInput*>(batch.queries.mapped);
    auto* input=reinterpret_cast<physx::Px1DConstraint*>(jobs+count);
    for(uint32_t i=0;i<count;++i)
    {
        auto& m=patches[i];
        m.bodyA=1;
        m.partition=UINT32_MAX;
        m.flags=TgsJointHeader::Joint;
        m.firstPoint=m.jointIndex=i;
        m.firstRow=i*20;
        m.count=i?1:20;
        jobs[i]={{0,0,0,100},{0,0,0,100},{1,1,1,1},1-i,m.count,0,i};
    }
    for(uint32_t j=0;j<rows;++j)
    {
        auto& row=input[j];
        row.linear0=physx::PxVec3(j==1?0.f:float(j+1),0,0);
        row.solveHint=physx::PxU16(j%4);
        row.minImpulse=-10;
        row.maxImpulse=10;
    }
    JointStream stream={batch.queries,batch.joints,count,rows,b.gravityDt.w,1.f/b.stepDt,1.f,.7f};
    ArticulationInertia::ContactHistory history={batch.banks,0,0,0,0,0,0,.02f,.025f};
    ArticulationInertia::ContactSetup contacts={batch.joints,1,count,count,-.5f,.75f};
    contacts.pointStride=1;
    contacts.staticCount=count;
    contacts.history=&history;
    contacts.joints=&stream;
    ArticulationInertia::JointSetup setup={gpu.joints,b.stepDt,b.tgs,true,true};
    setup.contacts=&contacts;
    const auto bind=[&]() {
        return pass.prepare(nt,nl,nd,b.gravityDt,b.substeps,b.local,gpu.ranges,gpu.links,gpu.dofs,batch.scratch,
                            &gpu.queries,pairs,b.pathCells,&setup);
    };
    --batch.scratch.size;
    if(bind()) return false;
    ++batch.scratch.size;
    --batch.queries.size;
    if(bind()) return false;
    ++batch.queries.size;
    if(!bind() || !batch.dispatch(0)) return false;
    auto* base=static_cast<unsigned char*>(batch.scratch.mapped);
    const auto* h=reinterpret_cast<const ContactPatch*>(base+head);
    if(h[0].data.outB!=19 || h[1].data.outB!=1 || h[1].data.firstRow-h[0].data.firstRow!=220) return false;
    uint32_t k=0;
    for(unsigned hint=0;hint<4;++hint)
        for(unsigned j=2;j<=20;++j)
            if(j%4==hint && reinterpret_cast<const Vec*>(base)[h[0].data.firstRow+11*k++].x!=float(j+1)) return false;
    const auto reject=[&]() {
        std::memset(base+head,0x5a,size_t(tail));
        return batch.dispatch(BadContact) &&
               std::all_of(base+head,base+head+tail,[](unsigned char v) { return v==0x5a; });
    };
    patches[1].firstRow=19;
    if(!reject()) return false;
    patches[1].firstRow=20;
    jobs[1].reserved=UINT32_MAX;
    if(!reject()) return false;
    jobs[1].reserved=1;
    jobs[0].first=2;
    if(!reject()) return false;
    jobs[0].first=1;
    jobs[0].count=patches[0].count=21;
    if(!reject()) return false;
    jobs[0].count=patches[0].count=20;
    input[7].linear0.x=std::numeric_limits<float>::quiet_NaN();
    if(!reject()) return false;
    input[7].linear0.x=8;
    input[3].maxImpulse=-11;
    if(!reject()) return false;
    input[3].maxImpulse=10;
    if(!batch.dispatch(0)) return false;
    std::printf("Link joint %s: 20 rows, stable hints, 1 degenerate, 8 faults rejected before row writes\n",b.tgs?"TGS":"PGS");
    return true;
}

inline bool run(physx::vk::Context& ctx,std::istream& ref)
{
    physx::vk::ArticulationInertia pass(ctx);
    if(!pass.init()) return false;
    uint32_t compared=0,different=0,links=0,trees=0,bad=0,pairs=0,path=0,cells=0,padded=0;
    uint32_t rows=0,singular=0;
    float maxError=0;
    uint32_t solved=0,sweeps=0,solveBad=0,nonfinite=0;
    uint32_t exported=0,outputBad=0,reads=0;
    uint32_t tracePhases=0,traceValues=0,traceBad=0;
    uint32_t stepPhases=0,stepValues=0,stepBad=0;
    FrameTrace trajectory;
    InternalContactTrace staticTrace,selfTrace,fixedStatic,fixedSelf;
    ContactTrace contactTrace,coupledTrace,mixedTrace;
    physx::vk::TgsBodies mixedSolver(ctx);
    if(!mixedSolver.init()) return false;
    ImpulseTrace external;
    PartitionTrace partitionTrace;
    uint32_t wrapped=0,unwrapped=0;
    float peakRest=0;
    for(unsigned mode=0;mode<batchCount;++mode)
    {
        Batch b(mode);
        DeviceBatch gpu(pass);
        if(!gpu.init(b) || !gpu.bind(b,gpu.scratch) || !gpu.dispatch(0)) return false;
        if(!b.controls.empty() && !gpu.withoutPairs(b)) return false;
        if((mode==0 || mode==4) && !gpu.invalid(b)) return false;
        if((mode==10 || mode==11) && (!validateLinkJoints(gpu,b) || !gpu.bind(b,gpu.scratch))) return false;
        if(mode==11 && (!gpu.invalidStep(b) || !gpu.mimicGuards(b) || !gpu.tendonGuards(b))) return false;
        const size_t baseBytes=size_t(pass.bytes(uint32_t(b.trees.size()),uint32_t(b.links.size()),uint32_t(b.dofs.size()),
                                               b.local,uint32_t(b.requests.size()),0,true));
        const size_t stateBytes=b.links.size()*sizeof(SolverLink)+b.dofs.size()*sizeof(Vec);
        const size_t resultBytes=baseBytes+stateBytes;
        pairs+=uint32_t(b.requests.size());
        path=std::max(path,b.maxPath);
        cells+=b.pathCells;
        padded+=uint32_t(b.requests.size())*b.maxPath;
        const size_t n=(baseBytes-16)/4;
        std::vector<float> expected(n);
        if(!ref.read(reinterpret_cast<char*>(expected.data()),n*4)) return false;
        for(bool oblique:{false,true})
            if(!contactTrace.run(mode,gpu,b,ref,oblique) ||
               (b.trees.size()==12 && (!coupledTrace.run(mode,gpu,b,ref,oblique,true) ||
                                       !mixedTrace.run(mode,gpu,b,ref,oblique,true,&mixedSolver))))
            {
                std::fprintf(stderr,"Contact trace failed mode %u oblique %d\n",mode,int(oblique));
                return false;
            }
        if(b.trees.size()==12 && b.finalize)
            for(bool self:{false,true})
                for(bool oblique:{false,true})
                {
                    const auto start=ref.tellg();
                    if(!(self?selfTrace:staticTrace).run(mode,gpu,b,ref,oblique,self)) return false;
                    const auto end=ref.tellg();
                    if(!ref.seekg(start) || !(self?fixedSelf:fixedStatic).run(mode,gpu,b,ref,oblique,self,true) ||
                       ref.tellg()!=end) return false;
                }
        std::vector<float> expectedState(stateBytes/4),unmodified;
        if(b.guarded)
        {
            unmodified.resize(expectedState.size()*b.iterations.size());
            if(!ref.read(reinterpret_cast<char*>(unmodified.data()),stateBytes*b.iterations.size())) return false;
        }
        for(size_t k=0;k<b.iterations.size();++k)
        {
            if(!pass.begin() || !pass.recordIteration(pass.cmd,b.iterations[k]) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped)) return false;
            if(!ref.read(reinterpret_cast<char*>(expectedState.data()),stateBytes)) return false;
            const auto* state=static_cast<const float*>(gpu.scratch.mapped)+baseBytes/4;
            ++sweeps;
            for(size_t j=0;j<expectedState.size();++j)
            {
                float x=state[j],y=expectedState[j];
                if(b.guarded)
                {
                    const float raw=unmodified[k*expectedState.size()+j];
                    const size_t axis=b.links.size()*sizeof(SolverLink)/4;
                    // Only the fixed base and its one prismatic child in tree 1
                    // have a singular reciprocal. Every finite value remains a gate.
                    if(!std::isfinite(raw))
                    {
                        const auto& tree=b.trees[1];
                        const size_t link=j/(sizeof(SolverLink)/4);
                        if(!(j<axis && link>=tree.first && link<tree.first+tree.count) &&
                           !(j>=axis && (j-axis)/4==tree.dof)) return false;
                        ++nonfinite;
                    }
                    else if(x!=raw) return false;
                }
                if(mode>=10) peakRest=std::max(peakRest,std::abs(x));
                if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
                {
                    if(++solveBad<=12) std::fprintf(stderr,"Solver mode %u pass %zu slot %zu: %.9g vs CUDA %.9g\n",mode,k,j,double(x),double(y));
                }
                ++solved;
            }
        }
        const auto* result=static_cast<const float*>(gpu.scratch.mapped)+4;
        const size_t rowStart=n-b.controls.size()*sizeof(JointRow)/4;
        rows+=uint32_t(b.controls.size());
        for(size_t i=0;i<n;++i)
        {
            const float x=result[i],y=expected[i];
            // Fixed base and zero axial response with no CFM: the SDK's unguarded
            // reciprocal is infinite. Require both deltas and the guarded result to be zero.
            if((mode==8 || mode==9) && i==rowStart+33 && std::isinf(y) && y>0 && x==0 &&
               expected[i-1]==0 && result[i-1]==0 &&
               std::all_of(result+i-17,result+i-1,[](float v){return v==0;}))
            {
                ++singular;
                continue;
            }
            const float error=std::abs(x-y)/std::max(1.f,std::abs(y));
            if(x!=y) ++different;
            maxError=std::max(maxError,error);
            if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
            {
                if(++bad<=12)
                    std::fprintf(stderr,"Inertia mode %u slot %zu: %.9g vs CUDA %.9g\n",mode,i,double(x),double(y));
            }
        }
        const size_t linkCount=b.links.size(),dofCount=b.dofs.size();
        const size_t motionBytes=linkCount*sizeof(Acceleration)+dofCount*sizeof(Vec);
        const size_t motionOffset=baseBytes-dofCount*sizeof(JointRow)-b.requests.size()*sizeof(SelfDelta)
                                 -linkCount*sizeof(Response)-motionBytes;
        const size_t feedbackBytes=linkCount*sizeof(SolverFeedback);
        const size_t planeBytes=(b.tgs?4:2)*linkCount*sizeof(Vec);
        const size_t exportedBytes=resultBytes+feedbackBytes+planeBytes;
        const bool resident=mode==0 || mode==4 || mode==8 || mode==13 || mode==14;
        std::vector<unsigned char> prior(resident?resultBytes:0);
        if(resident) std::memcpy(prior.data(),gpu.scratch.mapped,resultBytes);
        std::vector<float> reference((motionBytes+stateBytes+feedbackBytes+planeBytes)/4);
        for(unsigned read=0;read<b.velocityReads;++read)
        {
            // Poison the export area on every call, even the clean read.
            auto* raw=static_cast<unsigned char*>(gpu.scratch.mapped);
            std::memset(raw+resultBytes+feedbackBytes,0xff,planeBytes);
            if(!pass.begin() || (read==2 && !pass.recordIteration(pass.cmd,b.iterations.back())) ||
               !pass.recordOutputVelocity(pass.cmd) || !pass.finish() ||
               *static_cast<const uint32_t*>(gpu.scratch.mapped) ||
               !ref.read(reinterpret_cast<char*>(reference.data()),reference.size()*4)) return false;
            for(size_t j=0;j<reference.size();++j)
            {
                const size_t at=4*j<motionBytes?motionOffset+4*j:baseBytes+4*j-motionBytes;
                const float x=*reinterpret_cast<const float*>(raw+at),y=reference[j];
                if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
                {
                    if(++outputBad<=12) std::fprintf(stderr,"Output mode %u read %u slot %zu: %.9g vs CUDA %.9g\n",mode,read,j,double(x),double(y));
                }
                ++exported;
            }
            ++reads;
        }
        if(resident)
        {
            std::vector<unsigned char> finalState(exportedBytes);
            std::memcpy(finalState.data(),gpu.scratch.mapped,exportedBytes);
            std::memset(gpu.scratch.mapped,0xff,exportedBytes);
            DeviceBatch device(pass);
            if(!device.resident(b,gpu,prior) || std::memcmp(finalState.data(),gpu.scratch.mapped,exportedBytes)) return false;
        }
        if(resident && !gpu.bind(b,gpu.scratch)) return false;
        if(!external.run(mode,gpu,b,ref,baseBytes,motionOffset,motionBytes,stateBytes,reference)) return false;
        if(!partitionTrace.run(mode,gpu,b,ref,baseBytes,motionOffset,motionBytes,stateBytes,reference))
        { std::fprintf(stderr,"Partition regression failed in mode %u\n",mode); return false; }
        if(b.tgs && pass.recordSaveVelocity(pass.cmd)) return false;
        if(!b.substeps && pass.recordSubstepForces(pass.cmd)) return false;
        if(pass.recordStep(pass.cmd)) return false;
        for(unsigned test=0;test<=unsigned(b.integrate);++test)
        {
            const bool integrate=test==1;
            if(!integrate && !b.substeps && b.tgs) continue;
            if(!gpu.bind(b,gpu.scratch,integrate)) return false;
            const size_t traceBytes=resultBytes+feedbackBytes+4*linkCount*sizeof(Vec)+(integrate?linkCount*sizeof(StepState):0);
            auto& errors=integrate?stepBad:traceBad;
            auto& phases=integrate?stepPhases:tracePhases;
            auto& values=integrate?stepValues:traceValues;
            reference.resize((motionBytes+traceBytes-baseBytes)/4);
            // Run an independent trace from the unconstrained state. For the
            // device-local replay all phases are in a single command buffer.
            unsigned phase=0;
            auto check=[&](const char* name,bool output,bool finalPass)
            {
                if(!pass.finish() || *static_cast<const uint32_t*>(gpu.scratch.mapped))
                {
                    std::fprintf(stderr,"Sequence mode %u phase %u %s failed\n",mode,phase,name);
                    return false;
                }
                const size_t bytes=output?reference.size()*4:stateBytes;
                if(!ref.read(reinterpret_cast<char*>(reference.data()),bytes)) return false;
                const auto* raw=static_cast<const float*>(gpu.scratch.mapped);
                for(size_t j=0;j<bytes/4;++j)
                {
                    const size_t at=!output?baseBytes+4*j:4*j<motionBytes?motionOffset+4*j:baseBytes+4*j-motionBytes;
                    const float x=raw[at/4],y=reference[j];
                    if(!std::isfinite(x) || !std::isfinite(y) || x!=y)
                    {
                        if(++errors<=12) std::fprintf(stderr,"Sequence mode %u phase %u %s slot %zu: %.9g vs CUDA %.9g\n",
                                                       mode,phase,name,j,double(x),double(y));
                    }
                    ++values;
                }
                if(mode==15 && integrate && finalPass)
                {
                    const size_t jointStart=(motionOffset+linkCount*sizeof(Acceleration))/4;
                    for(const Link& l:b.links)
                    {
                        if(l.jointType!=2 && l.jointType!=3) continue;
                        float q=raw[jointStart+4*l.dof+3],start=b.controls[l.dof].state.x;
                        if(l.jointType==2 && q*start<0) ++wrapped;
                        if(l.jointType==3 && std::abs(q)>std::abs(start) && q*start>0) ++unwrapped;
                    }
                }
                ++phase;
                ++phases;
                return finalPass || pass.begin();
            };
            if(!pass.begin() || !gpu.solverSequence(b,integrate,check)) return false;
            std::vector<unsigned char> finalState(traceBytes);
            std::memcpy(finalState.data(),gpu.scratch.mapped,traceBytes);
            std::memset(gpu.scratch.mapped,0xff,traceBytes);
            DeviceBatch device(pass);
            if(!device.resident(b,gpu,finalState,true,integrate)) return false;
        }
        if(b.finalize && !trajectory.replay(mode,b,gpu,ref,motionOffset,resultBytes)) return false;
        compared+=uint32_t(n);
        links+=uint32_t(b.links.size());
        trees+=uint32_t(b.trees.size());

        if(!b.finalize && !gpu.matches(b)) return false;
    }
    std::printf("Articulation joint setup: %u rows, %u guarded CUDA infinities\n",rows,singular);
    std::printf("Articulation self response: %u pairs, longest path %u edges, %u vs %u padded entries\n",pairs,path,cells,padded);
    std::printf("Articulation inertia: %u trees, %u links, %u/%u differences, max scaled %.9g, %u failures\n",
                trees,links,different,compared-singular,double(maxError),bad);
    std::printf("Articulation solver: %u sweeps, %u/%u differences\n",sweeps,solveBad,solved);
    std::printf("Articulation solver: %u raw CUDA nonfinite slots, peak rest-fixture state %.9g\n",nonfinite,double(peakRest));
    std::printf("Articulation velocity: %u exports, %u/%u differences\n",reads,outputBad,exported);
    std::printf("Articulation PGS save and TGS forces: %u phases, %u/%u differences\n",tracePhases,traceBad,traceValues);
    std::printf("Articulation TGS integration: %u phases, %u/%u differences\n",stepPhases,stepBad,stepValues);
    std::printf("Articulation revolute: %u wrapped, %u continued beyond two pi\n",wrapped,unwrapped);
    std::printf("Articulation external impulses: %zu/%zu differences, %zu slabs (%zu active, %zu double), %zu padded\n",
                external.errors,external.values,external.slots,external.active,external.pairs,external.padded);
    std::printf("Articulation partitions: %zu/%zu differences, %zu readers, %zu non-root, %zu changes, %zu gaps\n",
                partitionTrace.errors,partitionTrace.values,partitionTrace.readers,partitionTrace.held,partitionTrace.changes,partitionTrace.gaps);
    return staticTrace.report() && selfTrace.report(true) && fixedStatic.report(false,true) &&
           fixedSelf.report(true,true) && contactTrace.report() && coupledTrace.reportCoupled() && mixedTrace.reportMixed() && !partitionTrace.errors && partitionTrace.values==12234348 && partitionTrace.readers==30846 &&
           partitionTrace.changes==3954 && partitionTrace.gaps==480 && partitionTrace.held==3965 &&
           external.values==16828740 && !external.errors && external.pairs==9546 && external.active==31405 &&
           external.slots==38433 && external.slots<external.padded && trajectory.check() &&
           wrapped && unwrapped && stepPhases==47 && !stepBad && tracePhases==187 && !traceBad &&
           reads==38 && !outputBad && bad==0 && singular==2 && solveBad==0 && nonfinite==250 && peakRest>0;
}
} }
