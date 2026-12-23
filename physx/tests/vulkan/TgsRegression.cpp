// SPDX-License-Identifier: Apache-2.0
#include "TgsFrameCases.h"
#include "RegressionDevice.h"
#include "DirectRigid.h"
#include "SceneBodies.h"
#include "DirectRigidCases.h"
#include "RigidShapeCases.h"
#include "RigidShapeBroadPhase.h"
#include "SceneShapeCache.h"
#include "ScenePoses.h"
#include "SceneMeshQueries.h"
#include "PxSceneDesc.h"
#include "BpBroadPhase.h"
#include "TgsBodies.h"
#include "ForceThreshold.h"
#include "PrimitiveCases.h"
#include "PrimitiveNphase.h"
#include "MeshMidphase.h"
#include "SceneMeshes.h"
#include "MeshCases.h"
#include "SDFRegression.h"
#include "ArticulationRegression.h"
#include "PrimitiveManagers.h"
#include "PxContact.h"
#include "ContactEvents.h"
#include "PxsContactManager.h"
#include "PxsPartitionEdge.h"
#include "RigidPartition.h"
#include "PxMaterial.h"
#include "PxsSimpleIslandManager.h"
#include "DyConstraint.h"
#include "task/PxCpuDispatcher.h"
#include "task/PxTaskManager.h"
#include <memory>
#include <limits>
#include "extensions/PxDefaultAllocator.h"
#include "foundation/PxPhysicsVersion.h"
#include "foundation/PxErrorCallback.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>

using namespace physx;
namespace {
struct Errors : PxErrorCallback
{
    bool failed=false;
    void reportError(PxErrorCode::Enum, const char* message, const char*, int) override
    {
        failed=true;
        std::fprintf(stderr,"%s\n",message);
    }
};

struct Inputs
{
    vk::Context& ctx;
    vk::Buffer v, r, m;
    explicit Inputs(vk::Context& owner) : ctx(owner) {}
    ~Inputs() { v.destroy(ctx.device); r.destroy(ctx.device); m.destroy(ctx.device); }
};

#include "DirectRigidRegression.h"
#include "RigidShapeRegression.h"
#include "SceneBodiesRegression.h"
#include "SceneMeshQueryRegression.h"
#include "TgsD6Regression.h"
static bool run(vk::TgsAverage& kernel,std::istream& reference)
{
    if(!kernel.init()) return false;
    unsigned cases=0, differing=0;
    float maxAbs=0;
    for(uint32_t n:regression::sizes)
        for(uint32_t s:regression::partitions)
        {
            regression::Case c(n,s);
            const auto& p=c.p;
            const auto nv=c.velocities.size()*16, nr=c.refs.size()*4, nm=c.active.size()*4;
            Inputs input(kernel.ctx);
            if(!input.v.create(kernel.ctx,nv,true) || !input.r.create(kernel.ctx,nr,true) ||
               !input.m.create(kernel.ctx,nm,true)) return false;
            std::memcpy(input.v.mapped,c.velocities.data(),nv);
            std::memcpy(input.r.mapped,c.refs.data(),nr);
            std::memcpy(input.m.mapped,c.active.data(),nm);
            vk::AverageParams params={n,p.start,p.articulations,s,p.averageBase,p.outputBase,p.lanes};
            if(!kernel.begin() || !kernel.prepare(input.v,input.r,input.m,params)) return false;
            kernel.record(kernel.cmd);
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(kernel.cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            if(!kernel.finish()) return false;
            std::vector<float> expected(nv/4);
            reference.read(reinterpret_cast<char*>(expected.data()),nv);
            reference.read(reinterpret_cast<char*>(c.active.data()),nm);
            if(!reference || std::memcmp(c.active.data(),input.m.mapped,nm) ||
               std::memcmp(c.refs.data(),input.r.mapped,nr)) return false;
            const auto* actual=static_cast<const float*>(input.v.mapped);
            const size_t first=p.outputBase+p.start, second=first+p.bodies+p.start;
            for(size_t i=0;i<expected.size();++i)
            {
                if(!std::memcmp(&actual[i],&expected[i],4)) continue;
                const size_t idx=i/4;
                const bool writable=(idx>=first && idx<first+n && (idx-first)%7!=0) ||
                    (idx>=second && idx<second+n && i%4<2 && (idx-second)%7!=0);
                const float error=std::abs(expected[i]-actual[i]);
                // Keep mismatch statistics for diagnostics. No tolerance is applied
                // to the pinned fixtures, even for writable velocity components.
                if(!writable || !std::isfinite(error) || differing==0)
                {
                    std::fprintf(stderr,"Mismatch bodies=%u slabs=%u word=%zu CUDA=%g Vulkan=%g\n",
                                 n,s,i,double(expected[i]),double(actual[i]));
                    if(!writable || !std::isfinite(error)) return false;
                }
                maxAbs=std::max(error,maxAbs);
                ++differing;
            }
            ++cases;
        }
    std::printf("TGS average: %u cases, %u non-bitwise velocity words, max abs %.9g\n",cases,differing,double(maxAbs));
    return differing==0;
}

struct DeviceBuffers
{
    vk::Context& ctx;
    vk::Buffer device[9],host[12];
    explicit DeviceBuffers(vk::Context& owner) : ctx(owner) {}
    ~DeviceBuffers()
    {
        for(auto& buffer:device) buffer.destroy(ctx.device);
        for(auto& buffer:host) buffer.destroy(ctx.device);
    }
    bool upload(VkCommandBuffer cmd,unsigned i,const void* src,size_t size,bool indirect=false)
    {
        if(!device[i].handle && (!device[i].create(ctx,size,false,indirect) || !host[i].create(ctx,size,true))) return false;
        if(device[i].size!=size || host[i].size!=size) return false;
        if(src)
        {
            std::memcpy(host[i].mapped,src,size);
            const VkBufferCopy region={0,0,size};
            vkCmdCopyBuffer(cmd,host[i].handle,device[i].handle,1,&region);
        }
        return true;
    }
    void download(VkCommandBuffer cmd,unsigned i,unsigned dst)
    {
        const VkBufferCopy region={0,0,device[i].size};
        vkCmdCopyBuffer(cmd,device[i].handle,host[dst].handle,1,&region);
    }
};

void barrier(VkCommandBuffer cmd,VkPipelineStageFlags src,VkAccessFlags writes,
             VkPipelineStageFlags dst,VkAccessFlags reads)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=writes;
    b.dstAccessMask=reads;
    vkCmdPipelineBarrier(cmd,src,dst,0,1,&b,0,nullptr,0,nullptr);
}

bool compare(std::istream& ref,const vk::Buffer& actual,const char* label)
{
    std::vector<unsigned> expected(actual.size/4);
    ref.read(reinterpret_cast<char*>(expected.data()),actual.size);
    if(!ref) return false;
    const auto* result=static_cast<const unsigned*>(actual.mapped);
    for(size_t i=0;i<expected.size();++i)
    {
        if(expected[i]==result[i]) continue;
        std::fprintf(stderr,"%s word %zu CUDA=%08x Vulkan=%08x\n",label,i,expected[i],result[i]);
        return false;
    }
    return true;
}

bool checkBytes(const void* actual,const void* expected,size_t bytes,const char* label)
{
    if(!std::memcmp(actual,expected,bytes)) return true;
    const auto* a=static_cast<const char*>(actual);
    const auto* e=static_cast<const char*>(expected);
    for(size_t i=0;i<bytes;i+=4)
    {
        unsigned x,y;
        std::memcpy(&x,a+i,4);
        std::memcpy(&y,e+i,4);
        if(x!=y)
        {
            std::fprintf(stderr,"%s word %zu CUDA=%08x Vulkan=%08x\n",label,i/4,y,x);
            break;
        }
    }
    return false;
}

struct ContactStats
{
    unsigned differing=0, compared=0, slipping=0, sticking=0, loaded=0;
    unsigned packedRows=0,reservedRows=0;
    unsigned staticLanes=0,staticJobs=0;
    unsigned jointCount=0,brokenCount=0,jointRows=0;
    unsigned splitCount=0,splitOutliers=0;
    float maxPhysical=0;
    float maxAbs=0;
    bool valid=true;

    void sample(float actual,float expected,const char* field,size_t index)
    {
        ++compared;
        const float error=std::abs(expected-actual);
        if(error==0) return;
        ++differing;
        maxAbs=std::max(maxAbs,error);
        // The first six components of a velocity record are velocities.
        // Displacements in the remaining slots always use the ordinary gate.
        const size_t axis=(index/4)%96/32;
        const bool split=splitCount && (axis==0 || (axis==1 && index%4<2));
        if(!split) maxPhysical=std::max(maxPhysical,error);
        // A mixed graph's first partition activates every slab. The raw
        // per-slab velocities are scaled by that reference count. A delta
        // beyond the normal FP32 bound is only attributable to the CUDA
        // sqrt approximation if the entire precise-cone replay is exact.
        if(split && error>8*std::numeric_limits<float>::epsilon() &&
           error<=splitCount*std::numeric_limits<float>::epsilon())
        {
            ++splitOutliers;
            return;
        }
        // FP32 envelope for velocities and impulses after five contact solves.
        // The reference uses approximations for division and sqrt. Control
        // decisions, input data, row metadata and untouched lanes remain exact.
        if(!std::isfinite(error) || error>8*std::numeric_limits<float>::epsilon())
        {
            if(valid) std::fprintf(stderr,"Contact %s %zu CUDA=%.9g Vulkan=%.9g\n",
                                  field,index,double(expected),double(actual));
            valid=false;
        }
    }
    void vector(const vk::TgsVector& a,vk::TgsVector& b,const char* field,size_t i)
    {
        sample(a.x,b.x,field,i*4);
        sample(a.y,b.y,field,i*4+1);
        sample(a.z,b.z,field,i*4+2);
        b.x=a.x; b.y=a.y; b.z=a.z;
    }
    bool readVelocities(std::istream& ref,const vk::Buffer& buffer,regression::ContactCase& c)
    {
        ref.read(reinterpret_cast<char*>(c.velocities.data()),buffer.size);
        if(!ref) return false;
        const auto* v=static_cast<const vk::TgsVector*>(buffer.mapped);
        const auto check=[&](unsigned base,unsigned stride)
        {
            for(unsigned axis=0;axis<3;++axis)
            {
                const size_t idx=base+axis*stride;
                vector(v[idx],c.velocities[idx],"velocity",idx);
                sample(v[idx].w,c.velocities[idx].w,"velocity",idx*4+3);
                c.velocities[idx].w=v[idx].w;
            }
        };
        if(c.jointBatches && c.jointBatches!=c.ends.back() && !c.preciseCone)
        {
            if(c.jointBatches<c.ends[0] || std::find(c.refs.begin(),c.refs.end(),0xffffffffu)!=c.refs.end())
                return false;
            splitCount=c.p.slabs;
        }
        for(const auto& patch:c.patches) if(patch.bodyA!=0xffffffffu && patch.slab!=0xffffffffu)
        {
            check(patch.outA,32);
            check(patch.outB,32);
        }
        for(const auto r:c.refs) if(r!=0xffffffffu) check(r,32);
        splitCount=0;
        for(unsigned i=0;i<c.p.bodies;++i) check(c.p.outputBase+c.p.start+i,c.p.bodies+c.p.start);
        return !std::memcmp(c.velocities.data(),buffer.mapped,buffer.size);
    }
    bool readContacts(std::istream& ref,const vk::Buffer& data,regression::ContactCase& c,const uint32_t* packedCount)
    {
        const size_t offset=c.patches.size()*sizeof(c.patches[0]);
        ref.read(reinterpret_cast<char*>(c.patches.data()),offset);
        ref.read(reinterpret_cast<char*>(c.rows.data()),data.size-offset);
        if(!ref) return false;
        if(packedCount)
        {
            uint32_t cursor=0;
            std::vector<vk::TgsContactRow> dense(c.rows.size());
            for(auto& patch:c.patches) if(patch.bodyA!=0xffffffffu)
            {
                const uint32_t count=patch.normalCount+patch.frictionCount;
                if(uint64_t(patch.firstRow)+count>c.rows.size() || uint64_t(cursor)+count>dense.size()) return false;
                std::copy_n(c.rows.begin()+patch.firstRow,count,dense.begin()+cursor);
                patch.firstRow=cursor;
                cursor+=count;
            }
            if(cursor!=*packedCount)
            {
                std::fprintf(stderr,"GPU row count %u expected %u\n",*packedCount,cursor);
                return false;
            }
            c.rows.swap(dense);
            packedRows+=cursor;
            reservedRows+=unsigned(c.rows.size());
        }
        const auto* actual=reinterpret_cast<const vk::TgsContactRow*>(static_cast<const char*>(data.mapped)+offset);
        std::vector<bool> jointUnits(c.rows.size());
        for(unsigned lane=0;lane<c.patches.size();++lane)
        {
            auto& p=c.patches[lane];
            if(p.bodyA==0xffffffffu || !(p.flags&vk::TgsJointHeader::Joint)) continue;
            vk::TgsJointHeader a,b;
            std::memcpy(&a,static_cast<const char*>(data.mapped)+lane*sizeof(a),sizeof(a));
            std::memcpy(&b,&p,sizeof(b));
            if(b.count>20 || b.units!=b.storage(b.count) || size_t(b.firstRow)+b.units>c.rows.size() ||
               a.broken!=b.broken) return false;
            for(unsigned i=0;i<b.units;i++)
            {
                if(jointUnits[b.firstRow+i]) return false;
                jointUnits[b.firstRow+i]=true;
            }
            ++jointCount;
            brokenCount+=b.broken;
            vector(a.linearImpulse,b.linearImpulse,"joint linear impulse",lane);
            vector(a.angularImpulse,b.angularImpulse,"joint angular impulse",lane);
            std::memcpy(&p,&b,sizeof(b));
            for(unsigned k=0;k<b.count;++k)
            {
                const size_t pos=sizeof(vk::TgsJointBasis)+k*sizeof(vk::TgsJointRow);
                auto* dst=reinterpret_cast<char*>(&c.rows[b.firstRow])+pos;
                vk::TgsJointRow r,s;
                std::memcpy(&r,reinterpret_cast<const char*>(actual+b.firstRow)+pos,sizeof(r));
                std::memcpy(&s,dst,sizeof(s));
                if(r.impulse<s.lower || r.impulse>s.upper || s.impulse<s.lower || s.impulse>s.upper) return false;
                sample(r.impulse,s.impulse,"1D row",jointRows++);
                s.impulse=r.impulse;
                std::memcpy(dst,&s,sizeof(s));
            }
        }
        if(!ref || !checkBytes(data.mapped,c.patches.data(),offset,"patch")) return false;
        for(const auto& patch:c.patches) if(patch.bodyA!=0xffffffffu)
        {
            if(patch.flags&vk::TgsJointHeader::Joint) continue;
            bool supported=false;
            for(unsigned i=0;i<patch.normalCount;++i)
            {
                const auto& r=c.rows[patch.firstRow+i];
                const float force=actual[patch.firstRow+i].impulse;
                if(r.impulse<0.f || r.impulse>r.maxImpulse || force<0.f || force>r.maxImpulse) return false;
                supported|=r.impulse>0.f;
            }
            if(supported) ++loaded;
            if(supported && patch.frictionCount>=2)
            {
                if(patch.broken) ++slipping;
                else ++sticking;
            }
        }
        for(size_t i=0;i<c.rows.size();++i) if(!jointUnits[i])
        {
            sample(actual[i].impulse,c.rows[i].impulse,"impulse",i);
            c.rows[i].impulse=actual[i].impulse;
        }
        return checkBytes(actual,c.rows.data(),data.size-offset,"row");
    }
};

#include "ThresholdKernelRegression.h"
#include "IslandRegression.h"
#include "TgsFrameRegression.h"
#include "SDFSolverRegression.h"
#include "ContactEventRegression.h"
#include "PrimitiveManagerRegression.h"
#include "PrimitiveRegression.h"
#include "MeshRegression.h"

bool testBodies(vk::TgsBodies& pass,std::istream& ref,regression::BodyCase& c,bool velocity,
                float& maxRotation,unsigned expectedStatus=0,regression::ContactCase* contacts=nullptr,
                ContactStats* stats=nullptr,regression::PrepCase* raw=nullptr,vk::Buffer* persistent=nullptr,
                bool route=false,unsigned routeFault=0,regression::FrameCase* frame=nullptr,FrameState* state=nullptr,
                bool fromIslands=false)
{
    const auto& p=c.p;
    const vk::AverageParams layout={p.bodies,p.start,p.articulations,p.slabs,p.averageBase,p.outputBase,p.lanes};
    const size_t nv=c.velocities.size()*16,nr=c.refs.size()*4,nm=c.active.size()*4,nb=c.bodies.size()*sizeof(c.bodies[0]);
    DeviceBuffers buf(pass.ctx);
    auto* d=buf.device;
    auto* h=buf.host;
    auto cmd=pass.cmd;
    vk::ContactStream stream={d[5],0,0,nullptr};
    const bool mixedInput=raw && !raw->jointInputs.empty();
    const unsigned historyBuffer=mixedInput ? 11 : 8;
    vk::JointStream joints={mixedInput ? d[8] : d[6],mixedInput ? d[6] : d[7],0,0,0,0,0,0};
    std::vector<char> mixedRows;
    vk::PrepStream jointRouting={d[7],d[8],0,0,0,0,0,0,0,0,0,0,0,0,0};
    std::vector<char> jointFrames;
    vk::TgsPartitionPlan plan;
    vk::PrepStream prep={d[6],d[7],0,0,0,0,0,0,0,0,0,0,0,0,0};
    auto* source=raw ? &prep : nullptr;
    const auto* input=contacts ? &stream : nullptr;
    std::vector<char> packed,geometry,cache;
    size_t cacheBytes=0;
    const bool retained=raw && raw->historyStep>1;
    if(raw)
    {
        if(fromIslands)
        {
            std::vector<vk::TgsManifold> compact;
            if(!route || !denseIslandRoutes(*raw,plan,compact)) return false;
            stream.staticCount=uint32_t(compact.size())-plan.count();
            stream.staticWidth=raw->staticWidth;
            std::reverse(compact.begin(),compact.end());
            geometry=raw->packSource(&compact);
            prep.plan=&plan;
        }
        else if(route)
        {
            std::vector<vk::TgsManifold> compact;
            const uint32_t width=uint32_t(contacts->ends.size());
            std::vector<uint32_t> counts(width*p.slabs);
            for(uint32_t k=0;k<width;++k)
            for(uint32_t i=k ? contacts->ends[k-1]*32 : 0;i<contacts->ends[k]*32;++i)
            {
                auto m=raw->manifolds[i];
                if(m.bodyA==0xffffffffu) continue;
                m.partition=m.slab*width+k;
                m.entry=counts[m.partition]++;
                m.outB=0xdeadbeefu;
                m.firstRow=0xffffffffu;
                compact.push_back(m);
            }
            if(!width) plan.staticOnly();
            else if(!plan.build(counts.data(),uint32_t(counts.size()),width) ||
                    !std::equal(contacts->ends.begin(),contacts->ends.end(),plan.ends())) return false;
            if(plan.count()!=compact.size() || plan.slabs()!=p.slabs || plan.batches()*192!=p.averageBase) return false;
            stream.staticWidth=raw->staticWidth;
            for(size_t i=p.averageBase/192*32;i<raw->manifolds.size();++i)
            {
                auto m=raw->manifolds[i];
                m.outB=0xdeadbeefu;
                m.firstRow=0xffffffffu;
                compact.push_back(m);
                ++stream.staticCount;
            }
            switch(routeFault)
            {
            case 1: compact[0].partition=uint32_t(counts.size()); break;
            case 2: compact[0].entry=counts[0]; break;
            case 3: compact[0].entry=compact[1].entry; break;
            case 4: compact[0].bodyA=compact[1].bodyB; break;
            case 5: compact[0].bodyB=compact[0].bodyA; break;
            case 6: compact[0].bodyA=p.start-1; break;
            case 7: compact[0].bodyB=p.start+p.bodies; break;
            }
            // Make physical storage order unrelated to partition and lane.
            uint32_t seed=0x7ab28u+raw->historyStep;
            for(size_t i=compact.size();i>1;--i)
            {
                seed=seed*1664525u+1013904223u;
                std::swap(compact[i-1],compact[seed%i]);
            }
            geometry=raw->packSource(&compact);
            prep.plan=&plan;
        }
        else geometry=raw->packSource();
        cacheBytes=raw->cache.size()*sizeof(raw->cache[0]);
        cache.resize((cacheBytes+raw->report.size()*4+15)&~size_t(15));
        std::memcpy(cache.data(),raw->cache.data(),cacheBytes);
        prep.points=uint32_t(raw->points.size());
        prep.indices=uint32_t(raw->indices.size());
        prep.previousCount=prep.currentBase=raw->previousCount;
        if(retained)
        {
            if(!persistent || persistent->size!=cache.size()) return false;
            std::swap(*persistent,d[7]);
            if(!h[7].create(pass.ctx,cache.size(),true)) return false;
            if(raw->historyStep%2==0) std::swap(prep.previousBase,prep.currentBase);
        }
        prep.forceCount=prep.points;
        prep.reportCount=uint32_t(raw->patches.size())+3;
        prep.dt=1.f/c.invDt; prep.invStep=c.invDt*float(raw->positions);
        prep.bounceThreshold=raw->bounce; prep.frictionOffset=raw->offset;
        prep.correlationDistance=raw->correlation; prep.bias=raw->bias;
    }
    if(contacts)
    {
        packed=contacts->pack();
        if(raw) std::fill(packed.begin(),packed.end(),char(0));
        if(!frame && (!h[10].create(pass.ctx,contacts->marked.size()*4,true) ||
           !h[historyBuffer].create(pass.ctx,contacts->history.size()*4,true))) return false;
        stream.rows=uint32_t(contacts->rows.size());
        stream.joints=contacts->jointBatches!=0 || mixedInput;
        if(!contacts->jointInputs.empty())
        {
            joints.joints=uint32_t(contacts->jointInputs.size());
            joints.rows=uint32_t(contacts->jointSource.size());
            joints.bias=contacts->jointBias;
            joints.lengthScale=contacts->jointScale;
            joints.dt=1.f/c.invDt;
            joints.invStep=mixedInput ? prep.invStep : 1.f/c.accelerationStep.w;
            stream.jointInput=&joints;
            const size_t offset=joints.joints*sizeof(vk::TgsJointInput);
            auto& src=mixedInput ? mixedRows : geometry;
            src.resize(offset+joints.rows*sizeof(Px1DConstraint));
            std::memcpy(src.data(),contacts->jointInputs.data(),offset);
            std::memcpy(src.data()+offset,contacts->jointSource.data(),src.size()-offset);
        }
        if(stream.jointInput && !mixedInput)
        {
            const size_t frameBytes=contacts->jointFrames.size()*sizeof(vk::TgsPrepBody);
            jointFrames.resize(frameBytes);
            std::memcpy(jointFrames.data(),contacts->jointFrames.data(),frameBytes);
            if(route)
            {
                const unsigned width=uint32_t(contacts->ends.size());
                std::vector<vk::TgsManifold> compact;
                if(!jointIslandRoutes(*contacts,plan,compact,width)) return false;
                std::reverse(compact.begin(),compact.end());
                jointFrames.resize(frameBytes+compact.size()*sizeof(compact[0]));
                std::memcpy(jointFrames.data()+frameBytes,compact.data(),jointFrames.size()-frameBytes);
                jointRouting.plan=&plan;
                jointRouting.dt=joints.dt; jointRouting.invStep=joints.invStep;
                source=&jointRouting;
                if(!d[8].create(pass.ctx,contacts->patches.size()*sizeof(vk::TgsFrictionCache),false)) return false;
                std::fill(packed.begin(),packed.end(),char(0));
            }
            if(!h[11].create(pass.ctx,packed.size(),true)) return false;
        }
        stream.partitions=uint32_t(contacts->ends.size());
        stream.ends=route ? plan.ends() : contacts->ends.data();
    }
    const auto statusCapacity=pass.statusBytes(layout,input,source);
    if(stream.staticCount && !expectedStatus)
    {
        stats->staticLanes+=stream.staticCount;
        const uint32_t jobs=stream.staticJobs(layout);
        stats->staticJobs+=jobs ? jobs : stream.staticCount;
    }
    if(routeFault==8) stream.rows=1;
    if(frame) return runFrame(pass,ref,*frame,*stats,*state,buf,layout,input,source,
                              geometry,packed,cache,cacheBytes,expectedStatus);
    constexpr auto compute=VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,copy=VK_PIPELINE_STAGE_TRANSFER_BIT;
    auto uploadPrep=[&]()
    {
        if(mixedInput && !buf.upload(cmd,8,mixedRows.data(),mixedRows.size())) return false;
        if(stream.jointInput && !mixedInput) return buf.upload(cmd,6,geometry.data(),geometry.size()) &&
            buf.upload(cmd,7,jointFrames.data(),jointFrames.size());
        if(!raw) return true;
        if(!buf.upload(cmd,6,geometry.data(),geometry.size())) return false;
        if(!retained) return buf.upload(cmd,7,cache.data(),cache.size());
        // Only the report area is initialized. Read the previous frame's
        // anchors from the other half of this allocation on both replays.
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,compute|copy,
                VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cmd,d[7].handle,cacheBytes,cache.size()-cacheBytes,0);
        return true;
    };
    auto begin=[&]()
    {
        return pass.begin() && (!contacts || buf.upload(cmd,5,packed.data(),packed.size())) &&
               uploadPrep() &&
               buf.upload(cmd,0,c.velocities.data(),nv) && buf.upload(cmd,1,route ? nullptr : c.refs.data(),nr) &&
               buf.upload(cmd,2,c.active.data(),nm) && buf.upload(cmd,3,c.bodies.data(),nb) &&
               buf.upload(cmd,4,nullptr,statusCapacity) &&
               pass.initialize(layout,d[0],d[1],d[2],d[3],d[4],c.accelerationStep,c.invDt,input,source);
    };
    auto finish=[&]()
    {
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,
                VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT);
        for(unsigned i=0;i<(raw || stream.jointInput ? 8u : contacts ? 6u : 5u);++i) buf.download(cmd,i,i);
        if(mixedInput) buf.download(cmd,8,8);
        barrier(cmd,copy,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_HOST_BIT,VK_ACCESS_HOST_READ_BIT);
        return pass.finish();
    };
    if(!h[9].create(pass.ctx,nv,true) || !begin()) return false;
    const unsigned positions=contacts ? contacts->positions : regression::positionSteps;
    const unsigned velocities=contacts ? contacts->velocitiesCount : unsigned(velocity);
    float elapsed=0;
    auto solve=[&](unsigned step)
    {
        pass.markContacts(elapsed,step>=positions ? 0.f : -PX_MAX_F32);
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
        const VkBufferCopy mask={0,step*nm,nm};
        vkCmdCopyBuffer(cmd,d[2].handle,h[10].handle,1,&mask);
        barrier(cmd,copy,0,compute,0);
        pass.solveContacts();
        pass.reduce();
        barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy samples[4];
        for(unsigned j=0;j<4;++j)
            samples[j]={contacts->patches.size()*sizeof(vk::TgsContactPatch)+j*sizeof(vk::TgsContactRow)+
                        offsetof(vk::TgsContactRow,impulse),(step*4+j)*4,4};
        if(contacts->patches[0].flags&vk::TgsJointHeader::Joint) for(unsigned j=0;j<4;++j)
            samples[j].srcOffset=contacts->patches.size()*sizeof(vk::TgsJointHeader)+sizeof(vk::TgsJointBasis)+
                                 j*sizeof(vk::TgsJointRow)+offsetof(vk::TgsJointRow,impulse);
        vkCmdCopyBuffer(cmd,d[5].handle,h[historyBuffer].handle,4,samples);
        barrier(cmd,copy,0,compute,0);
    };
    for(unsigned step=0;step<positions;++step)
    {
        if(!contacts || contacts->substepForces) pass.accelerate();
        if(step==0)
        {
            // A device-side snapshot only. No CPU access or waits between stages.
            barrier(cmd,compute|copy,VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,copy,VK_ACCESS_TRANSFER_READ_BIT);
            buf.download(cmd,0,9);
            if(stream.jointInput && !mixedInput) buf.download(cmd,5,11);
            barrier(cmd,copy,0,compute,0);
            if(!velocity) pass.reduce();
        }
        if(contacts) solve(step);
        pass.propagate(false);
        elapsed+=c.accelerationStep.w;
    }
    pass.writeBack();
    for(unsigned i=0;i<velocities;++i)
    {
        if(contacts) solve(positions+i);
        else pass.reduce();
        pass.propagate(true);
    }
    pass.writeContactReports();
    if(!finish()) return false;
    if(contacts && !expectedStatus)
    {
        // A debug transfer must never substitute for a missing compute dependency.
        // Repeat on the same allocations with no intermediate copies or waits.
        std::vector<char> snapshot[8];
        for(unsigned i=0;i<(raw || stream.jointInput ? 8u : 6u);++i)
        {
            const auto* src=static_cast<const char*>(h[i].mapped);
            snapshot[i].assign(src,src+h[i].size);
        }
        if(!begin() || !pass.solveContactIsland(positions,velocities,contacts->substepForces) || !finish()) return false;
        for(unsigned i=0;i<(raw || stream.jointInput ? 8u : 6u);++i)
            if(std::memcmp(h[i].mapped,snapshot[i].data(),h[i].size))
            {
                std::fprintf(stderr,"Uninstrumented TGS replay changed buffer %u\n",i);
                return false;
            }
    }
    const auto status=*static_cast<const unsigned*>(h[4].mapped);
    if(status!=expectedStatus || (!routeFault && std::memcmp(c.refs.data(),h[1].mapped,nr)))
    {
        std::fprintf(stderr,"TGS status=%u expected=%u\n",status,expectedStatus);
        return false;
    }
    if(mixedInput && std::memcmp(h[8].mapped,mixedRows.data(),mixedRows.size())) return false;
    if(stream.jointInput && !mixedInput && (std::memcmp(h[6].mapped,geometry.data(),geometry.size()) ||
       std::memcmp(h[7].mapped,jointFrames.data(),h[7].size))) return false;
    if(expectedStatus)
    {
        if(raw)
        {
            const size_t base=raw->patches.size()*sizeof(vk::TgsContactPatch);
            const auto* cacheOut=static_cast<const char*>(h[7].mapped);
            if(std::memcmp(geometry.data(),h[6].mapped,geometry.size()) ||
               std::memcmp(cache.data(),cacheOut,raw->previousCount*sizeof(vk::TgsFrictionCache)) ||
               std::memcmp(cache.data()+cacheBytes,cacheOut+cacheBytes,cache.size()-cacheBytes) ||
               std::memcmp(packed.data()+base,static_cast<const char*>(h[5].mapped)+base,packed.size()-base)) return false;
        }
        const bool preserved=(!contacts || raw || !std::memcmp(contacts->pack().data(),h[5].mapped,h[5].size)) &&
               !std::memcmp(c.bodies.data(),h[3].mapped,nb) && !std::memcmp(c.velocities.data(),h[9].mapped,nv) &&
               !std::memcmp(c.velocities.data(),h[0].mapped,nv) && !std::memcmp(c.active.data(),h[2].mapped,nm);
        if(!preserved || routeFault!=8) return preserved;
        const auto* words=static_cast<const uint32_t*>(h[4].mapped);
        const uint32_t required=words[pass.rowCountOffset(layout,stream,prep)/4];
        if(required<=1 || required>contacts->rows.size()) return false;
        // Grow the logical capacity of the existing device allocation.
        // Never re-upload the source, previous cache or initial solver state.
        for(auto size:{required-1,required})
        {
            stream.rows=size;
            if(!pass.begin()) return false;
            barrier(cmd,copy|compute,VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT,copy|compute,
                    VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
            if(!pass.initialize(layout,d[0],d[1],d[2],d[3],d[4],c.accelerationStep,c.invDt,input,source) ||
               !pass.solveContactIsland(positions,velocities,contacts->substepForces) || !finish()) return false;
            if(words[pass.rowCountOffset(layout,stream,prep)/4]!=required) return false;
            if(size<required)
            {
                if(!(words[0]&4096) || std::memcmp(c.bodies.data(),h[3].mapped,nb) ||
                   std::memcmp(c.velocities.data(),h[0].mapped,nv)) return false;
            }
            else if(words[0] || std::memcmp(c.refs.data(),h[1].mapped,nr) ||
                    !std::memcmp(c.velocities.data(),h[0].mapped,nv)) return false;
        }
        std::printf("TGS row retry: %u rows required, one short rejected, exact fit solved without re-upload\n",required);
        return true;
    }
    if(stream.jointInput && !mixedInput && !compare(ref,h[11],"prepared joint")) return false;
    if(!compare(ref,h[9],"substep")) return false;
    if(contacts)
    {
        if(!ref.read(reinterpret_cast<char*>(contacts->history.data()),h[historyBuffer].size)) return false;
        for(size_t i=0;i<contacts->history.size();++i)
            stats->sample(static_cast<const float*>(h[historyBuffer].mapped)[i],contacts->history[i],"impulse history",i);
        if(!stats->readVelocities(ref,h[0],*contacts)) return false;
    }
    else if(!compare(ref,h[0],"velocity")) return false;
    if(!compare(ref,h[2],"mask")) return false;
    ref.read(reinterpret_cast<char*>(c.bodies.data()),nb);
    if(!ref) return false;
    const auto* result=static_cast<const vk::TgsBodyData*>(h[3].mapped);
    for(size_t i=0;i<c.bodies.size();++i)
    {
        auto expected=c.bodies[i];
        const auto& q=result[i].rotation;
        const auto& r=expected.rotation;
        const float diff=std::max({std::abs(q.x-r.x),std::abs(q.y-r.y),std::abs(q.z-r.z),std::abs(q.w-r.w)});
        const float norm=q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w;
        // CUDA __sincosf and SPIR-V sin/cos have distinct implementations.
        // Orientation may vary by at most eight float epsilons after integration.
        constexpr float limit=8*std::numeric_limits<float>::epsilon();
        if(!std::isfinite(norm) || !std::isfinite(r.x+r.y+r.z+r.w) || std::abs(norm-1)>limit || diff>limit)
        {
            std::fprintf(stderr,"Rotation %zu diff=%.9g norm=%.9g\n",i,double(diff),double(norm));
            return false;
        }
        maxRotation=std::max(maxRotation,diff);
        if(i) expected.rotation=q;
        if(contacts && i>=c.p.start)
        {
            stats->vector(result[i].deltaScale,expected.deltaScale,"position",i);
            stats->vector(result[i].motionLinear,expected.motionLinear,"linear",i);
            stats->vector(result[i].motionAngular,expected.motionAngular,"angular",i);
        }
        if(std::memcmp(&expected,&result[i],sizeof(expected)))
        {
            std::fprintf(stderr,"Non-rotation body mismatch %zu\n",i);
            return false;
        }
    }
    const auto* packedCount=route ? static_cast<const uint32_t*>(h[4].mapped)+pass.rowCountOffset(layout,stream,*source)/4 : nullptr;
    if(contacts && (!compare(ref,h[10],"active slabs") || !stats->readContacts(ref,h[5],*contacts,packedCount))) return false;
    if(raw)
    {
        if(std::memcmp(h[6].mapped,geometry.data(),geometry.size())) return false;
        if(!ref.read(reinterpret_cast<char*>(raw->cache.data()),cacheBytes) ||
           !ref.read(reinterpret_cast<char*>(raw->report.data()),raw->report.size()*4)) return false;
        const auto* resultCache=static_cast<const vk::TgsFrictionCache*>(h[7].mapped);
        if(!checkBytes(resultCache+prep.previousBase,raw->cache.data(),raw->previousCount*sizeof(*resultCache),"previous") ||
           !checkBytes(resultCache+prep.currentBase,raw->cache.data()+raw->previousCount,
                       raw->patches.size()*sizeof(*resultCache),"cache"))
        {
            std::fprintf(stderr,"Friction cache mismatch\n");
            return false;
        }
        const auto* report=reinterpret_cast<const float*>(static_cast<const char*>(h[7].mapped)+cacheBytes);
        for(size_t i=0;i<raw->report.size();++i)
        {
            if(i>=prep.forceCount && (i-prep.forceCount)%13==12)
            {
                if(std::memcmp(report+i,&raw->report[i],4)) return false;
            }
            else stats->sample(report[i],raw->report[i],"writeback",i);
        }
        if(raw->historyStep && persistent) std::swap(*persistent,d[7]);
    }
    return true;
}

bool testFrames(vk::TgsBodies& pass,std::istream& ref)
{
    FrameState state(pass.ctx),driven(pass.ctx);
    if(!state.narrowphase.init() || !driven.narrowphase.init()) return false;
    auto& retained=state.retained;
    ContactStats stats,islandStats;
    unsigned cases=0,events=0,reused=0,loaded=0,capsules=0,floorLoaded=0;
    auto test=[&](regression::FrameCase& c,unsigned status) {
        float unused=0;
        auto* contacts=c.mode ? &c : nullptr;
        if(c.step==1) retained.device[8].destroy(pass.ctx.device);
        if(!testBodies(pass,ref,c,true,unused,status,contacts,&stats,contacts,&retained.device[7],c.mode!=0,0,&c,&state))
        {
            std::fprintf(stderr,"Frame %u mode %u step %u bodies %u forces %d stabilize %d invDt %g expected %u\n",
                         cases,c.mode,c.step,c.p.bodies,int(c.substepForces),int(c.stabilize),double(c.invDt),status);
            return false;
        }
        return true;
    };
    constexpr unsigned faults=9;
    for(unsigned fault=0;fault<faults;++fault)
    {
        regression::FrameCase c(17,2,true,true,true);
        auto& s=c.sims[c.slots[c.p.start].node];
        if(fault==0) c.slots[1].node=c.slots[2].node;
        if(fault==1) c.slots[c.p.start].node=uint32_t(c.nodes.size());
        if(fault==2) c.slots[0].node=0;
        if(fault==3) s.inverseInertiaThreshold.z=-1;
        if(fault==4) s.thresholds.y=std::numeric_limits<float>::quiet_NaN();
        if(fault==5) s.linearMass.w=-1;
        if(fault==6) s.sleepAngularScale.w=std::numeric_limits<float>::infinity();
        if(fault==7) s.rotation={};
        if(fault==8) s.limitsDamping.z=-1;
        if(!test(c,fault>=3 ? 32768 : 16384)) return false;
    }
    {
        regression::FrameCase c(65,0,true,true,false);
        c.direct=true;
        // A rejected setter aborts the frame. A rejected frame must in turn
        // suppress a valid getter instead of publishing stale device data.
        if(!test(c,vk::DirectRigid::duplicate)) return false;
        c.sims[c.slots[c.p.start].node].slop=std::numeric_limits<float>::infinity();
        if(!test(c,32768)) return false;
        std::printf("Direct rigid frame validation: both directions passed\n");
    }
    if(!regression::visitFrames([&](regression::FrameCase& c) {
        if(c.mode==3 && c.step==1)
        {
            auto invalid=c;
            invalid.manifolds[0].manager=c.previousCount;
            if(!test(invalid,65536)) return false;
            auto duplicate=c;
            duplicate.manifolds[0].manager=duplicate.manifolds[1].manager;
            if(!test(duplicate,65536)) return false;
            auto separated=c;
            separated.frames[1].position.y=-3;
            if(!test(separated,65536)) return false;
            auto malformed=c;
            malformed.frames[1].rotation={};
            if(!test(malformed,65536)) return false;
            auto shortReport=c;
            state.shortForces=true;
            if(!test(shortReport,65536)) return false;
            state.shortForces=false;
        }
        if(c.historyStep)
        {
            if(c.step==1)
            {
                driven.retained.device[8].destroy(pass.ctx.device);
                driven.platform.reset(new IslandPlatform);
            }
            const auto position=ref.tellg();
            auto replay=c;
            float unused=0;
            if(!testBodies(pass,ref,replay,true,unused,0,&replay,&islandStats,&replay,
                           &driven.retained.device[7],true,0,&replay,&driven) || !ref.seekg(position))
            {
                std::fprintf(stderr,"Island solver replay failed in mode %u frame %u\n",c.mode,c.step);
                return false;
            }
        }
        if(!test(c,0)) return false;
        for(const auto& slot:c.slots) events|=slot.sleepFlags;
        if(c.historyStep) for(size_t i=0;i<c.previousCount;++i)
        {
            const auto& f=c.cache[c.previousCount+i];
            if(f.count==1 && f.id0==255) ++reused;
            if(c.mode==4) capsules+=f.count==2 && c.report[2*i]+c.report[2*i+1]>0;
            else if(c.mode==5) floorLoaded+=c.report[i]>0;
            else if(c.report[1+i]>0) ++loaded;
        }
        ++cases;
        return true;
    },false)) return false;
    std::printf("TGS frame pre/post integration: %u frames, %u faults, events %x, %u/%u differences, max abs %.9g\n",
                cases,faults,events,stats.differing,stats.compared,double(stats.maxAbs));
    std::printf("Resident scenes: 2 x 120 steps, %u platform loads, %u retained anchors across both scenes\n",loaded,reused);
    std::printf("SDK island routes through Vulkan TGS: %u/%u differences, max abs %.9g\n",
                islandStats.differing,islandStats.compared,double(islandStats.maxAbs));
    if(!islandStats.valid || !islandStats.compared) return false;
    std::printf("Narrowphase to TGS: %u loaded two-point capsule patches, 5 faults rejected\n",capsules);
    std::printf("Static floor: %u loaded contacts, active body and island counts checked\n",floorLoaded);
    return (events&30)==30 && loaded==120*32 && floorLoaded==120*32 && reused==2*119*32 && capsules==32;
}

bool runBodies(vk::TgsBodies& pass,std::istream& ref)
{
    if(!pass.init()) return false;
    float maxRotation=0;
    unsigned cases=0;
    for(unsigned fault:{1u,2u,3u,4u})
    {
        regression::BodyCase bad(17,3);
        const unsigned flag=fault==4 ? 1u : fault;
        if(flag&1) bad.refs[0]=flag==3 ? 32u : bad.p.averageBase;
        if(fault==4) bad.refs[0]=0xfffffffeu;
        if(flag&2) bad.refs[1]=bad.refs[2]=0;
        if(!testBodies(pass,ref,bad,flag==2,maxRotation,flag)) return false;
    }
    if(!regression::visitBodies([&](regression::BodyCase& c,bool velocity) {
        if(!testBodies(pass,ref,c,velocity,maxRotation))
        {
            std::fprintf(stderr,"TGS bodies=%u slabs=%u velocity=%d invDt=%g\n",
                         c.p.bodies,c.p.slabs,int(velocity),double(c.invDt));
            return false;
        }
        ++cases;
        return true;
    })) return false;
    std::printf("TGS body pipeline: %u cases, max quaternion component error %.9g, 4 invalid remaps detected\n",
                cases,double(maxRotation));
    cases=0;
    maxRotation=0;
    ContactStats stats;
    for(unsigned fault=0;fault<6;++fault)
    {
        regression::ContactCase bad(33,2,2,true,true);
        auto& a=bad.patches[0];
        auto& b=bad.patches[1];
        unsigned flag=32;
        switch(fault)
        {
        case 0: a.firstRow=0xffffffffu; flag|=4; break; // row range overflows
        case 1: a.outA=0; flag|=4; break;              // same partition feedback
        case 2: b.outB=a.outB; flag|=8; break;         // two writers
        case 3: bad.refs[0]=0xffffffffu; break;        // missing input
        case 4: b.firstRow=a.firstRow; flag=16; break; // overlapping rows
        case 5: std::swap(bad.refs[0],bad.refs[1]); break;
        }
        if(!testBodies(pass,ref,bad,true,maxRotation,flag,&bad,&stats)) return false;
    }
    std::printf("TGS contact validation: 6 faults detected, solver buffers preserved\n");
    if(!regression::visitContacts([&](regression::ContactCase& c) {
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&stats))
        {
            std::fprintf(stderr,"TGS contact bodies=%u slabs=%u partitions=%zu invDt=%g\n",
                         c.p.bodies,c.p.slabs,c.ends.size(),double(c.invDt));
            return false;
        }
        ++cases;
        return true;
    })) return false;
    std::printf("TGS contact solver: %u cases, max quaternion component error %.9g\n",cases,double(maxRotation));
    std::printf("Contact state: %u/%u numeric differences, max abs %.9g\n",
                stats.differing,stats.compared,double(stats.maxAbs));
    std::printf("Loaded patches %u, slipping %u, sticking %u, bitwise uninstrumented replay\n",
                stats.loaded,stats.slipping,stats.sticking);
    if(!stats.valid || !stats.slipping || !stats.sticking) return false;
    ContactStats joints;
    unsigned controls=0,controlSamples=0,controlDiffs=0;
    for(unsigned fault=0;fault<4;++fault)
    {
        regression::ContactCase bad(33,2,2,true,true);
        regression::addJoints(bad,2);
        auto& h=bad.patches[0];
        if(fault==0) h.broken=21; // joint row count
        if(fault==1) h.normalCount--; // arena span
        if(fault==2) h.reserved1=4; // orthogonal axis count
        if(fault==3) h.frictionCount=1; // invalid shared field
        if(!testBodies(pass,ref,bad,true,maxRotation,131072,&bad,&joints)) return false;
    }
    cases=0;
    if(!regression::visitJoints([&](regression::ContactCase& c) {
        const unsigned prior=joints.splitOutliers;
        auto control=c;
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&joints) || !joints.valid)
        {
            std::fprintf(stderr,"TGS joint case %u bodies=%u slabs=%u partitions=%zu\n",
                         cases,c.p.bodies,c.p.slabs,c.ends.size());
            return false;
        }
        if(c.jointBatches!=c.ends.back())
        {
            ContactStats precise;
            control.preciseCone=true;
            // readVelocities replaces the expected samples with the actual
            // device bytes. Require identical Vulkan results on both replays.
            if(!testBodies(pass,ref,control,true,maxRotation,0,&control,&precise) || !precise.valid ||
               std::memcmp(c.velocities.data(),control.velocities.data(),c.velocities.size()*sizeof(c.velocities[0])) ||
               (prior!=joints.splitOutliers && precise.differing)) return false;
            ++controls;
            controlSamples+=precise.compared;
            controlDiffs+=precise.differing;
        }
        ++cases;
        return true;
    })) return false;
    if(!joints.jointRows || !joints.brokenCount || joints.brokenCount==joints.jointCount) return false;
    std::printf("TGS joints: %u cases, %u joints, %u rows, %u broken, max abs %.9g, 4 malformed packets rejected\n",
                cases,joints.jointCount,joints.jointRows,joints.brokenCount,double(joints.maxAbs));
    std::printf("Joint state: %u/%u numeric differences, max outside split velocity pool %.9g, %u split outliers\n",
                joints.differing,joints.compared,double(joints.maxPhysical),joints.splitOutliers);
    std::printf("Precise cone control: %u cases, %u/%u numeric differences\n",controls,controlDiffs,controlSamples);
    ContactStats prepared,routedJoints;
    constexpr unsigned jointFaults=9;
    for(unsigned fault=0;fault<jointFaults;++fault)
    {
        regression::ContactCase bad(33,1,1,true);
        regression::rawJoints(bad,0);
        auto& job=bad.jointInputs.back();
        if(fault==0) job.first=0xffffffffu;
        if(fault==1) job.count--;
        if(fault==2) job.scales.x=-1;
        if(fault==3) bad.jointSource[0].geometricError=std::numeric_limits<float>::quiet_NaN();
        if(fault==4) bad.jointSource[0].minImpulse=2;
        if(fault==5) for(unsigned j=0;j<4;j++)
        {
            bad.jointSource[j].flags=Px1DConstraintFlag::eANGULAR_CONSTRAINT;
            bad.jointSource[j].solveHint=PxConstraintSolveHint::eEQUALITY;
        }
        if(fault==6) bad.jointFrames[bad.patches[32].bodyB].inertia2.z=std::numeric_limits<float>::infinity();
        if(fault==7) bad.jointFrames[bad.patches[32].bodyA].linearMass.w=-1;
        if(fault==8) bad.patches[32].reserved0=uint32_t(bad.jointInputs.size());
        if(!testBodies(pass,ref,bad,true,maxRotation,262144,&bad,&prepared)) return false;
    }
    cases=0;
    if(!regression::visitJointPrep([&](regression::ContactCase& c) {
        auto replay=c;
        const auto start=ref.tellg();
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&prepared) || !prepared.valid)
        {
            std::fprintf(stderr,"Joint prep case %u bodies=%u slabs=%u\n",cases,c.p.bodies,c.p.slabs);
            return false;
        }
        const auto end=ref.tellg();
        ref.seekg(start);
        if(!testBodies(pass,ref,replay,true,maxRotation,0,&replay,&routedJoints,nullptr,nullptr,true) ||
           !routedJoints.valid || ref.tellg()!=end)
        {
            std::fprintf(stderr,"Compact joint case %u bodies=%u slabs=%u\n",cases,c.p.bodies,c.p.slabs);
            return false;
        }
        ++cases;
        return true;
    })) return false;
    std::printf("TGS joint preparation: %u cases, %u joints, %u rows, %u broken, %u/%u differences, max abs %.9g, %u faults rejected\n",
                cases,prepared.jointCount,prepared.jointRows,prepared.brokenCount,prepared.differing,prepared.compared,double(prepared.maxAbs),jointFaults);
    std::printf("Compact joint routing: %u cases, %u joints, %u/%u differences, max abs %.9g\n",
                cases,routedJoints.jointCount,routedJoints.differing,routedJoints.compared,double(routedJoints.maxAbs));
    ContactStats generated;
    DeviceBuffers retained(pass.ctx);
    for(unsigned fault=0;fault<8;++fault)
    {
        regression::PrepCase bad(16,1,1,true,true);
        auto& m=bad.manifolds[0];
        unsigned flag=0;
        switch(fault)
        {
        case 0: m.firstPoint=0xffffffffu; flag=64|32; break;
        case 1: bad.indices[0]=bad.previousCount; flag=128|32; break;
        case 2: bad.cache[0].count=3; flag=128|32; break;
        case 3: m.patchIndex=bad.manifolds[1].patchIndex; flag=512; break;
        case 4: m.writeback=bad.manifolds[1].writeback; flag=512; break;
        case 5: m.writeback=uint32_t(bad.points.size()); flag=256; break;
        case 6: m.firstRow=bad.manifolds[1].firstRow; flag=16; break;
        case 7: m.firstRow=uint32_t(bad.rows.size()); flag=4|32; break;
        }
        if(!testBodies(pass,ref,bad,true,maxRotation,flag,&bad,&generated,&bad)) return false;
    }
    {
        regression::PrepCase bad(1,3,1,true,false);
        // A permutation preserves distinct addresses but changes FP32 reduction order.
        std::swap(bad.manifolds[0].outA,bad.manifolds[32].outA);
        if(!testBodies(pass,ref,bad,true,maxRotation,32,&bad,&generated,&bad)) return false;
    }
    std::printf("TGS prep validation: 9 faults detected, previous cache, rows and reports preserved\n");
    vk::TgsPartitionPlan plan;
    const uint32_t sizes[]={33,0,32,1,1,0,0,0,2};
    const uint32_t ends[]={4,4,5,6};
    if(!plan.build(sizes,9,4) || plan.count()!=69 || plan.slabs()!=3 || plan.partitions()!=4 ||
       !std::equal(ends,ends+4,plan.ends()) || plan.build(sizes,9,3) || plan.count() ||
       plan.build(sizes,9,64) || plan.build(sizes,9,0) || plan.build(sizes,0,4) ||
       plan.build(sizes+1,1,4) || plan.build(nullptr,1,1)) return false;
    const uint32_t overflow[]={0xffffffffu,2};
    if(plan.build(overflow,2,1)) return false;
    for(unsigned fault=1;fault<=8;++fault)
    {
        regression::PrepCase bad(33,1,1,true,true);
        const unsigned flag=fault==4 ? (2048|4|32) : fault==8 ? (4096|4|32) : 1024;
        if(!testBodies(pass,ref,bad,true,maxRotation,flag,&bad,&generated,&bad,nullptr,true,fault)) return false;
    }
    std::printf("TGS partition validation: 8 GPU faults detected, solver state and reports preserved\n");
    DeviceBuffers routedCache(pass.ctx),islandCache(pass.ctx);
    ContactStats routed,islandSolver;
    unsigned denseGraphs=0;
    unsigned reused=0,rebuilt=0,one=0,two=0,lastPoint=0;
    cases=0; maxRotation=0;
    if(!regression::visitPrep([&](regression::PrepCase& c) {
        const auto start=ref.tellg();
        const auto valid=std::count_if(c.manifolds.begin(),c.manifolds.end(),
            [](const vk::TgsManifold& m){ return m.bodyA!=PX_MAX_U32; });
        // Sparse masks have deliberately non-greedy lane assignments.
        // Keep them in both original tests without forcing re-coloring.
        if(size_t(valid)==c.ends.size()*c.p.slabs*(c.p.bodies/2))
        {
            auto replay=c;
            float rotation=0;
            if(!testBodies(pass,ref,replay,true,rotation,0,&replay,&islandSolver,&replay,&islandCache.device[7],
                           true,0,nullptr,nullptr,true) || !ref.seekg(start))
            {
                std::fprintf(stderr,"Dynamic graph solver mismatch case %u\n",cases);
                return false;
            }
            ++denseGraphs;
        }
        auto shuffled=c;
        if(!testBodies(pass,ref,shuffled,true,maxRotation,0,&shuffled,&routed,&shuffled,&routedCache.device[7],true))
        {
            std::fprintf(stderr,"GPU routing failure in case %u\n",cases);
            return false;
        }
        if(!ref.seekg(start)) return false;
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&generated,&c,&retained.device[7]))
        {
            std::fprintf(stderr,"Prep case %u, bodies %u slabs %u previous %u invDt %g\n",
                         cases,c.p.bodies,c.p.slabs,c.previousCount,double(c.invDt));
            return false;
        }
        for(size_t j=0;j<c.patches.size();++j)
        {
            const auto& f=c.cache[c.previousCount+j];
            if(f.count==1) ++one;
            if(f.count==2) ++two;
            if(f.count==2 && f.id1==254) ++lastPoint;
            if(c.historyStep>1 && f.count)
            {
                if(f.id0==255) ++reused;
                else if(c.cache[j].count) ++rebuilt;
            }
        }
        ++cases;
        return true;
    },false)) return false;
    std::printf("TGS preparation through writeback: %u cases, max abs %.9g, max quaternion component error %.9g\n",
                cases,double(generated.maxAbs),double(maxRotation));
    std::printf("Generated: %u/%u numeric differences, %u single, %u double, history %u reused, %u rebuilt\n",
                generated.differing,generated.compared,one,two,reused,rebuilt);
    std::printf("GPU routing: %u shuffled compact inputs, exact references, max abs %.9g\n",cases,double(routed.maxAbs));
    std::printf("Dynamic island routes: %u graphs, %u/%u differences, max abs %.9g\n",
                denseGraphs,islandSolver.differing,islandSolver.compared,double(islandSolver.maxAbs));
    if(!islandSolver.valid || denseGraphs!=64) return false;
    std::printf("GPU row allocation: %u actual rows within %u reserved slots\n",routed.packedRows,routed.reservedRows);
    ContactStats statics;
    for(unsigned fault=0;fault<8;++fault)
    {
        regression::StaticCase bad(17,fault%2!=0,3,9,true);
        auto& m=bad.manifolds[bad.p.averageBase/192*32];
        switch(fault)
        {
        case 0: m.entry=1; break;
        case 1: m.entry=0xffffffffu; break;
        case 2: m.bodyA=bad.p.start-1; break;
        case 3: m.bodyB=bad.p.start; break;
        case 4: bad.frames[1].linearMass.w=1; break;
        case 5: bad.frames[2].inertia1.y=0.5f; break;
        case 6: bad.frames[1].kinematic=0; break;
        case 7: bad.frames[0].kinematic=1; break;
        }
        if(!testBodies(pass,ref,bad,true,maxRotation,8192,&bad,&statics,&bad,nullptr,true)) return false;
    }
    std::printf("Static routing: 8 faults detected, solver state and reports preserved\n");
    DeviceBuffers staticHistory(pass.ctx);
    unsigned staticReused=0,staticRebuilt=0,movingLoaded=0;
    unsigned platformReused=0,platformSeparated=0;
    cases=0; maxRotation=0;
    if(!regression::visitStatic([&](regression::StaticCase& c) {
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&statics,&c,&staticHistory.device[7],true) || !statics.valid)
        {
            std::fprintf(stderr,"Static case %u bodies %u dyn batches %u width %u\n",cases,c.p.bodies,c.p.averageBase/192,c.staticWidth);
            return false;
        }
        for(size_t i=c.p.averageBase/192*32;i<c.patches.size();++i)
        {
            const auto& h=c.patches[i];
            if(h.bodyB && c.report[c.manifolds[i].writeback]>0.f) ++movingLoaded;
            if(c.historyStep>1)
            {
                const auto& f=c.cache[c.previousCount+i];
                if(f.count && f.id0==255) ++staticReused;
                else if(f.count && c.cache[i].count) ++staticRebuilt;
                if(h.bodyB==1 && f.count)
                {
                    if(c.historyStep==4)
                    {
                        if(f.id0==255) return false;
                        ++platformSeparated;
                    }
                    else if(f.id0==255) ++platformReused;
                }
            }
        }
        ++cases;
        return true;
    },false)) return false;
    std::printf("Static and kinematic contacts: %u cases, %u rows, %u/%u differences, max abs %.9g, quaternion %.9g\n",
                cases,statics.packedRows,statics.differing,statics.compared,double(statics.maxAbs),double(maxRotation));
    std::printf("Static work: %u slots for %u patches, %u loaded kinematic patches, history %u reused, %u rebuilt\n",
                statics.staticJobs,statics.staticLanes,movingLoaded,staticReused,staticRebuilt);
    std::printf("Moving platform: %u retained anchors, %u rejected after separation\n",platformReused,platformSeparated);
    ContactStats combined;
    unsigned mixedGraphs=0;
    for(unsigned fault=0;fault<5;++fault)
    {
        regression::StaticCase bad(17,false,3,5,true);
        regression::addStaticJoints(bad,true);
        auto& m=bad.manifolds[0];
        unsigned expected=8192;
        if(fault==0) m.entry=1;
        if(fault==1) m.entry=bad.staticJointCounts[0];
        if(fault==2) bad.manifolds[bad.staticJointCounts[0]].entry=bad.staticCounts[0];
        if(fault==3) { m.jointIndex=PX_MAX_U32; expected=262144; }
        if(fault==4) { m.count=21; expected=131072|8192; }
        if(!testBodies(pass,ref,bad,true,maxRotation,expected,&bad,&combined,&bad,nullptr,true)) return false;
    }
    cases=0; maxRotation=0;
    if(!regression::visitStaticJoints([&](regression::StaticCase& c) {
        // CUDA's incremental partitioner assigns only a world B to the
        // static joint list. Also test explicit moving static packets.
        const bool islands=c.manifolds[c.p.averageBase/192*32].bodyB==0;
        if(islands) ++mixedGraphs;
        if(!testBodies(pass,ref,c,true,maxRotation,0,&c,&combined,&c,nullptr,true,0,nullptr,nullptr,islands) ||
           !combined.valid)
        {
            std::fprintf(stderr,"Mixed static case %u bodies %u dyn batches %u width %u\n",cases,c.p.bodies,c.p.averageBase/192,c.staticWidth);
            return false;
        }
        ++cases;
        return true;
    })) return false;
    std::printf("Mixed static TGS: %u cases, %u joints, %u rows, %u broken, %u loaded contacts, %u/%u differences, max abs %.9g, quaternion %.9g\n",
                cases,combined.jointCount,combined.jointRows,combined.brokenCount,combined.loaded,
                combined.differing,combined.compared,double(combined.maxAbs),double(maxRotation));
    std::printf("Mixed static TGS: %u SDK island graphs, 5 invalid packets rejected\n",mixedGraphs);
    if(!combined.loaded || !combined.brokenCount || !combined.jointRows || mixedGraphs*2!=cases) return false;
    using regression::mesh::Kind;
    return platformReused && platformSeparated && staticReused && staticRebuilt && movingLoaded && statics.staticJobs<statics.staticLanes &&
           statics.valid && statics.loaded && generated.valid && routed.valid && routed.compared==generated.compared && routed.differing==generated.differing &&
           one && two && reused && rebuilt && lastPoint && testFrames(pass,ref) && runPrimitives(pass.ctx,ref) &&
           runMeshes(pass.ctx,ref,Kind::Candidates) &&
           runMeshes(pass.ctx,ref,Kind::Sphere) && runMeshes(pass.ctx,ref,Kind::Sphere,true) &&
           runMeshes(pass.ctx,ref,Kind::Capsule) && runMeshes(pass.ctx,ref,Kind::Capsule,true) &&
           runMeshes(pass.ctx,ref,Kind::Box) && runMeshes(pass.ctx,ref,Kind::Box,true) &&
           runMeshes(pass.ctx,ref,Kind::Hull) && runMeshes(pass.ctx,ref,Kind::Hull,true) &&
           regression::sdf::run(pass.ctx,ref,checkSdfSolver) &&
           regression::articulation::run(pass.ctx,ref) &&
           ref.peek()==std::char_traits<char>::eof();
}
}

int main(int argc,char** argv)
{
    if(!regressionDevice::parse(argc,argv,2)) return 2;
    std::ifstream reference(argv[1],std::ios::binary);
    if(!reference) return 3;
    char format[sizeof(regression::referenceFormat)];
    if(!reference.read(format,sizeof(format)) || std::memcmp(format,regression::referenceFormat,sizeof(format)))
    {
        std::fprintf(stderr,"Incompatible TGS reference. Regenerate using this revision of TgsReference.cu.\n");
        return 3;
    }
    Errors errors;
    PxDefaultAllocator allocator;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 4;
    auto& config=regressionDevice::config;
    config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,config);
    if(!context) return 5;
    regressionDevice::report(*context);
    bool ok;
    {
        vk::TgsAverage kernel(*static_cast<vk::Context*>(context));
        vk::TgsBodies pipeline(*static_cast<vk::Context*>(context));
        ok=testSceneMeshQueries(kernel.ctx) && testSceneBodies(kernel.ctx) &&
           testDirectRigid(kernel.ctx,reference) && testRigidShapes(kernel.ctx,reference) &&
           testD6(kernel.ctx,reference) && testThresholdKernel(kernel.ctx) && testSleepingContacts() && testJointIslands() && testLinkIslands(kernel.ctx) &&
           run(kernel,reference) && runBodies(pipeline,reference);
    }
    context->release();
    foundation->release();
    return ok && !errors.failed ? 0 : 6;
}
