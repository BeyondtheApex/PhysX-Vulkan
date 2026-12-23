// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveCases.h"
#include <algorithm>
#include "cudaNpCommon.h"
#include "PxgPersistentContactManifold.h"
#include "convex/GuConvexMesh.h"
using physx::Gu::ConvexHullData;
using physx::Gu::HullPolygonData;
#include "ReferenceBoxHull.inl"
#include "PxgConvexConvexShape.h"
#include "PxgContactManager.h"
#include "PxsCachedTransform.h"
#include "PxsContactManagerState.h"
#include "PxsMaterialCore.h"
#include "PxContact.h"
#include "PxgNpKernelIndices.h"
#include "../../source/vulkan/ContactChangeData.h"

extern "C" __global__ void convexConvexNphase_stage1Kernel(PxU32,PxReal,const PxgContactManagerInput*,
    const PxsCachedTransform*,PxgShape*,PxgPersistentContactManifold*,PxU32*);
extern "C" __global__ void convexConvexNphase_stage2Kernel(PxU32,PxReal,const PxU32*,const PxgContactManagerInput*,
    PxgPersistentContactManifold*,PxgShape*,const PxsCachedTransform*,const PxReal*);
extern "C" __global__ void finishContactsKernel(PxU32,const PxgContactManagerInput*,PxsContactManagerOutput*,
    PxgPersistentContactManifold*,PxgShape*,const PxsCachedTransform*,const PxReal*,const PxsMaterialData*,
    PxU8*,PxU8*,bool,PxgPatchAndContactCounters*,PxU32*,PxU32*,PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32);

extern "C" __global__ void convexPlaneNphase_Kernel(PxU32,const PxgContactManagerInput*,PxsContactManagerOutput*,
    PxgShape*,const PxsCachedTransform*,const PxReal*,const PxsMaterialData*,PxU8*,PxU8*,PxgPersistentContactManifold*,
    PxgPatchAndContactCounters*,PxU32*,PxU32*,PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32,PxReal);

extern "C" __global__ void boxBoxNphase_Kernel(PxU32,const PxgContactManagerInput*,PxsContactManagerOutput*,
    PxgShape*,const PxsCachedTransform*,const PxReal*,const PxsMaterialData*,PxU8*,PxU8*,PxgPatchAndContactCounters*,
    PxU32*,PxU32*,PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32,PxReal);

extern "C" __global__ void sphereNphase_Kernel(PxU32,PxReal,const PxgContactManagerInput*,PxsContactManagerOutput*,
    PxgShape*,const PxsCachedTransform*,const PxReal*,const PxsMaterialData*,PxU8*,PxU8*,PxgPatchAndContactCounters*,
    PxU32*,PxU32*,PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32);

extern "C" __global__ void prepareLostFoundPairs_Stage1(const PxU32*,PxU32*,PxU32*,PxU32);
extern "C" __global__ void prepareLostFoundPairs_Stage2(const PxU32*,const PxU32*,const PxsContactManagerOutput*,
    PxsContactManagerOutputCounts*,PxsContactManager**,uint2*,PxU32*,PxU32,PxsContactManager**);

static void writeChanges(FILE* file,unsigned n,PxU32* flags,PxsContactManagerOutput* managers,
                         const PxgPatchAndContactCounters& counters)
{
    constexpr unsigned grid=PxgNarrowPhaseGridDims::COMPACT_LOST_FOUND_PAIRS;
    constexpr unsigned block=PxgNarrowPhaseBlockDims::COMPACT_LOST_FOUND_PAIRS;
    std::vector<unsigned> scratch(2*n),blocks(grid+1);
    std::vector<PxsContactManagerOutputCounts> counts(2*n);
    std::vector<PxsContactManager*> map(n),slots(2*n);
    // The CUDA kernel copies opaque host identities without dereferencing.
    // Use the address of each unique, aligned host record as the token.
    std::vector<PxsContactManagerOutput> records(n);
    for(unsigned i=0;i<n;++i) map[i]=reinterpret_cast<PxsContactManager*>(&records[i]);
    uint2 size={};
    auto* prefix=upload(scratch.data(),2*n);
    auto* accum=upload(blocks.data(),blocks.size());
    auto* src=upload(map.data(),n);
    auto* dst=upload(slots.data(),2*n);
    auto* changes=upload(counts.data(),2*n);
    auto* lengths=upload(&size);
    prepareLostFoundPairs_Stage1<<<grid,dim3(32,block/32)>>>(flags,prefix,accum,n);
    CUDA_CALL(cudaGetLastError());
    prepareLostFoundPairs_Stage2<<<grid,dim3(32,block/32)>>>(flags,prefix,managers,changes,dst,lengths,accum,n,src);
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(&size,lengths,sizeof(size),cudaMemcpyDeviceToHost));
    if(size.x>n || size.y<size.x || size.y-size.x>n) std::exit(9);
    CUDA_CALL(cudaMemcpy(counts.data(),changes,size.y*sizeof(counts[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(slots.data(),dst,size.y*sizeof(slots[0]),cudaMemcpyDeviceToHost));
    const vk::ContactChangeHeader h={0,n,size.x,size.y,unsigned(counters.patchesBytes/sizeof(PxContactPatch)),
        unsigned(counters.contactsBytes/sizeof(PxContact)),0,0};
    if(std::fwrite(&h,sizeof(h),1,file)!=1) std::exit(5);
    std::vector<vk::ContactChange> result(size.y);
    for(unsigned i=0;i<size.y;++i)
    {
        const auto offset=uintptr_t(slots[i])-uintptr_t(records.data());
        const auto index=offset/sizeof(records[0]);
        if(index>=n || slots[i]!=map[index]) std::exit(9);
        const auto& c=counts[i];
        result[i]={unsigned(index),c.nbPatches,c.prevPatches,c.statusFlag,0};
    }
    if(size.y && std::fwrite(result.data(),sizeof(result[0]),size.y,file)!=size.y) std::exit(5);
    for(void* ptr:std::initializer_list<void*>{prefix,accum,src,dst,changes,lengths}) CUDA_CALL(cudaFree(ptr));
}

// Convert addresses to manager-local records after the original kernel runs.
// Allocation order may vary across CUDA launches.
static void cudaPrimitives(regression::primitive::Case& c,FILE* events=nullptr,
                           std::vector<vk::TgsVector>* extra=nullptr,
                           PxgPersistentContactManifold* pcm=nullptr,void* hull=nullptr,bool averagePoint=false)
{
    using namespace regression::primitive;
    // finishContactsKernel uses FULL_MASK shuffles in its conditional
    // four-lane average. Keep all eight groups on the same branch, even
    // for a partial final batch. Only the CUDA oracle needs replication.
    const unsigned copies=averagePoint ? 8u : 1u;
    const unsigned logical=unsigned(c.pairs.size()),n=copies*logical;
    const unsigned limit=extra ? 6 : 2;
    if(extra) extra->resize(4*logical);
    std::vector<PxgContactManagerInput> pairs(n);
    std::vector<PxsContactManagerOutput> outputs(n);
    std::vector<PxgShape> shapes(c.shapes.size());
    std::vector<PxsCachedTransform> poses(c.poses.size());
    std::vector<float> distances(poses.size()),forces(limit*n);
    std::vector<PxsMaterialData> materials(c.materials.size());
    std::vector<PxContactPatch> patches(n);
    std::vector<PxContact> points(limit*n);
    std::vector<PxU32> touches(n),changes(n);
    for(unsigned i=0;i<n;++i)
    {
        const auto& p=c.pairs[i/copies];
        pairs[i]={p.shape0,p.shape1,p.transform0,p.transform1};
        std::memcpy(&outputs[i].allflagsStart,&c.results[i/copies].state,4);
    }
    for(unsigned i=0;i<poses.size();++i)
    {
        const auto& p=c.poses[i];
        const auto& q=p.rotation;
        poses[i].transform=PxTransform(xyz(p.positionDistance),PxQuat(q.x,q.y,q.z,q.w));
        distances[i]=p.positionDistance.w;
    }
    for(unsigned i=0;i<shapes.size();++i)
    {
        const auto& s=c.shapes[i];
        shapes[i].type=s.type;
        shapes[i].scale.rotation=PxQuat(PxIdentity);
        shapes[i].hullOrMeshPtr=reinterpret_cast<size_t>(hull);
        shapes[i].scale.scale=PxVec3(s.x,s.y,s.z);
        shapes[i].materialIndex=s.material;
    }
    for(unsigned i=0;i<materials.size();++i)
    {
        const auto& src=c.materials[i];
        auto& m=materials[i];
        m.staticFriction=src.staticFriction;
        m.dynamicFriction=src.dynamicFriction;
        m.restitution=src.restitution;
        m.damping=src.damping;
        m.flags=PxMaterialFlags(PxU16(src.flags));
        m.fricCombineMode=PxU8(src.frictionMode);
        m.restCombineMode=PxU8(src.restitutionMode);
        m.dampingCombineMode=PxU8(src.dampingMode);
    }
    auto* inputs=upload(pairs.data(),n);
    auto* out=upload(outputs.data(),n);
    auto* geom=upload(shapes.data(),shapes.size());
    auto* transforms=upload(poses.data(),poses.size());
    auto* offsets=upload(distances.data(),distances.size());
    auto* mats=upload(materials.data(),materials.size());
    auto* contacts=reinterpret_cast<PxU8*>(upload(points.data(),points.size()));
    auto* stream=reinterpret_cast<PxU8*>(upload(patches.data(),n));
    auto* force=reinterpret_cast<PxU8*>(upload(forces.data(),forces.size()));
    PxU32* touch=nullptr;
    CUDA_CALL(cudaMalloc(&touch,2*n*sizeof(PxU32)));
    auto* change=touch+n;
    PxgPatchAndContactCounters counters={};
    auto* count=upload(&counters);
    if(pcm && (c.shapes.front().type==2 || c.shapes.front().type==0 || c.shapes[1].type==5))
    {
        convexConvexNphase_stage1Kernel<<<(n+31)/32,dim3(32,4)>>>(n,1.f,inputs,transforms,geom,pcm,touch);
        CUDA_CALL(cudaGetLastError());
        convexConvexNphase_stage2Kernel<<<n,32>>>(n,1.f,touch,inputs,pcm,geom,transforms,offsets);
        CUDA_CALL(cudaGetLastError());
        finishContactsKernel<<<(n+127)/128,dim3(32,4)>>>(n,inputs,out,pcm,geom,transforms,offsets,mats,
            contacts,stream,averagePoint,count,touch,change,stream,contacts,force,n*sizeof(PxContactPatch),
            6*n*sizeof(PxContact),6*n*sizeof(float));
    }
    else if(pcm)
        convexPlaneNphase_Kernel<<<(n+3)/4,dim3(32,4)>>>(n,inputs,out,geom,transforms,offsets,mats,contacts,stream,pcm,
            count,touch,change,stream,contacts,force,n*sizeof(PxContactPatch),6*n*sizeof(PxContact),6*n*sizeof(float),1.f);
    else if(extra)
        boxBoxNphase_Kernel<<<(n+15)/16,64>>>(n,inputs,out,geom,transforms,offsets,mats,contacts,stream,
            count,touch,change,stream,contacts,force,n*sizeof(PxContactPatch),6*n*sizeof(PxContact),6*n*sizeof(float),1.f);
    else
        sphereNphase_Kernel<<<(n+127)/128,128>>>(n,1.f,inputs,out,geom,transforms,offsets,mats,contacts,stream,
        count,touch,change,stream,contacts,force,n*sizeof(PxContactPatch),2*n*sizeof(PxContact),2*n*sizeof(float));
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(&counters,count,sizeof(counters),cudaMemcpyDeviceToHost));
    if(counters.overflowError) std::exit(8);
    if(events && averagePoint)
    {
        PxsContactManagerOutput* compact=nullptr;
        PxU32* flags=nullptr;
        constexpr auto bytes=sizeof(PxsContactManagerOutput);
        CUDA_CALL(cudaMalloc(&compact,logical*bytes));
        CUDA_CALL(cudaMalloc(&flags,2*logical*sizeof(PxU32)));
        CUDA_CALL(cudaMemcpy2D(compact,bytes,out,copies*bytes,bytes,logical,cudaMemcpyDeviceToDevice));
        CUDA_CALL(cudaMemcpy2D(flags,4,touch,copies*4,4,2*logical,cudaMemcpyDeviceToDevice));
        auto reduced=counters;
        reduced.patchesBytes/=copies;
        reduced.contactsBytes/=copies;
        reduced.forceAndIndiceBytes/=copies;
        writeChanges(events,logical,flags,compact,reduced);
        CUDA_CALL(cudaFree(compact));
        CUDA_CALL(cudaFree(flags));
    }
    else if(events) writeChanges(events,n,touch,out,counters);
    CUDA_CALL(cudaMemcpy(outputs.data(),out,n*sizeof(outputs[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(touches.data(),touch,n*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(changes.data(),change,n*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(patches.data(),stream,counters.patchesBytes,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(points.data(),contacts,counters.contactsBytes,cudaMemcpyDeviceToHost));
    unsigned total=0,loaded=0;
    for(unsigned i=0;i<n;++i)
    {
        const auto& o=outputs[i];
        if(i%copies)
        {
            const unsigned first=i-i%copies;
            const auto& prev=outputs[first];
            if(o.nbContacts!=prev.nbContacts || o.nbPatches!=prev.nbPatches ||
               touches[i]!=touches[first] || changes[i]!=changes[first] ||
               std::memcmp(&o.allflagsStart,&prev.allflagsStart,4)) std::exit(8);
            if(o.nbContacts)
            {
                const size_t a=uintptr_t(o.contactPoints)-uintptr_t(contacts);
                const size_t b=uintptr_t(prev.contactPoints)-uintptr_t(contacts);
                const size_t length=o.nbContacts*sizeof(PxContact);
                if(a>counters.contactsBytes || length>counters.contactsBytes-a ||
                   std::memcmp(reinterpret_cast<const PxU8*>(points.data())+a,
                               reinterpret_cast<const PxU8*>(points.data())+b,length)) std::exit(8);
            }
            continue;
        }
        auto& r=c.results[i/copies];
        r={};
        std::memcpy(&r.state,&o.allflagsStart,4);
        r.touchChanged=touches[i];
        r.patchChanged=changes[i];
        r.count=o.nbContacts;
        if(!r.count) continue;
        const size_t index=(uintptr_t(o.contactPatches)-uintptr_t(stream))/sizeof(PxContactPatch);
        const size_t start=(uintptr_t(o.contactPoints)-uintptr_t(contacts))/sizeof(PxContact);
        if(index>=n || start+r.count>points.size() || r.count>limit || o.nbPatches!=1) std::exit(8);
        const auto& h=patches[index];
        if(h.startContactIndex || h.internalFlags || h.nbContacts!=r.count) std::exit(8);
        r.normalRestitution={h.normal.x,h.normal.y,h.normal.z,h.restitution};
        r.staticFriction=h.staticFriction;
        r.dynamicFriction=h.dynamicFriction;
        r.damping=h.damping;
        r.material0=h.materialIndex0;
        r.material1=h.materialIndex1;
        r.flags=h.materialFlags;
        for(unsigned j=0;j<r.count;++j)
        {
            const auto& pt=points[start+j];
            auto& target=j<2 ? r.points[j] : (*extra)[4*(i/copies)+j-2];
            target={pt.contact.x,pt.contact.y,pt.contact.z,pt.separation};
        }
        total+=r.count;
        ++loaded;
    }
    if(counters.patchesBytes!=copies*loaded*sizeof(PxContactPatch) || counters.contactsBytes!=copies*total*sizeof(PxContact) ||
       counters.forceAndIndiceBytes!=copies*total*sizeof(float)) std::exit(8);
    for(void* ptr:std::initializer_list<void*>{inputs,out,geom,transforms,offsets,mats,contacts,stream,force,touch,count})
        CUDA_CALL(cudaFree(ptr));
}

static bool writePrimitives(FILE* file)
{
    auto boxes=regression::primitive::boxCases();
    std::vector<vk::TgsVector> extra;
    cudaPrimitives(boxes,file,&extra);
    const size_t length=boxes.results.size();
    if(std::fwrite(boxes.results.data(),sizeof(boxes.results[0]),length,file)!=length ||
       std::fwrite(extra.data(),sizeof(extra[0]),extra.size(),file)!=extra.size()) return false;
    std::printf("Upstream boxBoxNphase_Kernel: %zu pairs\n",length);
    {
        using namespace regression::primitive;
        std::vector<PxU8> blob(computeBoxHullByteSize());
        layOutBoxHull(blob.data());
        auto* hull=upload(blob.data(),blob.size());
        for(bool average : {false,true})
        for(unsigned mode=average ? 1u : 0u;mode<6;++mode)
        {
            const unsigned pairs=mode>=4 ? polyCount : mode ? capsuleBoxCount : planeCount;
            const unsigned frames=mode ? capsuleBoxSteps : planeSteps;
            std::vector<PxgPersistentContactManifold> history(pairs*(average ? 8u : 1u));
            for(auto& h:history) h.clear();
            auto* pcm=upload(history.data(),history.size());
            Case c(pairs);
            extra.clear();
            for(unsigned step=0;step<frames;step++)
            {
                if(step)
                {
                    std::reverse(c.results.begin(),c.results.end());
                    CUDA_CALL(cudaMemcpy(history.data(),pcm,history.size()*sizeof(history[0]),cudaMemcpyDeviceToHost));
                    std::reverse(history.begin(),history.end());
                    CUDA_CALL(cudaMemcpy(pcm,history.data(),history.size()*sizeof(history[0]),cudaMemcpyHostToDevice));
                }
                if(mode>=4) polyCases(c,step,mode==5);
                else if(mode>=2) roundedHullCases(c,step,mode==3);
                else if(mode) capsuleBoxCases(c,step);
                else planeCases(c,step);
                cudaPrimitives(c,file,&extra,pcm,hull,average);
                if(!mode && step==1 && (c.results.back().count!=4 || c.results.back().points[0].w<=0.03125f)) return false;
                if(std::fwrite(c.results.data(),sizeof(c.results[0]),pairs,file)!=pairs ||
                   std::fwrite(extra.data(),sizeof(extra[0]),extra.size(),file)!=extra.size()) return false;
            }
            CUDA_CALL(cudaFree(pcm));
        }
        CUDA_CALL(cudaFree(hull));
        std::printf("Upstream convexConvexNphase and finishContactsKernel with and without average point: %u box-hull and %u hull-hull pairs\n",
                    polyCount*capsuleBoxSteps,polyCount*capsuleBoxSteps);
        std::printf("Upstream convexPlaneNphase_Kernel: %u pairs\n",planeCount*planeSteps);
        std::printf("Upstream convexConvexNphase and finishContactsKernel: %u capsule-box pairs\n",
                    capsuleBoxCount*capsuleBoxSteps);
        std::printf("Upstream convexConvexNphase and finishContactsKernel: %u capsule-hull and %u sphere-hull pairs\n",
                    capsuleBoxCount*capsuleBoxSteps,capsuleBoxCount*capsuleBoxSteps);
    }
    unsigned total=0;
    for(auto n:regression::primitive::sizes)
    {
        regression::primitive::Case c(n);
        for(unsigned step=0;step<regression::primitive::steps;++step)
        {
            c.setPoses(step);
            cudaPrimitives(c,file);
            if(std::fwrite(c.results.data(),sizeof(c.results[0]),n,file)!=n) return false;
            total+=n;
        }
    }
    std::printf("Upstream sphereNphase_Kernel: %u pairs\n",total);
    // Use identity-keyed state on the reference side. No Vulkan slot map.
    using namespace regression::primitive;
    std::vector<unsigned> history(capacity,8u<<16);
    for(unsigned step=0;step<5;++step)
    {
        if(step==1) history[1]=history[130]=8u<<16;
        if(step==3)
        {
            history.assign(capacity,8u<<16);
            continue;
        }
        const auto ids=managerOrder(step);
        auto c=managerCase(step,ids);
        for(unsigned i=0;i<ids.size();++i) c.results[i].state=history[ids[i]];
        cudaPrimitives(c,file);
        for(unsigned i=0;i<ids.size();++i) history[ids[i]]=c.results[i].state;
        if(std::fwrite(c.results.data(),sizeof(c.results[0]),ids.size(),file)!=ids.size()) return false;
    }
    return true;
}
