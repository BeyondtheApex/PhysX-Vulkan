// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveCases.h"
#include "cudaNpCommon.h"
#include "PxgConvexConvexShape.h"
#include "PxgContactManager.h"
#include "PxsCachedTransform.h"
#include "PxsContactManagerState.h"
#include "PxsMaterialCore.h"
#include "PxContact.h"

extern "C" __global__ void sphereNphase_Kernel(PxU32,PxReal,const PxgContactManagerInput*,PxsContactManagerOutput*,
    PxgShape*,const PxsCachedTransform*,const PxReal*,const PxsMaterialData*,PxU8*,PxU8*,PxgPatchAndContactCounters*,
    PxU32*,PxU32*,PxU8*,PxU8*,PxU8*,PxU32,PxU32,PxU32);

// Convert addresses to manager-local records after the original kernel runs.
// Allocation order may vary across CUDA launches.
static void cudaPrimitives(regression::primitive::Case& c)
{
    using namespace regression::primitive;
    const unsigned n=unsigned(c.pairs.size());
    std::vector<PxgContactManagerInput> pairs(n);
    std::vector<PxsContactManagerOutput> outputs(n);
    std::vector<PxgShape> shapes(c.shapes.size());
    std::vector<PxsCachedTransform> poses(c.poses.size());
    std::vector<float> distances(poses.size()),forces(2*n);
    std::vector<PxsMaterialData> materials(c.materials.size());
    std::vector<PxContactPatch> patches(n);
    std::vector<PxContact> points(2*n);
    std::vector<PxU32> touches(n),changes(n);
    for(unsigned i=0;i<n;++i)
    {
        const auto& p=c.pairs[i];
        pairs[i]={p.shape0,p.shape1,p.transform0,p.transform1};
        std::memcpy(&outputs[i].allflagsStart,&c.results[i].state,4);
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
    auto* touch=upload(touches.data(),n);
    auto* change=upload(changes.data(),n);
    PxgPatchAndContactCounters counters={};
    auto* count=upload(&counters);
    sphereNphase_Kernel<<<(n+127)/128,128>>>(n,1.f,inputs,out,geom,transforms,offsets,mats,contacts,stream,
        count,touch,change,stream,contacts,force,n*sizeof(PxContactPatch),2*n*sizeof(PxContact),2*n*sizeof(float));
    CUDA_CALL(cudaGetLastError());
    CUDA_CALL(cudaMemcpy(&counters,count,sizeof(counters),cudaMemcpyDeviceToHost));
    if(counters.overflowError) std::exit(8);
    CUDA_CALL(cudaMemcpy(outputs.data(),out,n*sizeof(outputs[0]),cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(touches.data(),touch,n*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(changes.data(),change,n*4,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(patches.data(),stream,counters.patchesBytes,cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(points.data(),contacts,counters.contactsBytes,cudaMemcpyDeviceToHost));
    unsigned total=0,loaded=0;
    for(unsigned i=0;i<n;++i)
    {
        const auto& o=outputs[i];
        auto& r=c.results[i];
        r={};
        std::memcpy(&r.state,&o.allflagsStart,4);
        r.touchChanged=touches[i];
        r.patchChanged=changes[i];
        r.count=o.nbContacts;
        if(!r.count) continue;
        const size_t index=(uintptr_t(o.contactPatches)-uintptr_t(stream))/sizeof(PxContactPatch);
        const size_t start=(uintptr_t(o.contactPoints)-uintptr_t(contacts))/sizeof(PxContact);
        if(index>=n || start+r.count>points.size() || r.count>2 || o.nbPatches!=1) std::exit(8);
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
            r.points[j]={pt.contact.x,pt.contact.y,pt.contact.z,pt.separation};
        }
        total+=r.count;
        ++loaded;
    }
    if(counters.patchesBytes!=loaded*sizeof(PxContactPatch) || counters.contactsBytes!=total*sizeof(PxContact) ||
       counters.forceAndIndiceBytes!=total*sizeof(float)) std::exit(8);
    for(void* ptr:std::initializer_list<void*>{inputs,out,geom,transforms,offsets,mats,contacts,stream,force,touch,change,count})
        CUDA_CALL(cudaFree(ptr));
}

static bool writePrimitives(FILE* file)
{
    unsigned total=0;
    for(auto n:regression::primitive::sizes)
    {
        regression::primitive::Case c(n);
        for(unsigned step=0;step<regression::primitive::steps;++step)
        {
            c.setPoses(step);
            cudaPrimitives(c);
            if(std::fwrite(c.results.data(),sizeof(c.results[0]),n,file)!=n) return false;
            total+=n;
        }
    }
    std::printf("Upstream sphereNphase_Kernel: %u pairs\n",total);
    return true;
}
