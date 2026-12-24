// SPDX-License-Identifier: Apache-2.0
#include "VolumePlan.h"
#include "GuTetrahedronMesh.h"
#include "NpShape.h"
#include "foundation/PxInlineArray.h"
#include <cstring>

namespace physx { namespace vk {
namespace {
bool validElastic(const VolumePlan::Material& mat)
{
    return PxIsFinite(mat.young) && PxIsFinite(mat.poisson) && PxIsFinite(mat.damping) &&
           mat.young>=0 && mat.poisson>=0 && mat.poisson<=.5f && mat.damping>=0 && mat.model<=1;
}

void writeElastic(PxU32* item,PxU32 arity,const VolumePlan::Material& mat)
{
    const float values[]={mat.young,mat.poisson,mat.damping,float(mat.model)};
    std::memcpy(item+(arity==1?20:12),values,16);
}
}

bool VolumePlan::refresh(const Material* materials,PxU32 count)
{
    if(!materials || materialSlots.empty()) return false;
    for(PxU16 slot:materialSlots)
        if(slot>=count || !validElastic(materials[slot])) return false;
    const PxU32 arity=plan.arity;
    auto* item=words.begin()+geometry.inputBytes()/4+4;
    for(PxU16 slot:materialSlots)
    {
        writeElastic(item,arity,materials[slot]);
        item+=arity==1?24:16+12*arity;
    }
    return true;
}

bool VolumePlan::refresh(PxScene& scene,Context& context,const PxShape& shape)
{
    const auto& core=static_cast<const NpShape&>(shape).getCore();
    if(!(core.mShapeCoreFlags & PxShapeCoreFlag::eDEFORMABLE_VOLUME_SHAPE)) return false;
    const PxU32 count=shape.getNbMaterials();
    PxInlineArray<PxDeformableVolumeMaterial*,4> sources;
    PxInlineArray<Material,4> resolved;
    if(!count || !sources.resize(count,nullptr) || !resolved.resize(count,Material{}) ||
       shape.getDeformableVolumeMaterials(sources.begin(),count)!=count) return false;
    for(PxU32 i=0;i<count;++i)
        if(!sources[i] || !DeformableMaterials::snapshot(scene,context,*sources[i],resolved[i])) return false;
    return refresh(resolved.begin(),count);
}

bool VolumePlan::build(const PxDeformableVolumeMesh& asset,const Material* materials,PxU32 count,
                       const PxQuat& rotation,PxU64 maxBufferBytes)
{
    return build(asset.getDeformableVolumeAuxData(),asset.getSimulationMesh(),asset.getCollisionMesh(),
                 materials,count,rotation,maxBufferBytes);
}

bool VolumePlan::build(const PxDeformableVolumeAuxData* auxiliary,const PxTetrahedronMesh* simulation,
                       const PxTetrahedronMesh* collision,const Material* materials,PxU32 count,
                       const PxQuat& rotation,PxU64 maxBufferBytes)
{
    const auto* aux=static_cast<const Gu::DeformableVolumeAuxData*>(auxiliary);
    const auto* sim=static_cast<const Gu::TetrahedronMesh*>(simulation);
    if(!aux || !sim || !collision || !count || !materials || !rotation.isUnit() ||
       !aux->matchesSimulation(*sim) || !aux->matchesCollision(*collision) ||
       !aux->mGMAccumulatedPartitionsCP || !aux->mGridModelOrderedTetrahedrons ||
       !aux->mGridModelTetraRestPoses || !aux->mGMPullIndices || !aux->mVertsRemapInGridModel ||
       !aux->mVertsBarycentricInGridModel || !sim->getTetrahedrons()) return false;
    const PxU32 n=sim->getNbVertices(),t=sim->getNbTetrahedrons(),m=collision->getNbVertices();
    const PxU32 arity=aux->mNumTetsPerElement,parts=aux->mGMNbPartitions;
    if(!t || n<4 || m<4 || (arity!=1 && arity!=5 && arity!=6) || t%arity ||
       !parts || parts>(arity==1?8u:9u)) return false;
    const PxU32 cells=t/arity;
    VolumeLayout l={1,n,t,m,0};
    VolumeSchedule schedule={};
    schedule.arity=arity;
    const PxU64 limit=PxMin(maxBufferBytes,PxU64(PX_MAX_U32));
    if(schedule.inputBytes(l)>limit || schedule.stateBytes(l)>limit || schedule.workBytes(l)>limit) return false;
    PxU32 prior=0;
    for(PxU32 i=0;i<parts;++i)
    {
        const PxU32 end=aux->mGMAccumulatedPartitionsCP[i];
        if(end<prior || end>cells || (i==8 && prior==end)) return false;
        if(i<8) schedule.ends[i]=end;
        prior=end;
    }
    if(prior!=cells) return false;
    for(PxU32 i=parts;i<8;++i) schedule.ends[i]=cells;
    const PxU32* pull=aux->mGMPullIndices;
    PxArray<PxU32> jacobi;
    PxU32 maxCount=1;
    if(arity==1)
    {
        if(!aux->mGMRemapOutputCP || !aux->mGMAccumulatedCopiesCP) return false;
        schedule.copies=aux->mGMAccumulatedCopiesCP[n-1];
        if(schedule.copies<n || schedule.copies>4*t || aux->mGMRemapOutputSize<4*t+schedule.copies) return false;
    }
    else if(parts==9)
    {
        // Preserve the SDK's first occurrence order and global maximum
        // valence, including the corner carrying the orientation bit.
        PxArray<PxU32> adjacency;
        if(!adjacency.resize(n,0u)) return false;
        for(PxU32 i=schedule.ends[7];i<cells;++i)
        for(PxU32 j=0;j<8;++j)
        {
            PxU32 vertex=pull[4*(i+(j/4)*cells)+j%4];
            if(!j) vertex&=0x7fffffffu;
            if(vertex>=n) return false;
            if(adjacency[vertex]==0 && !jacobi.pushBack(vertex)) return false;
            maxCount=PxMax(maxCount,++adjacency[vertex]);
        }
        l.jacobi=jacobi.size();
    }
    const PxU64 bytes=schedule.inputBytes(l);
    if(bytes>limit || schedule.workBytes(l)>limit) return false;
    PxArray<PxU32> packed;
    if(!packed.resize(PxU32(bytes/4),0u)) return false;
    auto* data=packed.begin();
    const float scale=PxMax(.2f,1.f/float(maxCount));
    std::memcpy(data+7,&scale,sizeof(scale));
    auto* tet=data+12+4*n;
    const bool narrow=sim->getTetrahedronMeshFlags()&PxTetrahedronMeshFlag::e16_BIT_INDICES;
    const void* indices=sim->getTetrahedrons();
    for(PxU32 j=0;j<4*t;++j)
    {
        tet[j]=narrow?static_cast<const PxU16*>(indices)[j]:static_cast<const PxU32*>(indices)[j];
        if(tet[j]>=n) return false;
    }
    auto* remap=tet+4*t;
    for(PxU32 i=0;i<m;++i)
    {
        remap[4*i]=aux->mVertsRemapInGridModel[i];
        if(remap[4*i]>=t) return false;
    }
    std::memcpy(remap+4*m,aux->mVertsBarycentricInGridModel,16*m);
    if(l.jacobi) std::memcpy(remap+8*m,jacobi.begin(),4*l.jacobi);
    auto* seed=data+l.inputBytes()/4;
    std::memcpy(seed,&rotation,16);
    PxArray<PxU16> slots;
    if(!slots.resize(cells)) return false;
    const PxU16* ids=sim->getMaterials();
    for(PxU32 i=0;i<cells;++i)
    {
        const PxU32 id=aux->mGridModelOrderedTetrahedrons[i];
        if(id>t-arity || id%arity) return false;
        // PxgSoftBody stores per-tet materials transposed, but its
        // hexahedron kernel selects the first entry for the whole cell.
        const PxU32 index=ids?ids[id]:0;
        if(index>=count || !validElastic(materials[index])) return false;
        slots[i]=PxU16(index);
        const PxU32 stride=arity==1?24:16+12*arity;
        auto* item=seed+4+stride*i;
        item[0]=id;
        writeElastic(item,arity,materials[index]);
        if(arity==1)
        {
            for(PxU32 k=0;k<4;++k)
            {
                const PxU32 src=pull[4*i+k]&0x7fffffffu;
                if(src==0x7fffffffu) item[1]|=1u<<k;
                else if(src!=tet[4*id+k]) return false;
            }
            std::memcpy(item+4,aux->mGMRemapOutputCP+4*i,16);
        }
        else
        {
            item[1]=pull[4*i]>>31;
            std::memcpy(item+4,pull+4*i,16);
            std::memcpy(item+8,pull+4*(i+cells),16);
            item[4]&=0x7fffffffu;
        }
        auto* columns=item+(arity==1?8:16);
        for(PxU32 h=0;h<arity;++h)
        for(PxU32 k=0;k<3;++k)
            std::memcpy(columns+12*h+4*k,&aux->mGridModelTetraRestPoses[id+h][k],12);
    }
    if(arity==1) std::memcpy(seed+4+24*t,aux->mGMAccumulatedCopiesCP,4*n);
    materialSlots.swap(slots);
    words.swap(packed);
    geometry=l;
    plan=schedule;
    return true;
}

void VolumePlan::setGeometry(VolumeLayout::Body& body) const
{
    body.endVertex=geometry.vertices;
    body.endTet=geometry.tets;
    body.endCollision=geometry.collision;
    body.endJacobi=geometry.jacobi;
    std::memcpy(&body.jacobiScale,words.begin()+7,4);
}

bool VolumePlan::write(void* destination,PxU64 bytes,VolumeLayout::Body body,
                       const PxVec4* targets,PxU32 count) const
{
    if(words.empty() || !destination || bytes<4ull*words.size()) return false;
    const bool needsTargets=(body.flags&VolumeLayout::Targets)!=0;
    if(needsTargets!=(targets!=nullptr) || count!=(needsTargets?geometry.vertices:0u)) return false;
    setGeometry(body);
    auto* output=static_cast<PxU8*>(destination);
    std::memcpy(output,&body,sizeof(body));
    const size_t start=sizeof(body)+16ull*count;
    if(count) std::memcpy(output+sizeof(body),targets,16ull*count);
    std::memcpy(output+start,reinterpret_cast<const PxU8*>(words.begin())+start,4ull*words.size()-start);
    return true;
}
} }
