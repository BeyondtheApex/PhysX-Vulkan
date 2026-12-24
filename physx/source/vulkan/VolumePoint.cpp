// SPDX-License-Identifier: Apache-2.0
#include "VolumePoint.h"
#include "NpDeformableVolume.h"
#include "GuTetrahedronMesh.h"
#include <cstring>

namespace physx { namespace vk {
bool packVolumePoint(Context& ctx,Buffer& model,const VolumePairs::Body& b)
{
    if(!b.actor || !b.faces || !b.tets || !b.materials || !b.count) return false;
    const auto& mesh=*static_cast<const Gu::BVTetrahedronMesh*>(b.actor->getCollisionMesh());
    const auto& sim=*static_cast<const Gu::TetrahedronMesh*>(b.actor->getSimulationMesh());
    const auto& aux=*static_cast<const Gu::DeformableVolumeAuxData*>(b.actor->getDeformableVolumeAuxData());
    const auto* ids=sim.getTetrahedrons();
    const auto* materials=sim.getMaterials();
    const auto* ends=aux.mTetsAccumulatedRemapColToSim;
    const auto* entries=aux.mTetsRemapColToSim;
    if(!ids || !mesh.mGRB_tetraSurfaceHint || !aux.matchesCollision(mesh) || !ends ||
       !entries || ends[b.faces-1]!=b.entries) return false;
    // VolumeMapping.slangh expects simulation tetrahedra, a friction
    // value per tetrahedron, then the cooked collision-to-simulation CSR.
    const PxU64 words=5ull*b.tets+b.faces+b.entries;
    const PxU64 bytes=4*(words+b.faces);
    if(bytes>model.size)
    {
        Buffer next;
        if(!next.create(ctx,bytes,true)) return false;
        model.destroy(ctx.device);
        model=next;
    }
    auto* ptr=static_cast<PxU32*>(model.mapped);
    for(PxU32 j=0;j<4*b.tets;++j)
    {
        ptr[j]=sim.has16BitIndices()?static_cast<const PxU16*>(ids)[j]:static_cast<const PxU32*>(ids)[j];
        if(ptr[j]>=b.vertices) return false;
    }
    for(PxU32 j=0;j<b.tets;++j)
    {
        const PxU32 index=materials?materials[j]:0;
        if(index>=b.count || !PxIsFinite(b.materials[index].friction) || b.materials[index].friction<0) return false;
        std::memcpy(ptr+4*b.tets+j,&b.materials[index].friction,4);
    }
    for(PxU32 j=0;j<b.faces;++j)
    {
        if(ends[j]>b.entries || (j && ends[j]<ends[j-1])) return false;
        ptr[5*b.tets+j]=ends[j];
        ptr[words+j]=mesh.mGRB_tetraSurfaceHint[j];
    }
    for(PxU32 j=0;j<b.entries;++j)
    {
        if(entries[j]>=b.tets) return false;
        ptr[5*b.tets+b.faces+j]=entries[j];
    }
    return true;
}
} }
