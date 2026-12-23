// SPDX-License-Identifier: Apache-2.0
#include "ParticleMaterials.h"
#include "BroadPhase.h"
#include "NpScene.h"
#include "NpPBDMaterial.h"
#include "BpAABBManagerBase.h"
#include "PxsPBDMaterialCore.h"

namespace physx { namespace vk {

bool ParticleMaterials::createPhase(PxPBDMaterial& material,PxParticlePhaseFlags flags,PxU32& phase)
{
    const PxU32 index=handles.size();
    const PxU16 handle=static_cast<NpPBDMaterial&>(material).mMaterial.mMaterialIndex;
    if(index>PxParticlePhaseFlag::eParticlePhaseGroupMask || handle==MATERIAL_INVALID_HANDLE ||
       !handles.pushBack(handle)) return false;
    high=PxMax(high,PxU32(handle)+1);
    phase=index|(PxU32(flags)&PxParticlePhaseFlag::eParticlePhaseFlagsMask);
    return true;
}

bool ParticleMaterials::snapshot(PxScene& scene,Context& ctx,ParticleStep& step)
{
    const Sc::Scene& sc=static_cast<NpScene&>(scene).getScScene();
    if(!high || !sc.isUsingVulkanDynamics() || !sc.getAABBManager() ||
       &sceneDevice(*sc.getAABBManager()->getBroadPhase())!=&ctx) return false;
    const PxsPBDMaterialManager& table=sc.getPBDMaterialManager();
    if(high>table.getMaxSize()) return false;
    for(PxU32 handle:handles)
        if(table.getMaterial(handle)->mMaterialIndex!=handle) return false;

    constexpr PxU32 stride=15;
    static_assert(sizeof(PxsPBDMaterialData)==stride*4,"Unexpected PBD material layout");
    static_assert(sizeof(PxVulkanPBDMaterialData)==sizeof(PxsPBDMaterialData),"Public PBD material stride");
    // New holes in a sparse scene table may contain uninitialized fields.
    // Only copy referenced data, never the material pointer or core padding.
    const PxU32 words=high*stride;
    if(records.size()<words && !records.resize(words,0)) return false;
    for(PxU32 handle:handles)
    {
        const PxsPBDMaterialData& data=*table.getMaterial(handle);
        PxMemCopy(records.begin()+handle*stride,&data,sizeof(data));
    }
    step.grid.groups=handles.size();
    step.grid.materials=high;
    step.grid.materialStride=stride;
    step.groups=handles.begin();
    step.materials=records.begin();
    return true;
}
} }
