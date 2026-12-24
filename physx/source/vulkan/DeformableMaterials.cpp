// SPDX-License-Identifier: Apache-2.0
#include "DeformableMaterials.h"
#include "BroadPhase.h"
#include "NpScene.h"
#include "NpDeformableSurfaceMaterial.h"
#include "NpDeformableVolumeMaterial.h"
#include "BpAABBManagerBase.h"

namespace physx { namespace vk {
namespace {
const Sc::Scene* resolve(PxScene& scene,Context& ctx)
{
    const Sc::Scene& sc=static_cast<NpScene&>(scene).getScScene();
    if(!sc.isUsingVulkanDynamics() || !sc.getAABBManager() ||
       &sceneDevice(*sc.getAABBManager()->getBroadPhase())!=&ctx) return nullptr;
    return &sc;
}

template<class T,class Manager>
auto lookup(const T& material,const Manager& table) -> decltype(table.getMaterial(0))
{
    const PxU16 index=material.mMaterial.mMaterialIndex;
    if(index==MATERIAL_INVALID_HANDLE || index>=table.getMaxSize()) return nullptr;
    const auto entry=table.getMaterial(index);
    // Sparse slots are uninitialized apart from their invalid index.
    if(entry->mMaterialIndex!=index || entry->mMaterial!=&material) return nullptr;
    return entry;
}
}

bool DeformableMaterials::snapshot(PxScene& scene,Context& ctx,const PxDeformableVolumeMaterial& source,Volume& out)
{
    const Sc::Scene* sc=resolve(scene,ctx);
    if(!sc) return false;
    const auto* v=lookup(static_cast<const NpDeformableVolumeMaterial&>(source),sc->getDeformableVolumeMaterialManager());
    if(!v) return false;
    out={v->youngs,v->poissons,v->elasticityDamping,v->materialModel,v->dynamicFriction,
         v->deformThreshold,v->deformLowLimitRatio,v->deformHighLimitRatio};
    return true;
}

bool DeformableMaterials::snapshot(PxScene& scene,Context& ctx,const PxDeformableSurfaceMaterial& source,Surface& out)
{
    const Sc::Scene* sc=resolve(scene,ctx);
    if(!sc) return false;
    const auto* s=lookup(static_cast<const NpDeformableSurfaceMaterial&>(source),sc->getDeformableSurfaceMaterialManager());
    if(!s) return false;
    out={s->youngs,s->poissons,s->elasticityDamping,s->dynamicFriction,s->thickness,
         s->bendingStiffness,s->bendingDamping};
    return true;
}
} }
