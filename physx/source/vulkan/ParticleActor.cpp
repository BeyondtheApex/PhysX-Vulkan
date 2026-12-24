// SPDX-License-Identifier: Apache-2.0
#include "NpPBDParticleSystem.h"
#include "NpPhysics.h"
#include "NpFactory.h"
#include "NpPBDMaterial.h"
#include <cmath>

namespace physx {
NpPBDParticleSystem::NpPBDParticleSystem(PxU32 neighbors,PxReal scale,vk::Context& ctx)
    :NpActorTemplate<PxPBDParticleSystem>(PxConcreteType::ePBD_PARTICLESYSTEM,
        PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE,NpType::ePBD_PARTICLESYSTEM),
     mCore(PxActorType::ePBD_PARTICLESYSTEM),mCudaContextManager(nullptr),mVulkan(ctx)
{
    mCore.getShapeCore().initializeLLCoreData(neighbors,scale);
}

PxU32 PxGetVulkanParticleSystemIndex(PxPBDParticleSystem& system)
{
    auto& actor=static_cast<NpPBDParticleSystem&>(system);
    NP_READ_CHECK(actor.getNpScene());
    return actor.vulkan().gpuIndex;
}

namespace {
bool recordChildren(const PxArray<PxVulkanParticleSystemCallback*>& children,vk::ParticleEvent event,
                    const PxVulkanParticleSystemViews& views,VkCommandBuffer cmd)
{
    // The outer dispatch already brackets the complete list.
    for(PxU32 i=0;i<children.size();++i)
    {
        if(i) vk::particleEventBarrier(cmd);
        if(!(children[i]->*event)(views,cmd)) return false;
    }
    return true;
}
}

bool PxVulkanMultiCallback::onBegin(const PxVulkanParticleSystemViews& views,VkCommandBuffer cmd)
{
    return recordChildren(mCallbacks,&Callback::onBegin,views,cmd);
}

bool PxVulkanMultiCallback::onAdvance(const PxVulkanParticleSystemViews& views,VkCommandBuffer cmd)
{
    return recordChildren(mCallbacks,&Callback::onAdvance,views,cmd);
}

bool PxVulkanMultiCallback::onPostSolve(const PxVulkanParticleSystemViews& views,VkCommandBuffer cmd)
{
    return recordChildren(mCallbacks,&Callback::onPostSolve,views,cmd);
}

static bool allowCallbackChange(const vk::ParticleBindings& bindings)
{
    if(!bindings.sceneGuard || !*bindings.sceneGuard) return true;
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Cannot change a running Vulkan particle callback.");
    return false;
}

void NpPBDParticleSystem::setParticleSystemCallback(PxParticleSystemCallback* callback)
{
    if(!allowCallbackChange(mVulkan.bindings)) return;
    NP_WRITE_CHECK(getNpScene());
    if(callback)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
            "CUDA stream callbacks cannot run on Vulkan. Use PxSetVulkanParticleSystemCallback.");
        return;
    }
    mCore.setParticleSystemCallback(nullptr);
}

bool PxSetVulkanParticleSystemCallback(PxPBDParticleSystem& system,PxVulkanParticleSystemCallback* callback)
{
    auto& actor=static_cast<NpPBDParticleSystem&>(system);
    auto& state=actor.vulkan();
    if(!allowCallbackChange(state.bindings)) return false;
    NP_WRITE_CHECK(actor.getNpScene());
    state.callback=callback;
    return true;
}

PxVulkanParticleSystemCallback* PxGetVulkanParticleSystemCallback(PxPBDParticleSystem& system)
{
    auto& actor=static_cast<NpPBDParticleSystem&>(system);
    NP_READ_CHECK(actor.getNpScene());
    return actor.vulkan().callback;
}

PxPBDParticleSystem* PxCreateVulkanPBDParticleSystem(PxPhysics& sdk,PxVulkanContext& ctx,
                                                    PxU32 neighbors,PxReal scale)
{
    if(&sdk!=&PxGetPhysics() || !neighbors || !std::isfinite(scale) || scale<1.f)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid Vulkan PBD system parameters.");
        return nullptr;
    }
    auto* actor=PX_NEW(NpPBDParticleSystem)(neighbors,scale,static_cast<vk::Context&>(ctx));
    if(actor) NpFactory::getInstance().trackVulkanActor(actor);
    return actor;
}

void NpPBDParticleSystem::release()
{
    NpScene* scene=getNpScene();
    NP_WRITE_CHECK(scene);
    if(isAPIWriteForbidden())
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Cannot release a running particle system.");
        return;
    }
    if(scene) scene->removeActor(*this,false);
    PX_DELETE_THIS;
}

PxU32 NpPBDParticleSystem::createPhase(PxParticleMaterial* material,PxParticlePhaseFlags flags)
{
    NP_WRITE_CHECK(getNpScene());
    if(!isAPIWriteForbidden() && material && material->getConcreteType()==PxConcreteType::ePBD_MATERIAL)
    {
        auto& pbd=*static_cast<NpPBDMaterial*>(material);
        const PxU16 handle=pbd.mMaterial.mMaterialIndex;
        auto& unique=mCore.getShapeCore().getLLCore().mUniqueMaterialHandles;
        const bool add=unique.find(handle)==unique.end();
        PxU32 phase;
        if((!add || unique.reserve(unique.size()+1)) && mVulkan.materials.createPhase(pbd,flags,phase))
        {
            if(add) unique.pushBack(handle);
            return phase;
        }
    }
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Cannot create Vulkan PBD phase.");
    return 0;
}

void NpPBDParticleSystem::addParticleBuffer(PxParticleBuffer* buffer)
{
    NP_WRITE_CHECK(getNpScene());
    if(!getNpScene() || isAPIWriteForbidden() || !buffer || !mVulkan.bindings.add(*buffer))
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
            "Attachment requires an idle particle system in a scene and an unbound buffer on the same Vulkan context.");
}

void NpPBDParticleSystem::removeParticleBuffer(PxParticleBuffer* buffer)
{
    NP_WRITE_CHECK(getNpScene());
    if(isAPIWriteForbidden() || !buffer || !mVulkan.bindings.remove(*buffer))
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,
            "Removal requires an idle particle system and one of its buffers.");
}

PxBounds3 NpPBDParticleSystem::getWorldBounds(PxReal inflation) const
{
    NP_READ_CHECK(getNpScene());
    if(!getNpScene() || getNpScene()->isAPIReadForbidden())
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"Particle bounds require a readable scene.");
        return PxBounds3::empty();
    }
    const auto& b=mVulkan.bounds;
    return b.isEmpty()?b:PxBounds3::centerExtents(b.getCenter(),b.getExtents()*inflation);
}

PxU32 NpPBDParticleSystem::getGpuParticleSystemIndex()
{
    NpScene* scene=getNpScene();
    NP_READ_CHECK(scene);
    if(!scene || !(scene->getFlagsFast()&PxSceneFlag::eENABLE_DIRECT_GPU_API)) return PX_MAX_U32;
    return mVulkan.gpuIndex;
}
}
