// SPDX-License-Identifier: Apache-2.0
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDirectGPUAPI.h>
#include <PxPhysicsAPI.h>
#include <cstdio>

#if !defined(PX_SUPPORT_VULKAN_PHYSX) || !defined(DISABLE_CUDA_PHYSX)
#error This test requires the Vulkan SDK build without CUDA.
#endif

int main()
{
    using namespace physx;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* context=PxCreateVulkanContext(*foundation);
    bool ok=false;
    if(physics && context)
    {
        auto* material=physics->createPBDMaterial(.2f,.1f,0,.1f,0,0,0,0,0);
        auto* particles=PxCreateVulkanParticleBuffer(*physics,1025,*context);
        if(particles && material)
        {
            particles->setNbActiveParticles(1024);
            const auto views=particles->getVulkanViews();
            const auto device=PxGetVulkanDevice(*context);
            VkMemoryRequirements req={};
            vkGetBufferMemoryRequirements(device.device,views.positionInvMass,&req);
            ok=views.context==context && req.size>=1025*sizeof(PxVec4) &&
                views.velocity && views.phase && particles->getNbActiveParticles()==1024 &&
                material->getFriction()==.2f && physics->getNbPBDMaterials()==1;
            if(ok) std::printf("Installed PhysX Vulkan particle client passed on %s\n",context->getDeviceName());
        }
        if(particles) particles->release();
        if(material) material->release();
    }
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
