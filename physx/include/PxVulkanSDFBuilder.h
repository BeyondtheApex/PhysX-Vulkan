// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanContext.h"
#include "PxSDFBuilder.h"

namespace physx
{
    // Synchronous host input and output, using the context's compute queue.
    // The builder retains the context until release(). Supply a null CUstream.
    // Pass the result to PxSDFDesc::sdfBuilder or invoke buildSDF directly.
    PX_C_EXPORT PX_PHYSX_CORE_API PxSDFBuilder* PxCreateVulkanSDFBuilder(PxVulkanContext& context);
}
