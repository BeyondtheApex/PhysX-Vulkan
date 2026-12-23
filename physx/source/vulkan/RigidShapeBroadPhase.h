// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "BroadPhase.h"
#include "Context.h"

namespace physx { namespace vk {
// For an existing Vulkan BP with registered leaves. The caller owns the
// submission, buffers and queue synchronization. Fetch after the fence and
// before any further recording with the same BP. On overflow previous
// leaves and pending bits survive, so the caller can replay the update.
bool recordShapeBroadPhase(Bp::BroadPhase& bp,VkCommandBuffer target,const Buffer& cache,
                           PxU32 count,const Buffer& directState);
} }
