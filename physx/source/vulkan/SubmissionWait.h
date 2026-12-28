// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "Context.h"
#include "foundation/PxThread.h"

namespace physx { namespace vk {

// These callers own their command storage and may destroy it as soon as
// control returns. An allocation error from a host wait does not retire an
// already submitted command. Confirm the same fence without holding the
// queue lock, including when the caller itself is a destructor.
inline bool waitForSubmission(VkDevice device,VkFence fence,const char* operation)
{
    const VkResult first=vkWaitForFences(device,1,&fence,VK_TRUE,UINT64_MAX);
    if(first==VK_SUCCESS) return true;
    if(first==VK_ERROR_DEVICE_LOST) return check(first,operation);
    for(;;)
    {
        const VkResult status=vkGetFenceStatus(device,fence);
        if(status==VK_SUCCESS) return check(first,operation);
        if(status==VK_ERROR_DEVICE_LOST) return check(status,operation);
        PxThread::sleep(1);
    }
}

} }
