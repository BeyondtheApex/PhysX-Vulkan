// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDirectGPUAPI.h"

namespace physx { namespace vk {
template<class Request>
bool validRequest(const Request& r,VkDeviceSize limit,bool lastFieldsEnabled)
{
    if(!r.indices || !r.data || r.indices==r.data || !r.count || r.indexBytes>limit || r.dataBytes>limit ||
       r.indexOffset>r.indexBytes || (r.indexOffset&3) || r.count>(r.indexBytes-r.indexOffset)/4 ||
       (r.signal && (r.wait==r.signal || r.statusOffset==VK_WHOLE_SIZE))) return false;
    VkDeviceSize start[6],end[6];
    bool selected=false;
    for(PxU32 i=0;i<6;++i)
    {
        const VkDeviceSize offset=i==5 ? r.statusOffset : r.offsets[i];
        start[i]=offset;
        end[i]=offset;
        if(offset==VK_WHOLE_SIZE) continue;
        const VkDeviceSize bytes=i==5 ? 4 : VkDeviceSize(r.count)*(i ? sizeof(PxVec3) : sizeof(PxTransform));
        if((offset&3) || offset>r.dataBytes || bytes>r.dataBytes-offset ||
           ((i==3 || i==4) && !lastFieldsEnabled)) return false;
        end[i]+=bytes;
        for(PxU32 j=0;j<i;++j)
            if(start[i]<end[j] && start[j]<end[i]) return false;
        selected|=i!=5;
    }
    return selected;
}
} }
