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
    constexpr PxU32 fields=sizeof(r.offsets)/sizeof(r.offsets[0]);
    VkDeviceSize start[fields+1],end[fields+1];
    bool selected=false;
    for(PxU32 i=0;i<=fields;++i)
    {
        const VkDeviceSize offset=i==fields ? r.statusOffset : r.offsets[i];
        start[i]=offset;
        end[i]=offset;
        if(offset==VK_WHOLE_SIZE) continue;
        const bool pose=fields==5 && i==0;
        const VkDeviceSize bytes=i==fields ? 4 : VkDeviceSize(r.count)*(pose ? sizeof(PxTransform) : sizeof(PxVec3));
        if((offset&3) || offset>r.dataBytes || bytes>r.dataBytes-offset ||
           ((i==3 || i==4) && !lastFieldsEnabled)) return false;
        end[i]+=bytes;
        for(PxU32 j=0;j<i;++j)
            if(start[i]<end[j] && start[j]<end[i]) return false;
        selected|=i!=fields;
    }
    return selected;
}
} }
