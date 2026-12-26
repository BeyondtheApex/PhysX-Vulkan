// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDirectGPUAPI.h"
#include <charconv>
#include <cstdio>
#include <cstring>

namespace regressionDevice
{
inline physx::PxVulkanContextDesc config;

inline bool parse(int argc,char** argv,int required)
{
    if(argc==required) return true;
    if(argc!=required+2 || std::strcmp(argv[required],"--device")) return false;
    const char* value=argv[required+1];
    const char* end=value+std::strlen(value);
    const auto result=std::from_chars(value,end,config.deviceIndex);
    return result.ec==std::errc{} && result.ptr==end && config.deviceIndex!=0xffffffffu;
}

inline void report(physx::PxVulkanContext& context)
{
    VkPhysicalDeviceIDProperties id={};
    id.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
    VkPhysicalDeviceProperties2 info={};
    info.sType=VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    info.pNext=&id;
    vkGetPhysicalDeviceProperties2(physx::PxGetVulkanDevice(context).physicalDevice,&info);
    auto& p=info.properties;
    std::printf("Regression GPU vendor=%04x device=%04x driver=%08x api=%08x uuid=",
        p.vendorID,p.deviceID,p.driverVersion,p.apiVersion);
    for(auto b:id.deviceUUID) std::printf("%02x",unsigned(b));
    std::printf(" name=%s\n",p.deviceName);
    std::fflush(stdout);
}
}
