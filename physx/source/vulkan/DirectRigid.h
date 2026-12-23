// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "PxDirectGPUAPI.h"

namespace physx { namespace vk {
// One descriptor set per in-flight stream. Keep the buffers and bindings alive
// until completion. Scene uses FrameStream layout, between integration passes.
// Tracking words: status, scratch claim bits, live + dirty flags per node,
// then optional velocity history (linear and angular float4 per node).
class DirectRigid final : public ComputePass
{
    VkBuffer tracking=VK_NULL_HANDLE;
    PxU32 capacity=0;
    VkDeviceSize indexBytes=0,dataBytes=0;
    bool accelerations=false;
    bool record(VkCommandBuffer,bool write,PxU32 field,PxU32 count,VkDeviceSize indices,VkDeviceSize data);
public:
    enum Status { invalidNode=1<<24, duplicate=1<<25, invalidData=1<<26 };
    enum Flags { live=1, pose=2, linear=4, angular=8, force=16, torque=32 };
    static VkDeviceSize flagsOffset(PxU32 n) { return 4*(1+(VkDeviceSize(n)+31)/32); }
    static VkDeviceSize historyOffset(PxU32 n) { return flagsOffset(n)+4*VkDeviceSize(n); }
    static VkDeviceSize bytes(PxU32 n,bool history) { return historyOffset(n)+(history ? 32*VkDeviceSize(n) : 0); }

    explicit DirectRigid(Context& context) : ComputePass(context) {}
    bool init();
    bool prepare(const Buffer& scene,const Buffer& indices,const Buffer& data,const Buffer& state,
                 PxU32 nodes,bool reportAccelerations);
    // Start one ordered sequence. A device error cancels the entire offending
    // operation and suppresses subsequent operations until the next reset.
    bool resetStatus(VkCommandBuffer target);
    bool read(VkCommandBuffer target,PxRigidDynamicGPUAPIReadType::Enum field,PxU32 count,
              VkDeviceSize indices,VkDeviceSize data)
    {
        return record(target,false,PxU32(field),count,indices,data);
    }
    bool write(VkCommandBuffer target,PxRigidDynamicGPUAPIWriteType::Enum field,PxU32 count,
               VkDeviceSize indices,VkDeviceSize data)
    {
        return record(target,true,PxU32(field),count,indices,data);
    }
};
} }
