// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"

namespace physx { namespace vk {
struct JointStream;

// Bind the previous solve's packed D6 inputs and report arena only on
// demand. The scene joins the last read before reusing either buffer.
class SceneD6Read final : public SceneReadPass
{
    struct Params
    {
        PxU32 capacity,d6,jobs,input;
        PxU32 reports,count,indices,force;
        PxU32 torque,status,width,stage;
        float invDt;
        PxU32 linked,lanes;
    };
    PxArray<PxU64> tags;
    PxU64 serial=0;
    bool edited=true,rebuild=true;
    VkDescriptorSet extra[3]={};
    Params frames[2]={};
    bool init();
public:
    explicit SceneD6Read(Context& context) : SceneReadPass(context) {}
    bool setOwner(PxU32 id,bool live);
    const PxArray<PxU64>& owners() const { return tags; }
    bool nextFrame();
    void publish(const JointStream& stream,PxU64 reportBase,float invDt,PxU32 linkLanes=0);
    bool submit(const PxVulkanD6Read&,const Buffer& jobs,const Buffer& reports,
                const Buffer& linkJobs,const Buffer& linkReports);
};
} }
