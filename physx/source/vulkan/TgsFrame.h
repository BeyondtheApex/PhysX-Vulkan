// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsFrameData.h"
#include "TgsAverage.h"

namespace physx { namespace vk {
struct FrameStream
{
    // [TgsBodySim x capacity][TgsNode x capacity][TgsBodySlot x total].
    // Slot zero is the static sentinel (node UINT32_MAX). Kinematics then
    // active dynamics follow it. Slot.node is an unpacked PxNodeIndex::index().
    const Buffer& scene;
    // First start entries are static/kinematic inputs. The remaining entries
    // are GPU outputs. Must be PrepStream::source when contacts are generated.
    const Buffer& frames;
    PxU32 capacity;
    float dt;
    bool substepForces, stabilization;
    // Use compact active slot counts from the current island pass.
    // Otherwise keep the counts in the persistent sparse scene.
    bool islandCounts=false;
    // In-place node acceleration reports consume the velocity snapshots.
    bool reportAccelerations=false;
    bool pgs=false,frictionEveryIteration=false;
    // Optional DirectRigid tracking buffer. Copy the sticky error word to
    // the solver at entry and back at exit on this queue (transfer src/dst).
    const Buffer* directState=NULL;
    // SceneBodies resets the index map and gathers deactivation deltas
    // from compact lists. Standalone frames own the whole sparse array.
    bool compactNodes=false;
    // Scene-owned rigid frames only, with no scratch velocity consumers.
    bool freePgs=false;
    // SceneDynamics has verified the complete live mapping and input
    // headers, and SceneBodies kept this exact device allocation.
    bool retainedMap=false;

    static VkDeviceSize bytes(PxU32 capacity,PxU32 total)
    {
        return VkDeviceSize(capacity)*(sizeof(TgsBodySim)+sizeof(TgsNode))+VkDeviceSize(total)*sizeof(TgsBodySlot);
    }
};

class TgsFrame
{
    friend class TgsBodies;
    ComputePass pre,post;
    VkBuffer directState=VK_NULL_HANDLE,solverStatus=VK_NULL_HANDLE;
    bool compactNodes=false,freePgs=false,retainedMap=false;
    struct Params
    {
        PxU32 total,start,capacity,outputBase;
        PxU32 stage,rowSize,substepForces,stabilization;
        TgsVector gravityDt;
        PxU32 frameStatus,islandCounts;
        float accelerationInvDt;
        PxU32 pgs;
    } params = {};
    explicit TgsFrame(Context& ctx) : pre(ctx),post(ctx) {}
    bool init();
    bool prepare(const FrameStream& frame,const AverageParams& p,const Buffer& velocities,
                 const Buffer& bodies,const Buffer& status,TgsVector gravity,PxU32 frameStatus);
    void gather(VkCommandBuffer cmd);
    void integrate(VkCommandBuffer cmd);
    void dispatch(VkCommandBuffer cmd,ComputePass& pass,PxU32 stage,PxU32 count);
};
} }
