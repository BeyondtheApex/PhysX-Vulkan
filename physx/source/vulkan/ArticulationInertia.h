// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationData.h"
#include "ComputePass.h"

namespace physx { namespace vk {
class ArticulationInertia final : public ComputePass
{
    struct Params
    {
        articulation::Vec gravityDt;
        PxU32 trees,links,dofs,substeps;
        PxU32 phase,rowSize,local;
    } p={};
    ComputePass propagation,response,acceleration;
    VkBuffer output=VK_NULL_HANDLE;
public:
    explicit ArticulationInertia(Context& owner): ComputePass(owner),propagation(owner),response(owner),acceleration(owner) {}
    bool init();
    // Scratch only. Check status before consuming COM or link results. Bindings must
    // remain unchanged until all recorded commands complete.
    // status (16 bytes), tree centers, inertia, then in local mode per-link
    // Motion and per-DOF world columns. World mode skips forward propagation.
    // Subtree[links], Projection[dofs], inverse root Blocks[trees],
    // then Acceleration[links] and joint (acceleration, speed, unconstrained speed, 0).
    // Response[links] follows the joint state.
    static PxU64 bytes(PxU32 trees,PxU32 links,PxU32 dofs,bool local)
    {
        return (1+PxU64(trees))*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Inertia)
              +(local?PxU64(links)*sizeof(articulation::Motion)+PxU64(dofs)*sizeof(articulation::WorldColumn):0)
              +PxU64(links)*sizeof(articulation::Subtree)+PxU64(dofs)*sizeof(articulation::Projection)
              +PxU64(trees)*sizeof(articulation::Blocks)+PxU64(links)*sizeof(articulation::Acceleration)
              +PxU64(dofs)*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Response);
    }
    bool prepare(PxU32 trees,PxU32 links,PxU32 dofs,articulation::Vec gravityDt,bool substeps,bool local,
                 const Buffer& ranges,const Buffer& input,const Buffer& motion,const Buffer& scratch);
    void record(VkCommandBuffer target);
};
} }
