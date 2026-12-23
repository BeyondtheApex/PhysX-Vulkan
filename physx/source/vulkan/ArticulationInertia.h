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
        PxU32 phase,rowSize,local,pairs,pathCapacity;
        float stepDt;
        PxU32 tgs,setup;
    } p={};
    ComputePass propagation,response,acceleration,selfResponse,joints;
    VkBuffer output=VK_NULL_HANDLE;
public:
    struct JointSetup { const Buffer& input; float stepDt; bool tgs; };
    explicit ArticulationInertia(Context& owner): ComputePass(owner),propagation(owner),response(owner),acceleration(owner),selfResponse(owner),joints(owner) {}
    bool init();
    // Scratch only. Check status before consuming COM or link results. Bindings must
    // remain unchanged until all recorded commands complete.
    // status (16 bytes), tree centers, inertia, then in local mode per-link
    // Motion and per-DOF world columns. World mode skips forward propagation.
    // Subtree[links], Projection[dofs], inverse root Blocks[trees],
    // then Acceleration[links] and joint (acceleration, speed, unconstrained speed, 0).
    // Response[links] follows the joint state. Optional SelfDelta[pairs]
    // follows Response, then optional JointRow[dofs] for internal constraints.
    // The final pathCapacity Vec entries are shared
    // by ordered, disjoint [pathBegin,pathBegin+pathCount) slices. Reserve
    // one entry per edge between endpoints, across both branches.
    // The stack is transient and its unused entries are unspecified.
    static PxU64 bytes(PxU32 trees,PxU32 links,PxU32 dofs,bool local,PxU32 pairs=0,PxU32 pathCapacity=0,bool setup=false)
    {
        const PxU64 base=(1+PxU64(trees))*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Inertia)
              +(local?PxU64(links)*sizeof(articulation::Motion)+PxU64(dofs)*sizeof(articulation::WorldColumn):0)
              +PxU64(links)*sizeof(articulation::Subtree)+PxU64(dofs)*sizeof(articulation::Projection)
              +PxU64(trees)*sizeof(articulation::Blocks)+PxU64(links)*sizeof(articulation::Acceleration)
              +PxU64(dofs)*sizeof(articulation::Vec)+PxU64(links)*sizeof(articulation::Response);
        return base+PxU64(pairs)*sizeof(articulation::SelfDelta)+(setup?PxU64(dofs)*sizeof(articulation::JointRow):0)
              +PxU64(pathCapacity)*sizeof(articulation::Vec);
    }
    bool prepare(PxU32 trees,PxU32 links,PxU32 dofs,articulation::Vec gravityDt,bool substeps,bool local,
                 const Buffer& ranges,const Buffer& input,const Buffer& motion,const Buffer& scratch,
                 const Buffer* requests=NULL,PxU32 pairs=0,PxU32 pathCapacity=0,const JointSetup* setup=NULL);
    void record(VkCommandBuffer target);
};
} }
