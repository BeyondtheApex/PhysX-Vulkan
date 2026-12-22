// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "TgsContacts.h"

namespace physx { namespace vk {
class TgsBodies final : public ComputePass
{
    TgsAverage average;
    TgsContacts contacts;
    bool hasContacts = false;
    struct Params
    {
        PxU32 total, start, slabs, outputBase;
        PxU32 averageBase, op, rowSize;
        float invDt;
        TgsVector gravityDt;
    } params = {};
    enum Stage { Validate, Initialize, Accelerate, Integrate, Scatter, WriteBack, ClaimInputs, CheckOutputs };
    void dispatch(Stage stage);
public:
    explicit TgsBodies(Context& context) : ComputePass(context), average(context), contacts(context) {}
    bool init();
    // Record into cmd after begin() and uploads. Bindings and references are
    // immutable for this submission. status[0] must be zero before committing
    // results (1 bad offset, 2 duplicate input, 4 invalid patch, 8 conflicting
    // output, 16 overlapping rows, 32 missing or misrouted velocity).
    static VkDeviceSize statusBytes(const AverageParams& p, const ContactStream* stream=NULL)
    {
        if(!stream) return (1+p.averageBase/96)*sizeof(PxU32);
        return (1+p.averageBase/3+PxU64(p.bodies)*p.slabs+(PxU64(stream->rows)+31)/32)*sizeof(PxU32);
    }
    bool initialize(const AverageParams& p, const Buffer& velocities, const Buffer& refs, const Buffer& active,
                    const Buffer& bodies, const Buffer& status, TgsVector gravityStepDt, float invDt,
                    const ContactStream* stream=NULL);
    void markContacts(float elapsed, float minPen) { if(hasContacts) contacts.mark(cmd,elapsed,minPen); }
    void solveContacts() { if(hasContacts) contacts.solve(cmd); }
    // Complete rigid contact iteration loop after initialize(). With substep
    // forces disabled the incoming velocities must already include frame forces.
    bool solveContactIsland(PxU32 positionIterations, PxU32 velocityIterations, bool substepForces);
    void accelerate() { dispatch(Accelerate); }
    void reduce();
    void propagate(bool velocityIteration);
    void writeBack() { dispatch(WriteBack); }
};
} }
