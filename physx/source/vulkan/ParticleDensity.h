// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ParticleFrame.h"

namespace physx { namespace vk {

class ParticleConstraints;
struct ParticleFluid
{
    float radius,restOffset,restDensity,surfaceScale,spiky1,spiky2,lambdaScale,boundary;
    bool potentials,disabled;
};

struct ParticleIteration
{
    float dt,coefficient,relaxation;
    // Zero leaves one solve's accumulators available for other constraints.
    // Positive counts perform that many full solve/update iterations.
    PxU32 updates=0;
    bool skipPosition=false;
    // PGS needs the velocity at the end of the position iterations
    // for pose integration, before the velocity-only iterations.
    PxU32 positions=0;
    // Scene-owned scratch only. Reconfigured before every solve.
    bool transient=false;
};

// Use a separate descriptor set per concurrently recorded particle system.
// Output layout in words: sticky status (caller clears), imported upstream
// status, evaluation status, phase mismatch (private solves only), 4*groups material derivatives,
// 4*n normals, 2*n potentials, n constraints, n boundary densities (input).
// Temporary derived values and particle results follow the published region.
class ParticleDensity : public ComputePass
{
    friend class ParticleSimulation;
    struct SolvePush
    {
        PxU32 n,groups,materials,stride,limit,row,stage;
        float radius,invRadius,solid,invDensity,spiky1,spiky2,dt,coefficient,relaxation,invDt;
        PxU32 skipPosition,implicitFluidForces;
    } solveParams={};
    bool beginIterations(VkCommandBuffer,const ParticleGrid&,const ParticleFluid&,const ParticleIteration&,
                         const Buffer&,const Buffer&,const Buffer&,const ParticlePredict::Neighborhood&,
                         const Buffer&,const Buffer&,const ParticleMotion*);
    bool iterate(VkCommandBuffer,const ParticleGrid&,const ParticleFluid&,const ParticleIteration&,
                 const ParticleMotion*,PxU32,ParticleConstraints*,bool defer=false,bool transient=false);
    void apply(VkCommandBuffer,const ParticleGrid&);
    bool endIterations(const ParticleGrid&,const ParticleMotion*);
    struct SolvePass : ComputePass
    {
        VkDescriptorSet alternate[2]={};
        explicit SolvePass(Context& c) : ComputePass(c) {}
    } scalarSolve,vectorSolve;
    bool wideState=false;
    ComputePass spin,localDensity,localProjection;
    ParticleFrame frame;
    void dispatchDensity(VkCommandBuffer,const ParticleGrid&,const ParticleFluid&,PxU32,bool classify=false,bool transient=false);
    bool prepareDensity(VkCommandBuffer,const ParticleGrid&,const ParticleFluid&,const Buffer&,const Buffer&,
                        const Buffer&,const ParticlePredict::Neighborhood&,const Buffer&);
    bool validate(const ParticleGrid&,const ParticleFluid&,const Buffer&,const Buffer&,
                  const ParticlePredict::Neighborhood&,const Buffer&,const Buffer*) const;
public:
    explicit ParticleDensity(Context& ctx_) : ComputePass(ctx_),scalarSolve(ctx_),vectorSolve(ctx_),spin(ctx_),localDensity(ctx_),localProjection(ctx_),frame(ctx_) {}
    static constexpr bool useLocalDensity(PxU32 capacity,PxU32 limit)
    {
        return capacity>=32 && capacity<=1024 && limit>=8 && limit<=128;
    }
    static constexpr bool useLocalProjection(PxU32 capacity,PxU32 limit,bool implicit)
    {
        return implicit && capacity>=32 && capacity<=1024 && limit>=8 && limit<=128;
    }
    bool init();
    bool record(VkCommandBuffer target,const ParticleGrid&,const ParticleFluid&,
                const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
                const ParticlePredict::Neighborhood&,const Buffer& result);
    // Velocity post-pass. Write 4*n curl and 4*n velocity correction
    // words after the boundary bank. Caller clears status words 0 and 2.
    bool velocity(VkCommandBuffer target,const ParticleGrid&,const ParticleFluid&,
                  const Buffer& ordered,const Buffer& metadata,const ParticlePredict::Neighborhood&,
                  const Buffer& result);
    // Includes record. Stage raw deltas, new accumulators and impulses in
    // 8*n + 2*n*limit scratch words following boundary densities. Reuse
    // density scratch. State's fourth float4 bank holds sorted accumulators.
    // Optional motion runs a self-contained particle frame. Its final
    // integration consumes vorticity impulses in dead Jacobi scratch.
    // Use separate passes when external constraints contribute corrections.
    bool solve(VkCommandBuffer target,const ParticleGrid&,const ParticleFluid&,const ParticleIteration&,
               const Buffer& ordered,const Buffer& metadata,const Buffer& upstream,
               const ParticlePredict::Neighborhood&,
               const Buffer& result,const Buffer& state,const ParticleMotion* motion=nullptr,
               bool deferIntegration=false,ParticleConstraints* constraints=nullptr);
    bool finishMotion(VkCommandBuffer,const ParticleGrid&,const ParticleFluid&,
                      const Buffer& ordered,const Buffer& metadata,const ParticlePredict::Neighborhood&,
                      const Buffer& result);
};
} }
