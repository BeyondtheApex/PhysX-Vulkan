// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "foundation/PxVec4.h"

namespace physx { namespace vk {

// One filtered list per particle system. Pose is world-space. For capsules
// dimensions are (halfHeight,radius,0), as in PxgShape.
struct ParticlePrimitive
{
    PxVec4 centerContact,rotation,dimensionsRest;
    // Preserve both halves of PxNodeIndex without requiring shaderInt64.
    PxU32 geometry,shape,node,linkData;
};
struct ParticlePrimitiveBatch
{
    Buffer shapes;
    PxU32 count;
    Buffer contacts;
    PxU32 limit;
};

struct ParticlePrimitiveBoundary
{
    const Buffer& fluid;
    PxU32 offset; // first density word, in sorted particle order
    float restOffset,invRadius,spiky1,ceiling;
};

class ParticlePrimitives : private ComputePass
{
    VkDescriptorSet densitySet=VK_NULL_HANDLE;
public:
    explicit ParticlePrimitives(Context& context):ComputePass(context) {}
    enum : PxU32 { invalid=0x01000000,overflow=0x02000000 };
    // CSR: error, total, two reserved, live+1 offsets, tile scratch,
    // then float4 normal/separation and uint4 particle/shape/node/linkData.
    static PxU64 first(PxU32 live) { return 5ull+live+(PxU64(live)+127)/128; }
    static PxU64 words(PxU32 live,PxU32 limit) { return first(live)+8ull*limit; }
    // Primary input is sorted. Diffuse uses the original flat order and
    // receives one-way corrections before advection. One recording per fence.
    bool record(VkCommandBuffer,const ParticlePrimitiveBatch&,const Buffer& state,const Buffer& status,
                PxU32 capacity,PxU32 live,float contact,float rest,bool speculative,bool tgs,bool diffuse,
                const ParticlePrimitiveBoundary* boundary=nullptr);
};
} }
