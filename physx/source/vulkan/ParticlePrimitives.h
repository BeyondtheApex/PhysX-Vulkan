// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "foundation/PxVec4.h"

namespace physx { namespace vk {

// One filtered list per particle system. Pose is world-space. For capsules
// dimensions are (halfHeight,radius,0), as in PxgShape.
struct ParticlePrimitive
{
    // Core tags use coreBase + PxConvexCore::Type. Lengths on X and
    // box dimensions are half-extents. Keep the link identity independent.
    enum : PxU32 { sdfMesh=0x200u,coreBase=0x100u,newPair=0x80000000u };
    PxU32 type() const { return geometry&~newPair; }
    PxVec4 centerContact,rotation,dimensionsRest;
    // For convex meshes linkData indexes ParticleHull, which holds the link tag.
    // Preserve both halves of PxNodeIndex without requiring shaderInt64.
    PxU32 geometry,shape,node,linkData;
};
struct ParticleHull
{
    PxVec4 scaleRotation;
    PxU32 shapeIndex,offset,linkData,reserved;
};
struct ParticlePrimitiveBatch
{
    Buffer shapes;
    PxU32 count;
    Buffer contacts;
    PxU32 limit;
    // Extra uint4 records follow the shapes: instances, shared topology,
    // then GPU scratch for up to 64 vertices and 64 planes per instance.
    PxU32 hullCount=0,topology=0;
    bool hasCores=false;
    // Shared SceneMeshes buffer, addressed in uint4 units. Mesh instance
    // descriptors sit directly after the convex instance descriptors.
    const Buffer* surfaces=nullptr;
    PxU32 meshCount=0,meshRecords=0;
    // SDF instances follow ordinary mesh instances. Offsets are scene
    // shape slots, independent of atlas relocations or mapped addresses.
    const Buffer* atlas=nullptr;
    PxU32 fieldCount=0,fieldSlots=0;
    bool scenePacket=false;
    // Scene packets add the published particle bounds, followed by the
    // rigid AABBs in packet order and the three wrapping dimensions.
    // Low-level packets have no such suffix.
    static PxU64 sceneBytes(PxU32 n) { return 16ull*(3ull+2ull*n); }
    static PxU64 shapeBytes(PxU32 n,PxU32 hulls,PxU32 records,PxU32 meshes=0)
    { return 64ull*n+16ull*(130ull*hulls+2ull*meshes+records); }
};

struct ParticlePrimitiveBoundary
{
    const Buffer& fluid;
    PxU32 offset; // first density word, in sorted particle order
    float restOffset,invRadius,spiky1,ceiling;
};

class ParticlePrimitives
{
    friend class ParticleSimulation;
    struct Pass : ComputePass
    {
        VkDescriptorSet densitySet=VK_NULL_HANDLE;
        explicit Pass(Context& context):ComputePass(context) {}
    };
    Pass primitivePass,corePass;
    ComputePass depthPass,meshPass,fieldPass;
    bool recordBatch(VkCommandBuffer,const ParticlePrimitiveBatch&,const Buffer&,const Buffer&,
                     PxU32,PxU32,float,float,bool,bool,bool,
                     const ParticlePrimitiveBoundary*,const ParticlePrimitiveBatch*);
public:
    explicit ParticlePrimitives(Context& context):primitivePass(context),corePass(context),depthPass(context),meshPass(context),fieldPass(context) {}
    enum : PxU32 { invalid=0x01000000,overflow=0x02000000 };
    // CSR: error, total, pass status, excess diffuse contacts, live+1 offsets, tile scratch,
    // then float4 normal/separation and uint4 particle/shape/node/linkData.
    static PxU64 first(PxU32 live) { return 5ull+live+(PxU64(live)+127)/128; }
    static PxU64 words(PxU32 live,PxU32 limit,PxU32 fields=0)
    { return first(live)+8ull*limit+(fields?2ull*live:0ull); }
    // Primary input is sorted. Diffuse uses the original flat order and
    // receives one-way corrections before advection. One recording per fence.
    bool record(VkCommandBuffer target,const ParticlePrimitiveBatch& batch,const Buffer& state,const Buffer& status,
                PxU32 capacity,PxU32 live,float contact,float rest,bool speculative,bool tgs,bool diffuse,
                const ParticlePrimitiveBoundary* boundary=nullptr)
    {
        return recordBatch(target,batch,state,status,capacity,live,contact,rest,speculative,tgs,diffuse,boundary,nullptr);
    }
};
} }
