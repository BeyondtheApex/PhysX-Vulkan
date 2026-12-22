// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "MeshData.h"
#include "geometry/PxTriangleMesh.h"

namespace physx { namespace vk {
// Geometry can be uploaded once and shared by arbitrary mesh instances.
// Offsets stay independent of the mapped address and the device.
class TriangleMeshes
{
    PxArray<MeshRecord> records;
public:
    bool append(const PxTriangleMesh& mesh,PxU32& base);
    const MeshRecord* data() const { return records.begin(); }
    PxU32 size() const { return records.size(); }
    void clear() { records.clear(); }
};

struct MeshStream
{
    const Buffer& geometry;
    const Buffer& queries;
    Buffer& scratch; // MeshStatus followed by one MeshRange per query, scan levels and optional hash entries
    Buffer& candidates;
    PxU32 records,pairs,capacity;
    // Sphere batches append capacity SphereTriangle entries after the
    // candidates, then one SphereManifold per query.
    bool spheres=false;
    float toleranceLength=1.f;
    VkDeviceSize scratchBytes() const;
    VkDeviceSize candidateBytes() const
    {
        return VkDeviceSize(capacity)*(sizeof(MeshCandidate)+(spheres ? sizeof(SphereTriangle) : 0)) +
               (spheres ? VkDeviceSize(pairs)*sizeof(SphereManifold) : 0);
    }
};
class MeshMidphase final : public ComputePass
{
    ComputePass sphere,post,merge;
public:
    explicit MeshMidphase(Context& context) : ComputePass(context),sphere(context),post(context),merge(context) {}
    bool init();
    // A failed count/validation pass never publishes a partial candidate list.
    bool record(VkCommandBuffer target,const MeshStream& stream);
};
} }
