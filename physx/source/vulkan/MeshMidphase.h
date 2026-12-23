// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ContactChanges.h"
#include "MeshData.h"
#include "geometry/PxTriangleMesh.h"
#include "geometry/PxHeightField.h"
#include "geometry/PxConvexMesh.h"

namespace physx { namespace vk {
// Geometry can be uploaded once and shared by arbitrary mesh instances.
// Offsets stay independent of the mapped address and the device.
class TriangleMeshes
{
    PxArray<MeshRecord> records;
public:
    bool append(const PxTriangleMesh& mesh,PxU32& base);
    bool append(const PxConvexMesh& hull,PxU32& base);
    bool append(const PxHeightField& field,PxU32& base);
    const MeshRecord* data() const { return records.begin(); }
    PxU32 size() const { return records.size(); }
    void clear() { records.clear(); }
};

// Keep the previous successful output immutable until this batch succeeds.
// A new manager or changed geometry/scale must explicitly start at cacheSlot=0.
struct MeshHistory
{
    const Buffer* buffer=nullptr;
    VkDeviceSize offset=0;
    PxU32 pairs=0;
    PxU32 reportStride=0; // reserve the trailing reports when validating history
    bool withAnchors=false;
};

struct MeshStream
{
    const Buffer& geometry;
    const Buffer& queries;
    Buffer& scratch; // MeshStatus followed by one MeshRange per query, scan levels and optional hash entries
    Buffer& candidates;
    PxU32 records,pairs,capacity;
    // Contact batches append capacity SphereTriangle entries after the
    // candidates, then one SphereManifold per query.
    bool withContacts=false;
    float toleranceLength=1.f;
    MeshHistory previous={};
    const Buffer* materials=nullptr; // PrimitiveMaterial[] enables per-query SDK output
    PxU32 materialCount=0;
    const Buffer* changes=nullptr;
    // Capsules and polytopes require the extended layout. Candidate and reduced
    // local points A precede the unchanged manifold and SDK report arrays.
    bool withAnchors=false;
    bool polytopes=false;
    bool averagePoint=false;
    PxU32 mode() const { return polytopes ? 3u : withAnchors ? 2u : PxU32(withContacts); }
    static VkDeviceSize perCandidate(bool extended,bool poly=false)
    {
        return sizeof(MeshCandidate)+sizeof(SphereTriangle)+(poly ? 5 : extended ? 2 : 0)*sizeof(TgsVector);
    }
    static VkDeviceSize perPair(bool extended)
    {
        return sizeof(SphereManifold)+(extended ? 24*sizeof(TgsVector) : 0);
    }
    MeshHistory history() const
    {
        if(!withContacts || !pairs) return {};
        return {&candidates,VkDeviceSize(capacity)*perCandidate(withAnchors,polytopes)+
                (withAnchors ? VkDeviceSize(pairs)*24*sizeof(TgsVector) : 0),pairs,
                materials ? meshReportBytes(averagePoint) : 0,withAnchors};
    }
    VkDeviceSize scratchBytes() const;
    VkDeviceSize candidateBytes() const
    {
        return VkDeviceSize(capacity)*(withContacts ? perCandidate(withAnchors,polytopes) : sizeof(MeshCandidate)) +
               (withContacts ? VkDeviceSize(pairs)*perPair(withAnchors) : 0) +
               (materials ? VkDeviceSize(pairs)*meshReportBytes(averagePoint) : 0);
    }
};
class MeshMidphase final : public ComputePass
{
    ComputePass sphere,poly,post,merge,refresh,reports;
    ContactChanges changes;
public:
    explicit MeshMidphase(Context& context) : ComputePass(context),sphere(context),poly(context),post(context),merge(context),refresh(context),reports(context),changes(context) {}
    bool init();
    // A failed count/validation pass never publishes a partial candidate list.
    bool record(VkCommandBuffer target,const MeshStream& stream);
};
} }
