// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneSDF.h"
#include "CoreMesh.h"
#include "SDFContacts.h"
#include "ContactChanges.h"
#include "ContactEvents.h"

namespace physx { namespace vk {
// One recording owner per scene. The compact location table is the only
// geometry-independent information needed to build rigid partition edges.
class SceneSDFPairs
{
    SDFQueue queue;
    SDFPatches reduced;
    ContactChanges events;
    Buffer metadata,changes;
    struct Header { SdfQueueStatus queue; SdfContactStatus contacts; };
    bool allocate(Buffer& buffer,VkDeviceSize bytes);
    PxU32 patchCount=0,pointCount=0;
public:
    SDFMeshes meshes;
    SDFContacts stream;
    CoreMesh cores;
    PxU32 managers() const { return meshes.managerCount()+cores.size(); }
    explicit SceneSDFPairs(Context& context):queue(context),reduced(context),events(context),
        meshes(context),stream(context),cores(context) {}
    ~SceneSDFPairs();
    bool begin(PxU32 count,PxU32 coreCount=0);
    bool run(SceneSDF&,SceneMeshes&,const SceneShapeCache&,const Buffer& materials,PxU32 slots,float length);
    PxU32 patches() const { return patchCount; }
    PxU32 points() const { return pointCount; }
    const SdfLocation& location(PxU32 index) const
    {
        return reinterpret_cast<const SdfLocation*>(static_cast<const Header*>(metadata.mapped)+1)[index];
    }
    ContactBucket packet(PxsContactManager* const* managers) const
    {
        return {static_cast<const ContactChangeHeader*>(changes.mapped),changes.size,managers,
                this->managers(),nullptr,768};
    }
    VkDeviceSize reportBytes() const { return 64ull*patchCount+16ull*pointCount; }
    void copyReports(VkCommandBuffer,const Buffer& reports,VkDeviceSize offset) const;
    bool bind(PxsContactManagerOutput* outputs,const PxU32* slots,PxU8* reports) const;
};
} }
