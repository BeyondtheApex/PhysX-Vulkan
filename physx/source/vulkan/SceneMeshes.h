// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "MeshMidphase.h"
#include "foundation/PxHashMap.h"

namespace physx { namespace vk {
// Mesh records use offsets relative to their own header. Keep surviving
// packs in their previous order and copy them directly between GPU buffers
// on compaction or growth. Only new geometry goes through TriangleMeshes.
class SceneMeshes
{
    struct Entry
    {
        PxRefCounted* mesh;
        PxU32 base,records,timestamp;
    };
    struct Location { PxU32 current,previous; };
    Context& ctx;
    Buffer resident,replacement,upload;
    PxArray<Entry> live,next;
    PxArray<PxRefCounted*> pending;
    PxHashMap<PxRefCounted*,Location> offsets;
    TriangleMeshes fresh;
    PxArray<VkBufferCopy> migrations,copies;
    PxArray<PxHeightField*> dirty;
    VkDeviceSize bytes=0,moved=0;
    PxU32 records=0;
    PxU64 generation=0;
    bool changed=false,planned=false,recorded=false;
    bool allocate(Buffer& buffer,VkDeviceSize required,bool host);
    void release();
public:
    explicit SceneMeshes(Context& context) : ctx(context),offsets(0) {}
    ~SceneMeshes();
    void begin();
    bool collect(PxRefCounted* mesh);
    bool prepare();
    bool record(VkCommandBuffer cmd);
    // Call only after the last traversal (including any retry) has completed.
    bool publish();
    PxU64 revision() const { return generation; }
    bool ready(const Context& context) const { return &ctx==&context && recorded; }
    const Buffer& buffer() const { return replacement.handle ? replacement : resident; }
    VkDeviceSize uploadBytes() const { return bytes; }
    VkDeviceSize migrationBytes() const { return moved; }
    PxU32 base(PxRefCounted* mesh) const { return offsets.find(mesh)->second.current; }
    PxU32 preparedBase(PxRefCounted* mesh) const
    {
        const auto* entry=planned ? offsets.find(mesh) : nullptr;
        return entry ? entry->second.current : PX_MAX_U32;
    }
    PxU32 previous(PxRefCounted* mesh) const { return offsets.find(mesh)->second.previous; }
    PxU32 size() const { return records; }
};
} }
