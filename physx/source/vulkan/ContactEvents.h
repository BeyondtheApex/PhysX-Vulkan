// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ContactChangeData.h"
#include "PxsContactManagerState.h"
#include "foundation/PxArray.h"
#include "foundation/PxBitMap.h"

namespace physx {
class PxsContactManager;
class PxcNpThreadContext;
namespace vk {
// Only the header and the changed entries need to be host visible. Keep
// manager slots and their lifetimes fixed from submission through publish.
struct ContactBucket
{
    const ContactChangeHeader* header;
    PxU64 bytes;
    PxsContactManager* const* managers;
    PxU32 pairs;
    // Optional persistent host shadow, seeded/reordered with the managers.
    // Only nbPatches is maintained here for wake-ups. Full SDK report
    // metadata and geometry still require bindReports after completion.
    PxsContactManagerOutput* patchCache=NULL;
    PxU32 pointLimit=2;
};

class ContactEvents
{
    PxArray<PxsContactManager*> patches;
    PxArray<PxsContactManagerOutputCounts> counts;
    PxU32 found=0,lost=0;
public:
    // Same initial status as prepGpuContactManagerOutput. Preserve tri-state
    // touching across refresh. patchCount belongs to the previous iteration.
    static PxU32 initialState(const PxsContactManager& manager,PxI32 touching,PxU8 patchCount);
    // Rebase the device offsets only after the caller's completion fence.
    // Report and force storage must outlive all consumers of the outputs.
    // forces points to the start of this bucket's span, or NULL before solve.
    static bool bindReports(const ContactChangeHeader& header,PxU64 bytes,PxU8* reports,PxU64 reportBytes,
                            PxReal* forces,PxU32 forceCount,PxsContactManagerOutput* outputs,PxU32 pairs,PxU32 pointLimit=2,
                            const PxU32* outputSlots=NULL,bool deviceChecked=false,PxU64 denseImpulseBytes=0);
    // Validate the complete set before updating any work units. Submit
    // existing and new buckets in PhysX order. On failure ignore this batch.
    bool publish(const ContactBucket* buckets,PxU32 size,PxBitMap& changed);
    bool publish(const ContactBucket* buckets,PxU32 size,PxcNpThreadContext& thread);
    PxU32 newTouches() const { return found; }
    PxU32 lostTouches() const { return lost; }
    PxU32 getNbLostFoundPatchManagers() const { return patches.size(); }
    PxsContactManager** getLostFoundPatchManagers() { return patches.begin(); }
    PxsContactManagerOutputCounts* getLostFoundPatchOutputCounts() { return counts.begin(); }
};
} }
