// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveData.h"
#include "PxsNphaseCommon.h"
#include "foundation/PxArray.h"

namespace physx {
class PxsContactManager;
namespace IG { class GPUExternalData; }
namespace vk {
// Non-owning table for one primitive bucket. The owner serializes edits,
// submission and completion. A removed manager may immediately be recycled.
class PrimitiveManagers final : private PxsContactManagerBase
{
    struct Pending { PxsContactManager* manager; PrimitiveRemap source; };
    PxArray<PxsContactManager*> resident,next;
    PxArray<Pending> pending;
    PxArray<PrimitiveRemap> moves;
    const IG::GPUExternalData* partitions=NULL;
    PxU32 holes=0;
    bool frozen=false;
    bool reservePending();
    void append(PxsContactManager& manager,PrimitiveRemap source);
    bool detach(PxsContactManager& manager,PrimitiveRemap& source);
public:
    explicit PrimitiveManagers(PxU32 bucket) : PxsContactManagerBase(bucket) {}
    // Set mNpIndex to PX_MAX_U32 on first registration.
    bool add(PxsContactManager& manager,PxI32 touching,PxU8 patches);
    bool remove(PxsContactManager& manager);
    bool refresh(PxsContactManager& manager);

    // When frozen, pack pairs in slots() order, append remap() to the
    // primitive input and set previousPairs to residentCount(). Finish with
    // the narrowphase status after its fence. For a cancelled recording
    // call finish with a nonzero status before editing again.
    // Hold the partition lists and index storage fixed until finish().
    // No edge storage is needed for standalone narrowphase.
    bool prepare(const IG::GPUExternalData* edges=NULL,PxU32 indexCapacity=0);
    bool finish(PxU32 status);
    PxU32 residentCount() const { return resident.size(); }
    PxU32 count() const { return frozen ? next.size() : resident.size()-holes+pending.size(); }
    PxsContactManager* const* slots() const
    {
        if(frozen) return next.begin();
        return holes || pending.size() ? NULL : resident.begin();
    }
    const PrimitiveRemap* remap() const { return frozen ? moves.begin() : NULL; }
};
} }
