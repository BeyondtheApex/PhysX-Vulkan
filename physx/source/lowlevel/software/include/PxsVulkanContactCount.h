// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxsContactManagerState.h"
#include "PxContact.h"

namespace physx
{
// Only use on the bound, current-frame Vulkan output. The compact change
// record saturates at 255. The callback rebuild writes the full count to
// the first patch, so copies and direct GPU snapshots carry it as well.
PX_FORCE_INLINE PxU32 getVulkanPatchCount(const PxsContactManagerOutput& out)
{
    if(out.nbPatches==255 && out.nbContacts>255 && out.contactPatches)
    {
        const PxContactPatch* patch=reinterpret_cast<const PxContactPatch*>(out.contactPatches);
        if((patch->internalFlags&PxContactPatch::eCOMPRESSED_MODIFIED_CONTACT) && patch->pad[0]>255)
            return patch->pad[0];
    }
    return out.nbPatches;
}
}
