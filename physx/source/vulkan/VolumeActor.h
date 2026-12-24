// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "VolumeStreams.h"

namespace physx { namespace vk {
struct VolumeActor
{
    Context& ctx;
    VolumeStreams streams;
    PxU32 gpuIndex=0xffffffffu;
    PxBounds3 bounds=PxBounds3::empty();
    bool sleeping=true;
    explicit VolumeActor(Context& context):ctx(context),streams(context) {}
};
} }
