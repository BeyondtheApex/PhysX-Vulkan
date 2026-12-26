// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveData.h"
#include "ContactChanges.h"

namespace physx { namespace vk {
struct PrimitiveStream
{
    const Buffer& input; // PrimitivePair[], PrimitiveShape[], PrimitiveMaterial[]
    const Buffer& poses; // PrimitiveTransform[]
    const Buffer& contacts; // persistent PrimitiveContact[]
    const Buffer& status; // references 1, types 2, pose 4, material 8, remap 16, PCM cache 32, hull 64
    PxU32 pairs,shapes,materials,transforms;
    // Nonzero for device-resident rigid bodies. Append PrimitiveInstance[]
    // to input and bind a TgsBodySim[] scene as poses in that mode.
    PxU32 bodyCapacity=0;
    // Optional compact events/active list and unmodified SDK contact stream.
    // Reports require changes. See ContactChanges for buffer sizing.
    const Buffer* changes=NULL;
    const Buffer* reports=NULL;
    // Optional in-place migration. Append PrimitiveRemap[pairs] to input.
    // Keep old contact storage intact up to previousPairs until execution.
    bool remap=false;
    PxU32 previousPairs=0;
    // Six enables box pairs and reserves an additional float4[4] per pair.
    PxU32 pointLimit=2;
    // Persistent contacts occupy 12 float4s per participating pair.
    // A slot index plus one lives in the contact header. Gather into scratch
    // before any overlapping history is overwritten or reordered.
    PxU32 pcmPairs=0,previousPcmPairs=0;
    float lengthScale=1.f;
    PxU32 hullRecords=0,hullPairs=0,polyPairs=0;
    bool averagePoint=false; // GJK output only. PCM retains at most four source points.
    PxU32 corePairs=0; // Non-plane pairs require a separate GJK/EPA pass.
    bool verifyDeviceReports=false;
    VkDeviceSize contactBytes() const
    {
        return primitiveContactBytes(pairs,pointLimit,pcmPairs);
    }
    VkDeviceSize statusBytes() const
    {
        return 4+(corePairs ? 4+VkDeviceSize(corePairs)*4 : 0)+(hullPairs ? 8+VkDeviceSize(hullPairs)*4 : 0)+
               (pcmPairs ? 4+VkDeviceSize(pairs)*4+VkDeviceSize(pcmPairs)*pcmCacheBytes : 0)+
               (remap && pairs ? 4*(VkDeviceSize(pairs)+(VkDeviceSize(previousPairs)+31)/32) : 0);
    }
};
class PrimitiveNphase final : public ComputePass
{
    ContactChanges changes;
    ComputePass boxes,pcm,hullPcm,poly,cores;
public:
    explicit PrimitiveNphase(Context& context) :
        ComputePass(context),changes(context),boxes(context),pcm(context),hullPcm(context),poly(context),cores(context) {}
    bool init();
    // Operates on the caller's command buffer. One independent binding set
    // per in-flight stream. No host synchronization between passes.
    bool record(VkCommandBuffer target,const PrimitiveStream& s);
};
} }
