// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFPatches.h"

namespace physx { namespace vk {
// Compact SDK contact streams. The two offsets in a location are relative
// to the patch and point arrays respectively. Forces use the point offset.
struct SdfContactStatus
{
    enum { eMATERIAL=4096,ePATCH_SPACE=8192,ePOINT_SPACE=16384,eBAD_CONTACT=32768 };
    PxU32 error,published,requiredPatches,requiredPoints;
};
struct SdfLocation
{
    PxU32 patch,firstPoint,patches,points;
    PxU32 state,touchChanged,patchChanged,manager;
};
static_assert(sizeof(SdfContactStatus)==16 && sizeof(SdfLocation)==32,"SDF contact report ABI");

class CoreMesh;
struct SdfContactInput
{
    const Buffer &patches,&descriptors,&hits,&materials;
    PxU32 directions,materialCount;
    const CoreMesh* cores=nullptr;
};
class SDFContacts final : public ComputePass
{
    struct Params
    {
        PxU32 stage,width,managers,directions;
        PxU32 materials,maxPatches,maxHits,groups;
        PxU32 patches,points,patchBase,pointBase,normalBase,fields;
    };
    Buffer output;
    VkDescriptorSet extra[2]={}; // SDF hits and convex-core manifolds
    bool normals=false;
    PxU32 count=0,patchCapacity=0,pointCapacity=0;
public:
    explicit SDFContacts(Context& context):ComputePass(context) {}
    ~SDFContacts() { output.destroy(device); }
    bool reserve(PxU32 managers,PxU32 patches,PxU32 points,bool edits=false);
    bool grow(const SdfContactStatus& status);
    bool record(VkCommandBuffer cmd,const SdfContactInput& input);
    bool record(VkCommandBuffer cmd,const SDFMeshes&,const SDFQueue&,const SDFPatches&,
                const Buffer& materials,PxU32 materialCount,const CoreMesh* cores=nullptr);
    const Buffer& result() const { return output; }
    PxU32 managers() const { return count; }
    VkDeviceSize locationOffset() const { return sizeof(SdfContactStatus); }
    VkDeviceSize patchOffset() const { return locationOffset()+64ull*count+16ull*((count+127)/128); }
    VkDeviceSize pointOffset() const { return patchOffset()+64ull*patchCapacity; }
    VkDeviceSize forceOffset() const { return pointOffset()+16ull*pointCapacity; }
    VkDeviceSize resultBytes() const { return normalOffset()+(normals ? 16ull*pointCapacity : 0); }
    VkDeviceSize normalOffset() const { return forceOffset()+16ull*((pointCapacity+3)/4); }
};
} }
