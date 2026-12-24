// SPDX-License-Identifier: Apache-2.0
#pragma once

static bool femRigidGroups(PxPhysics& sdk,PxVulkanContext& context,Errors& errors)
{
    struct Actors
    {
        PxDeformableSurface* surface;
        PxDeformableVolume* volume;
        PxRigidStatic* rigid;
        ~Actors() { PX_RELEASE(surface); PX_RELEASE(volume); PX_RELEASE(rigid); }
    } actors{PxCreateVulkanDeformableSurface(sdk,context),PxCreateVulkanDeformableVolume(sdk,context),
             sdk.createRigidStatic(PxTransform(PxIdentity))};
    if(!actors.surface || !actors.volume || !actors.rigid) return false;
    // Exercise the descriptor before mesh attachment. Padding must not be
    // read as a count, and a rigid actor has no element index array.
    PxActor* deformables[]={actors.surface,actors.volume};
    const PxU32 groupLengths[]={2,99,1,99},ids[]={0,99,1,99,2,99},zeros[]={0,99,0,99};
    for(auto* deformable:deformables)
    for(PxU32 side=0;side<2;++side)
    {
        PxDeformableElementFilterData d;
        d.actor[side]=deformable;
        d.actor[1-side]=actors.rigid;
        d.groupElementCounts[side]={groupLengths,8,2};
        d.groupElementIndices[side]={ids,8,3};
        auto valid=[&](){
            auto* filter=sdk.createDeformableElementFilter(d);
            if(!filter) return false;
            PxActor *a=nullptr,*b=nullptr;
            filter->getActors(a,b);
            filter->release();
            return a==d.actor[0] && b==d.actor[1];
        };
        if(!valid()) return false;
        d.groupElementCounts[1-side]={zeros,8,2};
        if(!valid()) return false;
        auto rejected=[&](){
            errors.expectedCode=PxErrorCode::eINVALID_PARAMETER;
            errors.expected="Vulkan element filter:";
            auto* item=sdk.createDeformableElementFilter(d);
            const bool ok=!item && !errors.expected && !errors.failed;
            PX_RELEASE(item);
            errors.expected=nullptr;
            errors.expectedCode=PxErrorCode::eINVALID_OPERATION;
            return ok;
        };
        d.groupElementCounts[1-side]={zeros,8,1};
        if(!rejected()) return false;
        d.groupElementCounts[1-side]={groupLengths,8,2};
        if(!rejected()) return false;
        d.groupElementCounts[1-side]={zeros,8,2};
        d.groupElementIndices[1-side]={ids,8,1};
        if(!rejected()) return false;
    }
    std::puts("Public rigid element groups: 8 wildcard descriptors and 12 invalid descriptors verified");
    return true;
}
