// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SceneRead.h"
#include "foundation/PxHashMap.h"

namespace physx {
struct PxsShapeCore;
namespace Gu { class SDF; }
namespace vk {
class SceneSDF;
class SceneSDFRead final : public SceneReadPass
{
    Buffer staged,oldAtlas,oldUpload;
public:
    explicit SceneSDFRead(Context& context) : SceneReadPass(context) {}
    ~SceneSDFRead();
    void retire(Buffer& atlas,Buffer& upload);
    bool record(SceneSDF&,const PxVulkanSDFQuery&,VkDeviceSize total);
};

class SceneSDF final : public SceneReadQueue<SceneSDFRead>
{
    friend class SceneSDFRead;
    struct Slot { const Gu::SDF* field; PxU32 refs,next; };
    PxHashMap<const PxsShapeCore*,PxU32> ids;
    PxArray<Slot> slots;
    PxU32 firstFree=PX_MAX_U32,tableSize=0;
    bool dirty=true;
    Buffer atlas,upload;
    bool prepareAtlas(VkCommandBuffer);
    bool grow(Buffer&,VkDeviceSize,bool host);
    bool pack(VkDeviceSize& bytes);
public:
    explicit SceneSDF(Context& context) : SceneReadQueue(context),ids(0) {}
    ~SceneSDF();
    bool track(const PxsShapeCore&,bool added);
    PxU32 indexOf(const PxsShapeCore&) const;
    bool recordAtlas(VkCommandBuffer cmd);
    void publishAtlas() { dirty=false; }
    const Buffer& fields() const { return atlas; }
    PxU32 fieldSlots() const { return tableSize; }
    bool submit(const PxVulkanSDFQuery&);
};
} }
