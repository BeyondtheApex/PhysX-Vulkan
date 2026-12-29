// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ComputePass.h"
#include "SceneShapeCache.h"
#include "foundation/PxHashMap.h"
#include "foundation/PxBitMap.h"

namespace physx {
class PxsRigidBody;
struct PxsShapeCore;
class PxConvexMesh;
namespace Sc { class Scene; class ShapeSimBase; class BodySim; }
namespace IG { class IslandSim; }
namespace vk {
class SceneBodies;
class SceneArticulationRead;
class SceneShapes
{
    struct Owner { PxU32 node=PX_MAX_U32; const PxConvexMesh* hull=nullptr; };
    struct Hull { PxU32 block,users; };
    struct Params
    {
        PxU32 capacity,count,vertices,rowSize,firstDynamic,total,shapeCapacity,status,first,end,treeCount,linkCount;
        float ccdStep,ccdOffset;
    };
    struct Distances
    {
        PxU32 stamp=0,count=0;
        float step=0,offset=0;
    };
    Distances requested,available;
    ComputePass pass;
    VkDescriptorSet linkSet=VK_NULL_HANDLE;
    const Buffer* linkState=nullptr;
    PxU32 linkShapes=0,trees=0,links=0;
    SceneShapeCache& cache;
    SceneShapeCache saved;
    bool writing=false,pendingEdits=false;
    bool boundSlots=false;
    PxArray<Owner> owners;
    PxHashMap<const PxConvexMesh*,Hull> hulls;
    PxArray<PxU32> freeBlocks,edited;
    PxArray<RigidShape> descriptors;
    PxArray<const PxConvexMesh*> newHulls;
    PxArray<VkBufferCopy> regions;
    PxU32 blocks=0;
    Buffer shapes,points,previousShapes,previousPoints;
    bool grow(Buffer& buffer,VkDeviceSize bytes,Buffer* previous=nullptr,bool host=false);
    bool describe(PxU32 id,PxU32 node,const PxsShapeCore& shape);
    bool collectShape(const Sc::ShapeSimBase&,PxU32 node);
    static PxU32 deviceNode(const Sc::BodySim&,const SceneBodies&,const SceneArticulationRead&);
    bool init();
public:
    SceneShapes(Context& ctx,SceneShapeCache& output) : pass(ctx),cache(output),hulls(0) {}
    ~SceneShapes();
    void discardDistances() { requested=available=Distances{}; }
    void invalidate(PxU32 id);
    bool editedShape(const Sc::BodySim&,const SceneBodies&,const SceneArticulationRead&);
    bool refresh(Sc::Scene&,const SceneBodies&,const SceneArticulationRead&);
    bool contactDistances(Sc::Scene&,const SceneBodies&,const SceneArticulationRead&,const IG::IslandSim&,
                          const PxBitMap& rigid,const PxBitMap& links,float dt);
    // A matching previous device packet is provisional until every
    // slot's identity and live owner have been checked by the solver.
    // A successful full owner check applies to exactly this output and
    // this body sample block. begin() consumes it, including beginWrite
    // and failed writes. External element invalidation also invalidates
    // the sample block in SceneDynamics::invalidate.
    bool slotsBound() const { return boundSlots; }
    void bindSlots(bool valid=true) { boundSlots=valid; }
    bool begin(PxU32 directCount=0);
    PX_FORCE_INLINE bool sameSingle(PxU32 slot,PxU32 id,PxU32 node) const
    {
        return slot<cache.active.size() && cache.active[slot]==id &&
               id<cache.indices.size() && cache.indices[id]==slot &&
               id<owners.size() && owners[id].node==node;
    }
    void keepPrefix(PxU32 count)
    {
        PX_ASSERT(count<=cache.active.size());
        cache.active.forceSize_Unsafe(count);
    }
    // Collect link shapes first. Their dense link indices have a separate
    // namespace from the rigid island nodes used in the second dispatch.
    static constexpr PxU32 linkTag=0x80000000u;
    void endLinks(const Buffer& state,PxU32 treeCount,PxU32 linkCount)
    {
        linkState=&state;
        linkShapes=cache.active.size();
        trees=treeCount;
        links=linkCount;
    }
    // A queued pose slot owns its buffers and has no inherited results.
    // The shared cache takes only the valid rows after a successful fence.
    void exchangeOutput(SceneShapeCache& snapshot) { boundSlots=false; discardDistances(); cache.swap(snapshot); }
    void beginWrite();
    void finishWrite(bool submitted,bool success);
    // Read just the live single-element ID on workers. Owner validation
    // and all cache mutations remain on the serial collection path.
    static PxU32 singleElement(const PxsRigidBody& rigid);
    static PxU32 directSingleElement(const PxsRigidBody& rigid);
    bool collect(const PxsRigidBody& rigid,PxU32 node);
    bool collectSingle(PxU32 id,PxU32 node);
    bool record(VkCommandBuffer target,const Buffer& scene,PxU32 capacity,PxU32 firstDynamic,PxU32 total,
                VkBuffer writeStatus=VK_NULL_HANDLE,bool retainedIds=false);
    PxU32 publish();
    const SceneShapeCache& output() const { return cache; }
};
} }
