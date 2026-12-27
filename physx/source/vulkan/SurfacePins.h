// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SurfaceMotion.h"
#include "VolumeFilter.h"
#include "ConvexHull.h"
#include "SceneMeshes.h"
#include "foundation/PxArray.h"
#include "foundation/PxVec4.h"
#include "PxDeformableAttachment.h"
namespace physx {
class NpDeformableSurface;
class NpScene;
namespace vk {
class SceneSurfaces;
class VolumeIsland;
PxDeformableAttachment* createSurfacePin(const PxDeformableAttachmentData&);
void orphanSurfacePins(NpDeformableSurface&);
struct SurfaceMaterial;
class SurfacePins final : public ComputePass
{
    struct Push
    {
        PxU32 n,count,row,stage;
        float dt,bias;
        PxU32 tgs,refs,first,planes,slots;
        float pen;
        PxU32 tris,faceShapes,boxes,hulls,hullWords,terrain,records,fields,words,drivers,nodes,bodies,filterCount,cores;
    } p={};
    struct Primitive { PxVec4 origin,rotation; float friction; PxU32 mode; float rest,radius; PxVec4 dimensions; };
    struct Face { PxU32 x,y,z; float mu; };
    PxArray<const PxRigidActor*> drivers;
    PxArray<Primitive> planes,roundShapes,cores,boxes;
    struct HullInstance { Primitive shape; PxQuat rotation; };
    ConvexHulls hulls;
    PxArray<HullInstance> hullShapes;
    ComputePass corePass,boxPass,hullPass,terrainPass,fieldPass,dynamicPass;
    SceneSurfaces* surfaces=nullptr;
    struct TerrainCache final : SceneMeshes, PxUserAllocated
    {
        explicit TerrainCache(Context& c):SceneMeshes(c) {}
    };
    TerrainCache* cache=nullptr;
    PxArray<HullInstance> terrain,fields;
    PxArray<PxRefCounted*> meshes;
    PxArray<Face> faces;
    PxArray<float> coefficients;
    PxArray<PxU32> mask;
    PxArray<SurfaceFilterKey> movingMask;
    PxU64 filterRevision=0;
    bool dirty=true,maskDirty=true,exchangePins=false,directPrimitives=false;
    Buffer data,delta;
    void dispatch(VkCommandBuffer,PxU32 stage,PxU32 count);
public:
    explicit SurfacePins(Context& context):ComputePass(context),corePass(context),boxPass(context),hullPass(context),terrainPass(context),
                                           fieldPass(context),dynamicPass(context) {}
    ~SurfacePins() { PX_DELETE(cache); data.destroy(device); delta.destroy(device); }
    bool capture(NpScene&,SceneSurfaces&,NpDeformableSurface&,const PxArray<float>&,const PxArray<SurfaceMaterial>&);
    void refreshFriction(const PxArray<PxU16>& slots,const PxArray<SurfaceMaterial>&);
    bool prepare(VkCommandBuffer,NpDeformableSurface&,const SurfaceTime&,Buffer&,Buffer&,VolumeIsland* island=nullptr);
    VkBuffer rigidCounts() const { return p.planes || p.faceShapes ? data.handle : VK_NULL_HANDLE; }
    void publish()
    {
        if(p.planes || p.faceShapes) dirty=maskDirty=false;
        if(cache && !cache->publish()) { PX_DELETE(cache); }
    }
    void count(VkCommandBuffer);
    bool attach(VkCommandBuffer);
    void apply(VkCommandBuffer);
};
} }
