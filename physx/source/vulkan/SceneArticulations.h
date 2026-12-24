// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationInertia.h"
#include "RigidPartition.h"
#include "SceneArticulationRead.h"
#include "SceneArticulationWrite.h"
#include "SceneArticulationUpdate.h"

namespace physx {
namespace IG { class IslandSim; }
namespace Sc { class ArticulationSim; }
namespace vk {
class SceneShapes;
struct IslandIterations;

class SceneArticulations
{
    friend class SceneArticulationReadSlot;
    friend class ParticleIsland;
    friend class VolumeIsland;
    ArticulationInertia pass;
    PxArray<Sc::ArticulationSim*> owners;
    enum Slot { Trees, Links, MotionData, Joints, State, Scratch, External, Work, Live, Pending, Upload, Download, Count };
    Buffer buffers[Count];
    ComputePass exchange;
    VkDescriptorSet exchangeSets[3]={};
    struct StateParams { PxU32 trees,links,joints,stage,springs,tendons,base,width; };
    void recordState(VkCommandBuffer,PxU32 stage);
    PxU32 links=0,dofs=0,mimics=0,tendons=0,attachments=0,error=0;
    ArticulationIterations schedule={};
    VkBufferCopy uploads[State+1]={};
    articulation::Vec gravityDt={};
    float dt=0,step=0;
    bool deferred=false,hasContacts=false,betweenTrees=false;
    bool disableSleep=false;
    bool ready=false;
    bool reserve(Slot slot,PxU64 bytes);
    bool pack(SceneShapes& shapes,float invScale,const PxU64* offsets);
public:
    enum class Motion { Mirror, Device };
    SceneArticulationRead reader;
    SceneReadQueue<SceneArticulationWrite> writer;
    SceneArticulationUpdate update;
    explicit SceneArticulations(Context& ctx,Motion mode=Motion::Mirror) :
        pass(ctx),exchange(ctx),reader(ctx),writer(ctx),update(ctx)
    {
        if(mode==Motion::Device) reader.state=&buffers[Live];
    }
    ~SceneArticulations();
    bool prepare(SceneShapes& shapes,const IG::IslandSim& sim,const PxVec3& gravity,float timestep,float scale,
               bool tgs,bool substeps,bool split,bool noSleep,PxU32& pos,PxU32& vel);
    PxU32 linkCount() const { return links; }
    bool mapContacts(const IG::IslandSim& sim,PxArray<RigidPartition::LinkRange>& ranges,
                     articulation::LinkContact* properties) const;
    void thresholdSlots(TgsBodySlot* slots) const;
    bool configure(ArticulationInertia::ContactSetup* contacts=nullptr);
    bool recordStandalone(VkCommandBuffer cmd,PxU32 pos,PxU32 vel,bool frictionEveryIteration,IslandIterations* particles=nullptr);
    const Buffer& state() const { return buffers[State]; }
    const ArticulationIterations* iterations() const { return owners.empty()?nullptr:&schedule; }
    bool recordBegin(VkCommandBuffer cmd);
    bool recordEnd(VkCommandBuffer cmd);
    bool validate();
    PxU32 status() const { return error; }
    // Called only after every solver and all readback checks succeeded.
    void publish();
};
} }
