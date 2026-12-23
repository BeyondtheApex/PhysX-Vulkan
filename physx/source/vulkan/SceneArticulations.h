// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ArticulationInertia.h"

namespace physx {
namespace IG { class IslandSim; }
namespace Sc { class ArticulationSim; }
namespace vk {
class SceneShapes;

// Only independent trees enter this batch. Contact and constraint edges
// require shared rigid/articulation iterations and cannot be ignored.
class SceneArticulations
{
    ArticulationInertia pass;
    PxArray<Sc::ArticulationSim*> owners;
    enum Slot { Trees, Links, Motion, Joints, State, Scratch, Upload, Download, Count };
    Buffer buffers[Count];
    PxU32 links=0,dofs=0,mimics=0,tendons=0,attachments=0,error=0;
    ArticulationIterations schedule={};
    VkBufferCopy uploads[State+1]={};
    float dt=0;
    bool disableSleep=false;
    bool ready=false;
    bool reserve(Slot slot,PxU64 bytes);
    bool pack(SceneShapes& shapes,float invScale,const PxU64* offsets);
public:
    explicit SceneArticulations(Context& ctx) : pass(ctx) {}
    ~SceneArticulations();
    bool prepare(SceneShapes& shapes,const IG::IslandSim& sim,const PxVec3& gravity,float timestep,float scale,
               bool tgs,bool substeps,bool split,bool noSleep,PxU32& pos,PxU32& vel);
    bool solveStandalone(SceneShapes& shapes,PxU32 pos,PxU32 vel);
    const ArticulationIterations* iterations() const { return owners.empty()?nullptr:&schedule; }
    bool recordBegin(VkCommandBuffer cmd);
    bool recordEnd(VkCommandBuffer cmd);
    bool validate();
    PxU32 status() const { return error; }
    // Called only after every solver and all readback checks succeeded.
    void publish();
};
} }
