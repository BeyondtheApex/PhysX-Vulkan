// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxSimpleTypes.h"
#include "foundation/PxVec3.h"
#include "foundation/PxQuat.h"
#include "foundation/PxBitMap.h"

namespace physx {
class PxSceneDesc;
class PxLightCpuTask;
class PxBaseTask;
class PxGeometry;
class NpScene;
class NpDeformableVolume;
class NpDeformableSurface;
class PxDeformableVolume;
class PxPBDParticleSystem;
class PxVulkanContext;
struct PxGpuDynamicsMemoryConfigStatistics;
struct PxVulkanRigidRead;
struct PxVulkanD6Read;
struct PxVulkanArticulationRead;
struct PxVulkanArticulationWrite;
struct PxVulkanArticulationCompute;
struct PxArticulationGPUAPIMaxCounts;
struct PxVulkanContactRead;
struct PxVulkanSDFQuery;
struct PxsShapeCore;
struct PxsExternalAccelerationProvider;
struct PxVulkanRigidWrite;
class PxsContext;
class PxsRigidBody;
class PxvNphaseImplementationFallback;
namespace Cm { class VirtualAllocatorCallback; class PinnableBitMap; }
namespace Sc { class BodyCore; class BodySim; struct UpdateCachedParams; }
namespace Sc { class ShapeSim; class Scene; class ArticulationSim; }
namespace IG { class SimpleIslandManager; }
namespace Bp { class BroadPhase; class BoundsArray; }
namespace Dy { class Context; struct ArticulationJointCore; }
namespace vk {
struct RigidShapeResult;
PxVulkanContext& dynamicsDevice(Dy::Context&);
bool dynamicsFailed(const Dy::Context&);
bool prepareRigidAccelerations(Dy::Context&,PxsExternalAccelerationProvider&,PxU32 count);
// On true, the submitted tasks own the update and release postPartitioning.
bool scheduleRigidUpdate(Dy::Context&,PxLightCpuTask& postPartitioning,PxBaseTask& postSolver,float dt,const PxVec3& gravity);
void dynamicsDemand(const Dy::Context&,PxGpuDynamicsMemoryConfigStatistics&);
bool readDynamics(Dy::Context&,const NpScene&,PxVulkanContext&,const PxVulkanRigidRead&);
bool addParticleVolume(Sc::Scene&,PxPBDParticleSystem&);
bool supportsVolumeRigid(const PxGeometry&);
bool femCapacityExceeded(Dy::Context&);
void saveFemKinematics(Dy::Context&,Sc::BodyCore* const*,PxU32 count);
bool beginFemLoads(Dy::Context&,Sc::ArticulationSim* const*,PxU32 count);
void saveFemRigidLoads(Dy::Context&,PxsRigidBody* const*,PxU32 count);
void finishFemLoads(Dy::Context&);
bool captureSurface(Dy::Context&,NpScene&,NpDeformableSurface&,float dt,bool dynamicBodies);
void removeSurface(Dy::Context&,NpDeformableSurface&);
bool captureVolume(Dy::Context&,NpScene&,PxDeformableVolume* const*,PxU32,float dt);
void removeVolume(Dy::Context&,NpDeformableVolume&);
void cancelParticles(Dy::Context&);
void removeParticleVolume(Dy::Context&,PxPBDParticleSystem&);
bool captureParticles(Dy::Context&,NpScene&,PxPBDParticleSystem* const*,PxU32,bool rigid,float dt);
void trackArticulation(Dy::Context&,Sc::ArticulationSim&,bool added);
const PxArticulationGPUAPIMaxCounts& articulationMaxCounts(Dy::Context&);
bool updateArticulations(Dy::Context&,NpScene&,PxVulkanContext*,const PxVulkanArticulationCompute*);
bool enqueueArticulationCompute(Dy::Context&,NpScene&,PxVulkanContext&,const PxVulkanArticulationCompute&,bool propagate);
bool writeArticulations(Dy::Context&,PxVulkanContext&,const PxVulkanArticulationWrite&,float wake,bool asynchronous=false);
bool readArticulations(Dy::Context&,PxVulkanContext&,const PxVulkanArticulationRead&);
bool readD6(Dy::Context&,PxVulkanContext&,const PxVulkanD6Read&);
bool readContacts(Dy::Context&,PxVulkanContext&,const PxVulkanContactRead&);
struct SceneReadBatch;
bool readScene(Dy::Context&,const NpScene&,PxVulkanContext&,const PxVulkanRigidRead&,const PxVulkanContactRead&,SceneReadBatch&);
PxU32 shapeIndex(const Dy::Context&,const PxsShapeCore&);
bool evaluateSDF(Dy::Context&,PxVulkanContext&,const PxVulkanSDFQuery&);
void setD6Owner(Dy::Context&,PxU32 id,bool live);
bool writeDynamics(Dy::Context&,NpScene&,PxVulkanContext&,const PxVulkanRigidWrite&,bool asynchronous=false);
// Per task, coalesce adjacent elements sharing a broadphase bitmap word.
// The final merge is atomic because the next task may share this word.
struct ShapeChanges
{
    PxU32 word=0,mask=0;
    void flush(Cm::PinnableBitMap& changed);
};
void publishShapes(const Dy::Context&,const Sc::BodySim&,const Sc::UpdateCachedParams&,Cm::PinnableBitMap&,ShapeChanges* pending=nullptr);
// Borrowed from the validated frame until the task continuation drains.
struct DirectShapeRows
{
    const PxU32* ids;
    const RigidShapeResult* results;
    void publish(PxU32 first,PxU32 end,const Sc::UpdateCachedParams&,Cm::PinnableBitMap&) const;
};
DirectShapeRows directShapeRows(const Dy::Context&,PxU32 count);
void publishWrittenShapes(Sc::Scene&,const Sc::BodySim&);
void publishWrittenShape(Sc::Scene&,const Sc::ShapeSim&,const RigidShapeResult&);
void invalidatePrimitiveOrder(Dy::Context& dynamics);
void invalidateShape(Dy::Context& dynamics,PxU32 id);
bool editedShape(Dy::Context&,const Sc::BodySim&);
void updateContactDistances(Dy::Context&,Sc::Scene&,const PxBitMap&,const PxBitMap&,float dt);
const RigidShapeResult* integratedShape(const Dy::Context& dynamics,PxU32 id);
// Called before returning an island node to the allocation pool.
void retireBody(Dy::Context&,PxU32 node);
void invalidateDirectVelocity(Dy::Context&,Sc::BodySim&,PxU32 mask,bool reset);
void queueDirectTarget(Dy::Context&,PxU32 node);
void preserveDirectMass(Dy::Context&,const Sc::BodySim&);
void preserveDirectMassFrame(Dy::Context&,const Sc::BodySim&,PxQuat&);
void preserveDirectJointFrame(Dy::Context&,const Sc::BodySim&,const Dy::ArticulationJointCore&);
void setDirectActorRotation(Dy::Context&,PxU32,const PxQuat&);
void registerBody(Dy::Context&,PxU32 node);
// Invalidate sampled host attributes and shape IDs, not device motion.
void invalidateBodySamples(Dy::Context&);
// Valid between the solver fence and the next simulation step.
void readBodyAcceleration(const Dy::Context&,PxU32 node,PxU32& lastNode,PxVec3& linear,PxVec3& angular);
Dy::Context* createSceneDynamics(PxsContext&,PxvNphaseImplementationFallback&,IG::SimpleIslandManager&,
                                 Cm::VirtualAllocatorCallback&,Bp::BroadPhase*,PxVulkanContext*,const Bp::BoundsArray&,const PxSceneDesc&,PxU64);
}
}
