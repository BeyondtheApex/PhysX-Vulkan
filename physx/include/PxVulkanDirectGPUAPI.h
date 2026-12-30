// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDevice.h"
#include "PxDirectGPUAPI.h"

namespace physx
{
// eENABLE_DIRECT_GPU_API selects device-owned motion and disables sleep.
// Finish one simulation step before the first Direct request. Use these
// entry points with Vulkan buffers and binary semaphores. CUDA addresses
// and events are invalid for a Vulkan scene. Without this flag the normal
// scene retains its CPU actor updates and accepts requests before stepping.
//
// Each selected output is a tightly packed array in request order. Use the
// original PxRigidDynamicGPUAPIReadType values as indices into offsets.
// eGLOBAL_POSE uses PxTransform. All other fields use PxVec3.
// Indices are PxRigidDynamic::getGPUIndex() values for current scene members.
// Refresh them after removal, including when an island index is recycled.
struct PxVulkanRigidRead
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize offsets[5] = { VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE };
    PxU32 count = 0;
    // Optional for blocking reads, required with signal. A separate uint32
    // in data. Zero indicates success. A nonzero status leaves ALL selected
    // arrays unchanged. Bit 24 = unknown index, bit 26 = invalid number.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

// For Vulkan dynamics scenes between steps, under exclusive scene access.
// Use the context returned by PxGetVulkanSceneContext. No CUDA scene flags
// or pointers are required. Both buffers must have STORAGE_BUFFER usage,
// nonoverlapping memory, and explicit byte sizes within maxStorageBufferRange.
// All byte offsets are multiples of four. Unselected fields use VK_WHOLE_SIZE.
// Wait and signal are optional binary semaphores. A wait must have a producer
// already submitted. With signal, true means submitted. Consume status and
// data after waiting for signal, keeping all resources alive until completion.
// Without signal the call waits and returns true only for device success.
// Multiple signaled rigid, D6 and contact reads can be submitted before
// releasing a delayed producer. Each rigid read snapshots SDK edits at submission.
// Simulation and blocking Direct writes wait for readers of the resident body state.
// Host argument rejection never submits or consumes a semaphore.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanRigidDynamicData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanRigidRead& request);

// Device-selected articulations. Refresh IDs after scene removal. The
// original PxArticulationGPUAPIReadType and SDK record layouts apply.
// One block per requested ID, in request order. Root fields use one record,
// other fields use the scene maxima (outer x inner for tendon children).
// Missing elements inside a block are left untouched. Query counts again
// after adding trees. Counts are high-water marks for this scene.
struct PxVulkanArticulationRead
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize dataOffset = 0;
    PxArticulationGPUAPIReadType::Enum type = PxArticulationGPUAPIReadType::eROOT_GLOBAL_POSE;
    PxU32 count = 0;
    // Same synchronization and lifetime rules as PxVulkanRigidRead.
    // Bit 24 = invalid ID, bit 26 = nonfinite value. No partial results.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanArticulationGPUAPIMaxCounts(
    PxScene& scene, PxArticulationGPUAPIMaxCounts& counts);
PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanArticulationData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationRead& request);

// Same ID, block and buffer conventions as PxVulkanArticulationRead.
// Each selected ID must occur once. Unused tail records and structure
// padding are ignored. A validation failure rejects the whole transaction.
// See PxVulkanRigidWrite for completion and binary semaphore ownership.
// Link force, link torque and articulation computations use the device
// mass and inertia from the last successful step. SDK property edits
// become visible at the next step. Newly inserted trees use current SDK
// properties until then.
struct PxVulkanArticulationWrite
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize dataOffset = 0;
    PxArticulationGPUAPIWriteType::Enum type = PxArticulationGPUAPIWriteType::eJOINT_FORCE;
    PxU32 count = 0;
    // Optional status word, required with signal. Bit 24 = absent ID,
    // 25 = duplicate, 26 = invalid value or transformed result.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
    PxU32* completionStatus = nullptr;
};

PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanArticulationData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationWrite& request);

// Queue commands for device-resident articulations in a Direct scene
// after the first simulation. Supports all articulation write types.
// As with the synchronous setter, root and joint edits require an
// eUPDATE_KINEMATIC or simulation to propagate to child links. Until then,
// asynchronous computations may be rejected. A tree inserted since
// the last successful step has no device state yet and reports bit 24.
//
// Submit between steps with exclusive scene access. A binary signal, a
// separate status word in data and null completionStatus are required.
// An optional binary wait must already have a producer. False means no
// submission and neither semaphore is used. True means submitted. Wait
// for signal before consuming status or releasing the request resources.
// A nonzero status rejects the entire batch. Later Direct accesses use
// the same queue and observe the commands in submission order.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSubmitVulkanArticulationWrite(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationWrite& request);

// Explicit eUPDATE_KINEMATIC propagates joint and root edits to the links,
// refreshes shapes and clears joint/link accelerations and incoming forces.
// Without this call simulation propagates pending edits before collision.
// eUPDATE_KINEMATIC requires unique IDs. eARTICULATION_COMS_WORLD_FRAME
// and eARTICULATION_COMS_ROOT_FRAME allow repeated IDs, update dirty
// kinematics and return one PxVec3 per input at dataOffset. The root
// reference is the root COM, including its orientation.
// eDENSE_JACOBIANS uses (6 + maxDofs) * 6 * maxLinks floats per ID.
// Each matrix is compact row-major in its block, with six base DOFs
// for a floating root. Padding is preserved. Repeated IDs are allowed.
// eGRAVITY_COMPENSATION has maxDofs+6 floats per ID. The first six
// components for a floating base are the root force and torque.
// eMASS_MATRICES uses (maxDofs+6)^2 floats per ID in compact row-major
// order. eCORIOLIS_AND_CENTRIFUGAL_COMPENSATION uses maxDofs+6 floats.
// eCENTROIDAL_MOMENTUM_MATRICES uses four consecutive arrays starting at
// dataOffset. With M=maxDofs+6 their per-ID strides in floats are M*M
// (input mass), M (input velocity bias), 6*M (output momentum matrix)
// and 6 (output bias). Fixed-base output blocks remain untouched.
// The optional status word uses the same conventions
// as PxVulkanArticulationWrite, with bit 27 for invalid shape bounds.
struct PxVulkanArticulationCompute
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize dataOffset = 0;
    PxArticulationGPUAPIComputeType::Enum type = PxArticulationGPUAPIComputeType::eUPDATE_KINEMATIC;
    PxU32 count = 0;
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
    PxU32* completionStatus = nullptr;
};

PX_C_EXPORT PX_PHYSX_CORE_API bool PxComputeVulkanArticulationData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationCompute& request);

// Submit between steps with exclusive scene access. In Direct scenes,
// eUPDATE_KINEMATIC can follow queued writes without waiting on the host.
// At least one tree must have resident state from a successful simulation.
// A selection containing a new or removed ID fails as a whole with bit 24.
// Repeated IDs fail with bit 25. Dirty edits remain pending on failure.
// Subsequent device reads observe committed link state in queue order.
// Host shape and bounds publication may wait until the next simulation.
// Finish pending root or joint edits before submitting other computations.
// Dense Jacobians, mass matrices, gravity compensation, COMs and centroidal
// momentum are read-only. Coriolis compensation also commits recomputed
// link velocities. It requires eENABLE_DIRECT_GPU_API and a successful
// simulation since the last articulation insertion. Otherwise use
// PxComputeVulkanArticulationData.
//
// Requires a binary signal semaphore, a separate status word in data and
// null completionStatus. An optional binary wait must already have a producer.
// True means submitted. Keep all buffers and semaphores alive and refrain
// from conflicting accesses until waiting for signal. Check status before
// consuming data. A device validation error leaves the outputs unchanged.
// False means no submission and neither semaphore is used.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSubmitVulkanArticulationData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationCompute& request);

// Direct scenes only. Submit a computation with implicit propagation of
// earlier root and joint writes to the selected trees. This matches the
// CUDA computeArticulationData event path. Use the same buffer, status,
// semaphore and lifetime rules as PxSubmitVulkanArticulationData.
// Propagation and computation commit together. Failure preserves both
// the pending edits and the caller's result range. The selection must
// reference resident trees. An explicit eUPDATE_KINEMATIC still rejects
// repeated IDs. Other operations allow them and propagate once per tree.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSubmitVulkanArticulationUpdateAndCompute(
    PxScene& scene, PxVulkanContext& context, const PxVulkanArticulationCompute& request);

// Same queue, buffer lifetime and byte offset rules as PxVulkanRigidRead.
// Use PxD6Joint::getGPUIndex() and PxD6JointGPUAPIReadType. Each selected
// array is count world-space PxVec3 values, in application index order.
// A live joint without a report from the last step reads zero. Reacquire
// indices when replacing joints. An invalid ID rejects the entire batch.
struct PxVulkanD6Read
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize offsets[2] = { VK_WHOLE_SIZE, VK_WHOLE_SIZE };
    PxU32 count = 0;
    // Bit 24 = invalid ID, 26 = nonfinite result, 27 = invalid report map.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

PX_C_EXPORT PX_PHYSX_CORE_API bool PxGetVulkanD6JointData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanD6Read& request);

// Self-contained snapshot of the most recent discrete contact stream.
// Recoverable FEM overflow preserves narrow-phase contacts, with zero
// normal impulses and no friction anchors for the uncommitted solve.
// The header at byteOffset is followed by pairCount pairs and their payloads.
// Status is zero on success. Bits 0 (maxPairs), 1 (dataBytes) and 2 (32-bit
// offset overflow) mean only the header was written. Counts and requiredBytes
// include every pair even on rejection. requiredBytes saturates at PX_MAX_U32.
struct PxVulkanContactHeader
{
    PxU32 status, pairCount, requiredBytes, reserved;
};

// Byte offsets relative to the header, replacing PxGpuContactPair device
// pointers. Points use PxContact or compressed PxExtendedContact. When the
// first patch has eHAS_FACE_INDICES the PxU32 face indices follow the forces.
// Actor values are opaque host identities, valid only while the actors live.
// For articulation links PxNodeIndex::index() identifies the island node
// and articulationLinkId() the link. The tree's getGPUIndex() is separate.
struct PxVulkanContactPair
{
    PxU32 contactPatches, contactPoints, contactForces, frictionPatches;
    PxU32 transformCacheRef0, transformCacheRef1;
    PxU16 nbContacts, nbPatches;
    PxU32 pointStride;
    PxU64 nodeIndex0, nodeIndex1; // PxNodeIndex::getInd()
    PxU64 actor0, actor1;
};

struct PxVulkanContactRead
{
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0; // total accessible bytes, including byteOffset
    VkDeviceSize byteOffset = 0; // multiple of 16
    PxU32 maxPairs = PX_MAX_U32;
    // PhysX 5.9.1 CUDA excludes eMODIFY_CONTACTS from its GPU narrow
    // phase. Set false to reproduce that exclusion for mixed scenes.
    bool includeModified = true;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

// Same access, queue and semaphore rules as PxGetVulkanRigidDynamicData.
// With signal, check header.status after waiting. Without signal, a device
// capacity rejection returns false and still publishes the header.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxCopyVulkanContactData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanContactRead& request);

// One blocking queue submission under exclusive scene access. The rigid
// indices, rigid output and contact output must use nonoverlapping buffers.
// Both requests omit wait and signal. Provide a separate rigid status word.
// Up to three subsequent primary command buffers may consume these results
// on the same queue. They must be executable on this device/family, distinct,
// and remain live through return. Preserve status and contact header fields.
// Commands after the reads must handle BOTH status words, even on failure.
// True means the submission completed. Device errors such as a stale rigid
// ID or a contact capacity rejection are reported independently in the data.
// Invalid host arguments fail without submitting or running the tail.
#define PX_VULKAN_SCENE_READ_BATCH 1
PX_C_EXPORT PX_PHYSX_CORE_API bool PxReadVulkanScene(
    PxScene& scene, PxVulkanContext& context,
    const PxVulkanRigidRead& rigid, const PxVulkanContactRead& contacts,
    const VkCommandBuffer* after=nullptr, PxU32 count=0);

// As above, with up to two distinct binary waits on the whole submission.
// Each semaphore needs a prior signal submission on this device and must
// have no other consumer. All requests still omit their own wait and signal.
// Invalid host arguments leave every wait unconsumed. Once submitted, waits
// are consumed even if a device-side status reports invalid data.
// Optional D6 data is gathered before the tail. It requires its own status,
// distinct input/output buffers and no request-level semaphores. Its status
// is independent of rigid validity and the size of the contact stream.
#define PX_VULKAN_SCENE_READ_BATCH_INPUTS 1
PX_C_EXPORT PX_PHYSX_CORE_API bool PxReadVulkanSceneInputs(
    PxScene& scene, PxVulkanContext& context,
    const PxVulkanRigidRead& rigid, const PxVulkanContactRead& contacts,
    const VkSemaphore* waits, PxU32 waitCount, const PxVulkanD6Read* joints,
    const VkCommandBuffer* after=nullptr, PxU32 count=0);

// A read with the same wait, tail and status rules as the calls above.
// Contacts may be omitted for a standalone rigid read. D6 requires contacts.
// A distinct optional primary prefix (e.g. timestamps) executes before the
// producers. It must not modify their inputs. Supply a borrowed timeline
// and a positive, strictly increasing value, or leave both zero. Requires
// eTIMELINE_SEMAPHORE when signaling. The owner serializes reservations.
// A signal covers the entire batch, including tail commands. As for binary
// waits it attests completion, not data validity. Host rejection does not
// advance the timeline. Keep outstanding signal values within the device
// limit maxTimelineSemaphoreValueDifference. By default the call waits
// for completion. A failed host wait after submission is reported as
// false even if the submission subsequently retires. In that case input
// waits may have been consumed and the timeline signal may have executed.
// Do not replay a binary dependency after an error without proving its state.
// Asynchronous submission requires a timeline and a rigid-only request.
// Success then means accepted, not completed. Retain commands, semaphores
// and buffers through the signal and check the rigid status before use.
#define PX_VULKAN_SCENE_READ_SUBMISSION 1
struct PxVulkanSceneReadSubmission
{
    const VkSemaphore* waits=nullptr;
    PxU32 waitCount=0;
    const PxVulkanContactRead* contacts=nullptr;
    const PxVulkanD6Read* joints=nullptr;
    VkCommandBuffer prefix=VK_NULL_HANDLE;
    const VkCommandBuffer* after=nullptr;
    PxU32 count=0;
    VkSemaphore timeline=VK_NULL_HANDLE;
    PxU64 value=0;
    bool asynchronous=false;
};
PX_C_EXPORT PX_PHYSX_CORE_API bool PxReadVulkanSceneBatch(
    PxScene& scene, PxVulkanContext& context,
    const PxVulkanRigidRead& rigid,
    const PxVulkanSceneReadSubmission& submission);

// Same scene, buffer lifetime and binary semaphore rules as rigid reads.
// The input contains two count-element PxU32 arrays (PxShape::getGPUIndex()
// and number of active points per row) and count * maxPointCount PxVec4
// points. Coordinates are raw mesh-local xyz. The input w is ignored.
// Output has the same row stride, with normalized gradient xyz and signed
// distance w. Inactive entries and rejected batches leave results untouched.
struct PxVulkanSDFQuery
{
    VkBuffer input = VK_NULL_HANDLE;
    VkDeviceSize inputBytes = 0;
    VkDeviceSize indices = 0, counts = 0, points = 0;
    VkBuffer output = VK_NULL_HANDLE;
    VkDeviceSize outputBytes = 0;
    VkDeviceSize results = 0;
    PxU32 count = 0, maxPointCount = 0;
    // Optional separate PxU32 in output, required with signal. Bit 24 =
    // missing SDF, 25 = excessive row length, 26 = nonfinite input/result.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
};

PX_C_EXPORT PX_PHYSX_CORE_API bool PxEvaluateVulkanSDFDistances(
    PxScene& scene, PxVulkanContext& context, const PxVulkanSDFQuery& request);

// Same buffers, sizes, byte offsets and index lifetime as PxVulkanRigidRead.
// Use PxRigidDynamicGPUAPIWriteType as indices into offsets. A batch applies
// pose, velocities, force and torque in that order. Force and torque replace
// their own external acceleration components. Kinematic actors accept
// pose and velocity edits. Kinematic velocity edits change Direct API
// reads only. They neither move the actor nor drive contacts. A kinematic
// target clears earlier edits on the next successful step. Later velocity
// writes survive per component. Removal clears all edits immediately. After a
// switch to dynamic they apply on the first active step, unless replaced
// by another velocity write or cleared by explicitly putting it to sleep.
// A single force or torque channel accepts kinematic actors with zero
// response. These single-channel calls use mass, inertia and local mass
// frame orientation as of the last successful simulation. A Direct pose
// write updates the actor orientation immediately. CPU edits to mass
// properties take effect on the next step. A newly added actor uses SDK
// properties until its first successful step. Multi-channel requests
// including force or torque require dynamic actors throughout the batch
// and use current SDK mass properties.
// Duplicate targets reject the entire batch.
struct PxVulkanRigidWrite
{
    VkBuffer indices = VK_NULL_HANDLE;
    VkDeviceSize indexBytes = 0;
    VkDeviceSize indexOffset = 0;
    VkBuffer data = VK_NULL_HANDLE;
    VkDeviceSize dataBytes = 0;
    VkDeviceSize offsets[5] = { VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE, VK_WHOLE_SIZE };
    PxU32 count = 0;
    // Optional status word in data, required with signal. Additional error
    // bits: 25 duplicate node, 27 invalid shape, 28 incompatible actor.
    VkDeviceSize statusOffset = VK_WHOLE_SIZE;
    VkSemaphore wait = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
    // Optional host result. PX_MAX_U32 means no confirmed GPU completion
    // (including invalid host arguments). Otherwise the submitted batch
    // has finished and any signal semaphore must be consumed, even on error.
    PxU32* completionStatus = nullptr;
};

// Exclusive scene access between steps. Wait and signal order GPU work.
// This call always waits for the GPU before publishing SDK state and wake
// notifications. A host-side rejection does not submit. A device rejection
// signals completion with nonzero status and leaves the scene unchanged.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSetVulkanRigidDynamicData(
    PxScene& scene, PxVulkanContext& context, const PxVulkanRigidWrite& request);

// Queue pose, velocities, force or torque in a Direct scene after warmup.
// Queued pose writes validate shapes as of submission. Direct reads see
// committed poses in queue order. Internal bounds are published before
// the next broad phase, skipping shapes removed or edited in the interim.
// Only actors already resident from a successful step may be selected
// (otherwise status bit 24). All validation and scatter are on device.
// Same submission, semaphore, status and lifetime rules as
// PxSubmitVulkanArticulationWrite. Rigid reads and writes share queue order.
PX_C_EXPORT PX_PHYSX_CORE_API bool PxSubmitVulkanRigidDynamicWrite(
    PxScene& scene, PxVulkanContext& context, const PxVulkanRigidWrite& request);
}
