// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxVulkanDevice.h"
#include "PxDeformableSkinning.h"

namespace physx
{
// Vulkan counterpart of PxTrimeshSkinningGpuData and PxTetmeshSkinningGpuData.
// Record metadata lives on the host. All arrays remain on the application device.
// Use PxDeformableSkinningExt to generate the original 16-byte embedding records.
struct PxVulkanSkinningMesh
{
    enum Type { eSURFACE, eVOLUME };
    Type type = eSURFACE;
    VkDescriptorBufferInfo guideVertices = {}; // PxVec3
    VkDescriptorBufferInfo guideNormals = {};  // PxVec3, surface only
    VkDescriptorBufferInfo guideElements = {}; // packed PxU32 triples or quadruples
    VkDescriptorBufferInfo embeddings = {};    // PxTriangleMeshEmbeddingInfo or PxTetrahedronMeshEmbeddingInfo
    VkDescriptorBufferInfo skinnedVertices = {}; // PxVec3
    PxU32 nbGuideVertices = 0;
    PxU32 nbGuideElements = 0;
    PxU32 nbSkinnedVertices = 0;
    // Byte strides, zero denotes a tightly packed PxVec3.
    PxU32 vertexStride = 0;
    PxU32 normalStride = 0;
    PxU32 skinnedStride = 0;
    PxReal halfSurfaceThickness = 0;
};

class PxVulkanDeformableSkinning
{
public:
    // Each method records all meshes of the corresponding type outside a render
    // pass. threads is a parallelism hint, never a limit on elements processed.
    // Surface evaluation uses current guide normals, which may also be supplied
    // directly. The normal calculation and evaluation can share one command
    // buffer. The caller synchronizes external producers, consumers and reuse.
    // Do not overlap submissions that use the same object. No queue submission
    // or host wait is performed. Compute pipeline, set 0 and push constants change.
    virtual bool computeNormalVectors(VkCommandBuffer cmd, PxU32 threads = 8192) = 0;
    virtual bool evaluateVerticesEmbeddedIntoSurface(VkCommandBuffer cmd, PxU32 threads = 8192) = 0;
    virtual bool evaluateVerticesEmbeddedIntoVolume(VkCommandBuffer cmd, PxU32 threads = 8192) = 0;

    enum Operation { eNORMALS, eSURFACE, eVOLUME };
    enum Error { eINVALID_ELEMENT = 1, eINVALID_VERTEX = 2, eNONFINITE = 4 };
    // Read after completion of the recorded commands. Zero means successful.
    // Nonzero flags invalidate the operation's results. PX_MAX_U32 means the
    // operation is unknown or has not completed a first run.
    virtual PxU32 getStatus(Operation op) const = 0;
    virtual void release() = 0;
protected:
    virtual ~PxVulkanDeformableSkinning() {}
};

// Copies immutable bindings and retains context. Views need STORAGE_BUFFER,
// four-byte aligned offsets and strides, and explicit byte ranges. Each used
// span including the storage alignment prefix must fit maxStorageBufferRange.
// Writable arrays must not alias other fields (disjoint interleaved PxVec3
// fields with equal stride are allowed). Keep the underlying buffers alive
// until release and release only after all submitted uses have completed.
// For normals only, set nbSkinnedVertices to zero and omit embeddings and output.
// Invalid views, counts or failed allocations return null.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanDeformableSkinning* PxCreateVulkanDeformableSkinning(
    PxVulkanContext& context, const PxVulkanSkinningMesh* meshes, PxU32 meshCount);
}
