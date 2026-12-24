// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PxIsosurfaceExtraction.h"
#include "PxVulkanParticleBuffer.h"

namespace physx
{
// Inputs are storage buffers on the extractor context, starting at byte
// zero. Missing anisotropy axes default to unit basis vectors. With active
// indices, allocate each indexed input for getMaxParticles() elements.
struct PxVulkanIsosurfaceInput
{
    VkBuffer positions=VK_NULL_HANDLE;
    VkBuffer phases=VK_NULL_HANDLE;
    VkBuffer activeIndices=VK_NULL_HANDLE;
    VkBuffer anisotropy[3]={};
    PxU32 validPhaseMask=PxParticlePhaseFlag::eParticlePhaseFluid;
    PxReal anisotropyFactor=1.f;
};

// Record at most one extraction per instance in flight. Keep configuration,
// bindings and resources unchanged through fence completion or fetchResults.
// Registration as a particle callback operates on the unsorted live set.
// Explicit recording accepts outputs of Vulkan smoothing and anisotropy.
class PxVulkanIsosurfaceExtractor : public PxVulkanParticleSystemCallback
{
public:
    enum Status : PxU32
    {
        eINVALID_INPUT=1, eVERTEX_OVERFLOW=2, eTRIANGLE_OVERFLOW=4,
        eGRID_OVERFLOW=8, eSCENE_ERROR=16
    };
    virtual bool extractIsosurface(const PxVulkanIsosurfaceInput&,PxU32 numParticles,VkCommandBuffer cmd)=0;
    virtual void setCallbackPhaseMask(PxU32 mask)=0;
    virtual void setEnabled(bool enabled)=0;
    virtual bool isEnabled() const=0;
    virtual PxIsosurfaceParams getIsosurfaceParams() const=0;
    virtual bool setIsosurfaceParams(const PxIsosurfaceParams& params)=0;
    // Sparse extractors only. As in the CUDA extractor haloSize is
    // metadata; interpolation crosses subgrids through neighbor indices.
    virtual bool getSparseGridParams(PxSparseGridParams& params) const=0;
    virtual bool setSparseGridParams(const PxSparseGridParams& params)=0;
    virtual PxU32 getMaxParticles() const=0;
    virtual bool setMaxParticles(PxU32 count)=0;
    virtual PxU32 getMaxVertices() const=0;
    virtual PxU32 getMaxTriangles() const=0;
    virtual bool setMaxVerticesAndTriangles(PxU32 vertices,PxU32 triangles)=0;
    // Device mode borrows three pairwise distinct storage buffers.
    // Capacities count PxVec4 vertices/normals and triples of PxU32.
    virtual bool setResultBufferDevice(VkBuffer vertices,VkBuffer indices,VkBuffer normals,
                                      PxU32 vertexCapacity,PxU32 triangleCapacity)=0;
    // Host mode uses SDK-owned, persistently mapped coherent buffers.
    // Pointers expire on resize, rebinding or release.
    virtual bool setResultBufferHost()=0;
    virtual const PxVec4* getVerticesHost() const=0;
    virtual const PxVec4* getNormalsHost() const=0;
    virtual const PxU32* getIndicesHost() const=0;
    // Borrowed read-only storage and transfer source. The handle is stable
    // from creation until release, including grid and output reallocations.
    // Contents describe the last completed extraction. Initial status is
    // PX_MAX_U32 with zero counts. Synchronize before reading on another
    // queue. Do not bind this buffer as an extraction input or output.
    // Device result metadata is four PxU32 words: status, vertex count,
    // triangle count and active grid count. Discard the mesh on nonzero
    // status. On vertex or triangle overflow use the required counts to
    // resize. On eGRID_OVERFLOW the grid count is a lower bound only.
    virtual VkBuffer getResultInfoDevice() const=0;
    virtual PxU32 getStatus() const=0;
    virtual PxU32 getNumVertices() const=0;
    virtual PxU32 getNumTriangles() const=0;
    virtual PxU32 getNumSubgridsInUse() const=0;
    virtual void release()=0;
};

PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanIsosurfaceExtractor* PxCreateVulkanDenseGridIsosurfaceExtractor(
    PxVulkanContext& context,const PxBounds3& bounds,PxReal cellSize,const PxIsosurfaceParams& params,
    PxU32 maxParticles,PxU32 maxVertices=512*1024,PxU32 maxTriangles=1024*1024);
// The CUDA subgrid key has signed coordinates in [-512,511]. An
// unrepresentable occupied cell or required neighbor reports eGRID_OVERFLOW.
PX_C_EXPORT PX_PHYSX_CORE_API PxVulkanIsosurfaceExtractor* PxCreateVulkanSparseGridIsosurfaceExtractor(
    PxVulkanContext& context,const PxSparseGridParams& grid,const PxIsosurfaceParams& params,
    PxU32 maxParticles,PxU32 maxVertices=512*1024,PxU32 maxTriangles=1024*1024);
}
