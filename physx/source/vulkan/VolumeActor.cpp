// SPDX-License-Identifier: Apache-2.0
#include "NpDeformableVolume.h"
#include "NpPhysics.h"
#include "NpFactory.h"
#include "VolumeFilter.h"
#include "VolumeAnchors.h"
#include "NpShape.h"
#include "PxVulkanDeformableVolume.h"
#include "geometry/PxTetrahedronMeshGeometry.h"

namespace physx {
namespace {
using Field=PxDeformableVolumeDataFlag;
bool invalid(const char* message)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"%s",message);
    return false;
}
PxVec4* noCudaAddress()
{
    invalid("Vulkan volume arrays have no CUDA pointer. Use PxGetVulkanVolumeBuffer.");
    return nullptr;
}
}

NpDeformableVolume::NpDeformableVolume(vk::Context& ctx)
    :NpActorTemplate(PxConcreteType::eDEFORMABLE_VOLUME,PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE,
                     NpType::eDEFORMABLE_VOLUME),
     mShape(nullptr),mSimulationMesh(nullptr),mAuxData(nullptr),mVulkan(ctx)
{
}

PxDeformableVolume* PxCreateVulkanDeformableVolume(PxPhysics& sdk,PxVulkanContext& ctx)
{
    if(&sdk!=&PxGetPhysics()) return nullptr;
    auto* actor=PX_NEW(NpDeformableVolume)(static_cast<vk::Context&>(ctx));
    if(actor) NpFactory::getInstance().trackVulkanActor(actor);
    return actor;
}

void NpDeformableVolume::release()
{
    NpScene* scene=getNpScene();
    NP_WRITE_CHECK(scene);
    if(isAPIWriteForbidden())
    {
        invalid("Cannot release a running volume.");
        return;
    }
    if(scene) scene->removeActor(*this,false);
    if(getNpScene()) return;
    vk::orphanVolumeAnchors(*this);
    vk::orphanVolumeFilters(*this);
    detachSimulationMesh();
    detachShape();
    PX_DELETE_THIS;
}

PxBounds3 NpDeformableVolume::getWorldBounds(float inflation) const
{
    NP_READ_CHECK(getNpScene());
    if(!getNpScene() || mVulkan.bounds.isEmpty())
    {
        invalid("World bounds require a simulated volume in a scene.");
        return PxBounds3::empty();
    }
    return PxBounds3::centerExtents(mVulkan.bounds.getCenter(),mVulkan.bounds.getExtents()*inflation);
}

bool NpDeformableVolume::isSleeping() const
{
    NP_READ_CHECK(getNpScene());
    return !getNpScene() || (mVulkan.sleeping() && !(getNpScene()->getFlags()&PxSceneFlag::eDISABLE_SLEEPING));
}

bool NpDeformableVolume::attachShape(PxShape& shape)
{
    NP_WRITE_CHECK(getNpScene());
    auto& np=static_cast<NpShape&>(shape);
    if(getNpScene() || mShape || !shape.isExclusive() || np.getActorCount() ||
       np.getGeometryTypeFast()!=PxGeometryType::eTETRAHEDRONMESH ||
       !(np.getCore().mShapeCoreFlags&PxShapeCoreFlag::eDEFORMABLE_VOLUME_SHAPE))
        return invalid("Volume requires an unattached exclusive volume tetrahedron shape outside a scene.");
    const auto* mesh=static_cast<const PxTetrahedronMeshGeometry&>(shape.getGeometry()).tetrahedronMesh;
    if(mesh && mAuxData && !mAuxData->matchesCollision(*mesh))
        return invalid("Volume collision mesh dimensions do not match the cooked auxiliary data.");
    if(!mesh || mesh->getNbTetrahedrons()>PX_MAX_NB_DEFORMABLE_VOLUME_TET ||
       !mVulkan.streams.attachCollision(mesh->getNbVertices()))
        return invalid("Invalid collision mesh or Vulkan volume allocation failure.");
    mShape=&np;
    np.onActorAttach(*this);
    updateMaterials();
    return true;
}

void NpDeformableVolume::detachShape()
{
    NP_WRITE_CHECK(getNpScene());
    if(getNpScene()) { invalid("Remove volume from scene before detaching its shape."); return; }
    if(!mShape) return;
    mVulkan.streams.detachCollision();
    mCore.getCore().dirtyFlags.clear(Field::ePOSITION_INVMASS);
    mCore.getCore().dirtyFlags.clear(Field::eREST_POSITION_INVMASS);
    mCore.clearMaterials();
    NpShape* shape=mShape;
    mShape=nullptr;
    shape->onActorDetach();
}

bool NpDeformableVolume::attachSimulationMesh(PxTetrahedronMesh& mesh,PxDeformableVolumeAuxData& aux)
{
    NP_WRITE_CHECK(getNpScene());
    const auto& data=static_cast<const Gu::DeformableVolumeAuxData&>(aux);
    const auto* collision=getCollisionMesh();
    if(!data.matchesSimulation(mesh) || (collision && !data.matchesCollision(*collision)))
        return invalid("Volume mesh dimensions do not match the cooked auxiliary data.");
    if(getNpScene() || mSimulationMesh || mesh.getNbTetrahedrons()>PX_MAX_NB_DEFORMABLE_VOLUME_TET ||
       !mVulkan.streams.attachSimulation(mesh.getNbVertices()))
        return invalid("Cannot attach volume simulation mesh. Check scene, existing mesh, size and memory.");
    mesh.acquireReference();
    aux.acquireReference();
    mSimulationMesh=static_cast<Gu::TetrahedronMesh*>(&mesh);
    mAuxData=static_cast<Gu::DeformableVolumeAuxData*>(&aux);
    return true;
}

void NpDeformableVolume::detachSimulationMesh()
{
    NP_WRITE_CHECK(getNpScene());
    if(getNpScene()) { invalid("Remove volume from scene before detaching its simulation mesh."); return; }
    if(!mSimulationMesh) return;
    mVulkan.targets={};
    mVulkan.streams.detachSimulation();
    mCore.getCore().dirtyFlags.clear(Field::eSIM_POSITION_INVMASS);
    mCore.getCore().dirtyFlags.clear(Field::eSIM_VELOCITY);
    PX_RELEASE(mSimulationMesh);
    PX_RELEASE(mAuxData);
}

PxTetrahedronMesh* NpDeformableVolume::getCollisionMesh()
{
    return mShape?static_cast<const PxTetrahedronMeshGeometry&>(mShape->getGeometry()).tetrahedronMesh:nullptr;
}

const PxTetrahedronMesh* NpDeformableVolume::getCollisionMesh() const
{
    return mShape?static_cast<const PxTetrahedronMeshGeometry&>(mShape->getGeometry()).tetrahedronMesh:nullptr;
}

PxU32 NpDeformableVolume::getGpuDeformableVolumeIndex()
{
    NP_READ_CHECK(getNpScene());
    if(!getNpScene()) invalid("GPU index requires a volume in a scene.");
    return mVulkan.gpuIndex;
}

PxCudaContextManager* NpDeformableVolume::getCudaContextManager() const { return nullptr; }
PxVec4* NpDeformableVolume::getPositionInvMassBufferD() { return noCudaAddress(); }
PxVec4* NpDeformableVolume::getRestPositionBufferD() { return noCudaAddress(); }
PxVec4* NpDeformableVolume::getSimPositionInvMassBufferD() { return noCudaAddress(); }
PxVec4* NpDeformableVolume::getSimVelocityBufferD() { return noCudaAddress(); }
void NpDeformableVolume::setKinematicTargetBufferD(const PxVec4* ptr)
{
    if(ptr || !PxSetVulkanVolumeKinematicTargets(*this,mVulkan.ctx,nullptr))
        invalid("Use PxSetVulkanVolumeKinematicTargets on an idle Vulkan volume.");
}

bool PxSetVulkanVolumeKinematicTargets(PxDeformableVolume& volume,PxVulkanContext& context,
                                       const VkDescriptorBufferInfo* range)
{
    auto& actor=static_cast<NpDeformableVolume&>(volume);
    NP_WRITE_CHECK(actor.getNpScene());
    auto& state=actor.vulkan();
    if(actor.isAPIWriteForbidden() || &context!=&state.ctx) return false;
    if(range)
    {
        const auto* sim=state.streams.get(Field::eSIM_POSITION_INVMASS);
        if(!sim || !range->buffer || range->offset%16 || range->range!=sim->size ||
           range->offset>UINT64_MAX-range->range) return false;
    }
    state.targets=range?*range:VkDescriptorBufferInfo{};
    actor.getCore().getCore().dirty=true;
    return true;
}

PxVulkanContext* PxGetVulkanVolumeContext(PxDeformableVolume& volume)
{
    return &static_cast<NpDeformableVolume&>(volume).vulkan().ctx;
}

bool PxGetVulkanVolumeStressBuffer(PxDeformableVolume& volume,VkDescriptorBufferInfo& range,bool& singular)
{
    singular=false;
    auto& actor=static_cast<NpDeformableVolume&>(volume);
    NP_READ_CHECK(actor.getNpScene());
    range={};
    if(actor.isAPIWriteForbidden() || !actor.getNpScene() ||
       !(actor.getCore().getCore().volumeFlags&PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR)) return false;
    range=actor.vulkan().stress;
    singular=range.buffer && actor.vulkan().singularStress;
    return range.buffer!=VK_NULL_HANDLE;
}

bool PxGetVulkanVolumeBuffer(PxDeformableVolume& volume,Field::Enum field,VkDescriptorBufferInfo& range)
{
    auto& actor=static_cast<NpDeformableVolume&>(volume);
    NP_READ_CHECK(actor.getNpScene());
    range={};
    if(actor.isAPIWriteForbidden()) return false;
    const auto* buffer=actor.vulkan().streams.get(field);
    if(!buffer) return false;
    range={buffer->handle,0,buffer->size};
    return true;
}

namespace {
bool transfer(NpDeformableVolume& actor,const PxVulkanVolumeHostData& data,PxU32 mask,bool upload)
{
    if(actor.isAPIWriteForbidden() || (mask&~PxU32(Field::eALL))) return false;
    if(!mask) return true;
    auto& vkActor=actor.vulkan();
    auto& streams=vkActor.streams;
    const Field::Enum fields[]={Field::eSIM_POSITION_INVMASS,Field::eSIM_VELOCITY,
                                Field::ePOSITION_INVMASS,Field::eREST_POSITION_INVMASS};
    PxVec4* arrays[]={data.simPositionInvMass,data.simVelocity,data.positionInvMass,data.restPosition};
    VkDeviceSize offset[5]={};
    for(PxU32 i=0;i<4;++i)
    {
        const auto* b=streams.get(fields[i]);
        const PxU32 count=i<2?data.simulationCount:data.collisionCount;
        if((fields[i]&mask) && (!b || !arrays[i] || b->size!=16ull*count)) return false;
        offset[i+1]=offset[i]+(b?b->size:0);
    }
    auto& ctx=vkActor.ctx;
    vk::ComputePass pass(ctx);
    vk::Buffer staging;
    if(!pass.createCommands() || !staging.create(ctx,offset[4],true,false,!upload)) return false;
    const auto copy=[&](){
        for(PxU32 i=0;i<4;++i) if(mask&fields[i])
        {
            void* ptr=static_cast<PxU8*>(staging.mapped)+offset[i];
            const size_t bytes=size_t(offset[i+1]-offset[i]);
            if(upload) PxMemCopy(ptr,arrays[i],bytes);
            else PxMemCopy(arrays[i],ptr,bytes);
        }
    };
    if(upload) copy();
    const bool ok=pass.begin() &&
        (upload?streams.upload(pass.cmd,staging,mask):streams.download(pass.cmd,staging,mask)) && pass.finish();
    if(ok && !upload) copy();
    staging.destroy(ctx.device);
    return ok;
}
}

void PxFreeVulkanVolumeHostMirror(PxVec4*& simPositionInvMass,PxVec4*& simVelocity,
                                  PxVec4*& positionInvMass,PxVec4*& restPosition)
{
    PX_FREE(simPositionInvMass);
    PX_FREE(simVelocity);
    PX_FREE(positionInvMass);
    PX_FREE(restPosition);
}

bool PxUploadVulkanVolumeData(PxDeformableVolume& volume,const PxVulkanVolumeHostData& data,
                              PxDeformableVolumeDataFlags fields)
{
    auto& actor=static_cast<NpDeformableVolume&>(volume);
    NP_WRITE_CHECK(actor.getNpScene());
    if(!transfer(actor,data,PxU32(fields),true)) return false;
    actor.markDirty(fields);
    return true;
}

bool PxDownloadVulkanVolumeData(PxDeformableVolume& volume,const PxVulkanVolumeHostData& data,
                                PxDeformableVolumeDataFlags fields)
{
    auto& actor=static_cast<NpDeformableVolume&>(volume);
    NP_READ_CHECK(actor.getNpScene());
    return transfer(actor,data,PxU32(fields),false);
}
}
