// SPDX-License-Identifier: Apache-2.0
#include "NpDeformableSurface.h"
#include "NpPhysics.h"
#include "NpFactory.h"
#include "NpShape.h"
#include "GuTriangleMesh.h"
#include "ComputePass.h"
#include "PxVulkanDeformableSurface.h"
#include "geometry/PxTriangleMeshGeometry.h"

namespace physx {
namespace {
using Field=PxDeformableSurfaceDataFlag;
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION,PX_FL,"%s",reason);
    return false;
}
PxVec4* noCuda()
{
    invalid("Vulkan surface arrays have no CUDA pointer. Use PxGetVulkanSurfaceBuffer.");
    return nullptr;
}
void barrier(VkCommandBuffer commands)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(commands,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

bool vk::SurfaceActor::attach(PxU32 n)
{
    if(!n || vertices || 16ull*n>ctx.properties.limits.maxStorageBufferRange) return false;
    for(auto& field:fields)
    {
        if(field.create(ctx,16ull*n,false)) continue;
        detach();
        return false;
    }
    vertices=n;
    return true;
}
void vk::SurfaceActor::detach()
{
    for(auto& field:fields) field.destroy(ctx.device);
    initialized=vertices=0;
    bounds=PxBounds3::empty();
    pending=completed=None;
    wakeDirty=true;
}
bool vk::SurfaceActor::transfer(VkCommandBuffer commands,const Buffer& packed,PxU32 mask,bool gather) const
{
    if(!vertices || !commands || !packed.handle || (mask&~PxU32(Field::eALL))) return false;
    const PxU64 bytes=16ull*vertices;
    for(PxU32 i=0;i<3;++i)
        if(fields[i].handle==packed.handle || ((mask&(1u<<i)) && packed.size<(i+1)*bytes)) return false;
    barrier(commands);
    for(PxU32 i=0;i<3;++i)
    {
        if(!(mask&(1u<<i))) continue;
        const VkBufferCopy region={gather?0:i*bytes,gather?i*bytes:0,bytes};
        vkCmdCopyBuffer(commands,gather?fields[i].handle:packed.handle,gather?packed.handle:fields[i].handle,1,&region);
    }
    barrier(commands);
    return true;
}

NpDeformableSurface::NpDeformableSurface(vk::Context& ctx)
    :NpActorTemplate(PxConcreteType::eDEFORMABLE_SURFACE,PxBaseFlag::eOWNS_MEMORY|PxBaseFlag::eIS_RELEASABLE,
                     NpType::eDEFORMABLE_SURFACE),
     mShape(nullptr),mVulkan(ctx)
{
}

PxDeformableSurface* PxCreateVulkanDeformableSurface(PxPhysics& sdk,PxVulkanContext& ctx)
{
    if(&sdk!=&PxGetPhysics()) return nullptr;
    auto* actor=PX_NEW(NpDeformableSurface)(static_cast<vk::Context&>(ctx));
    if(actor) NpFactory::getInstance().trackVulkanActor(actor);
    return actor;
}

void NpDeformableSurface::release()
{
    NpScene* scene=getNpScene();
    NP_WRITE_CHECK(scene);
    if(isAPIWriteForbidden()) { invalid("Cannot release a running surface."); return; }
    if(scene) scene->removeActor(*this,false);
    if(getNpScene()) return;
    vk::orphanSurfaceFilters(*this);
    vk::orphanSurfacePins(*this);
    vk::orphanSurfaceAttachments(*this);
    detachShape();
    PX_DELETE_THIS;
}

PxBounds3 NpDeformableSurface::getWorldBounds(float inflation) const
{
    NP_READ_CHECK(getNpScene());
    if(!getNpScene() || mVulkan.bounds.isEmpty())
    {
        invalid("World bounds require a simulated surface in a scene.");
        return PxBounds3::empty();
    }
    return PxBounds3::centerExtents(mVulkan.bounds.getCenter(),mVulkan.bounds.getExtents()*inflation);
}
bool NpDeformableSurface::isSleeping() const
{
    NP_READ_CHECK(getNpScene());
    return !getNpScene() || (mVulkan.sleeping() && !(getNpScene()->getFlags()&PxSceneFlag::eDISABLE_SLEEPING));
}

bool NpDeformableSurface::attachShape(PxShape& shape)
{
    NP_WRITE_CHECK(getNpScene());
    auto& np=static_cast<NpShape&>(shape);
    if(getNpScene() || mShape || !shape.isExclusive() || np.getActorCount() ||
       np.getGeometryTypeFast()!=PxGeometryType::eTRIANGLEMESH ||
       !(np.getCore().mShapeCoreFlags&PxShapeCoreFlag::eDEFORMABLE_SURFACE_SHAPE))
        return invalid("Surface requires an unattached exclusive deformable triangle shape outside a scene.");
    const auto& geometry=static_cast<const PxTriangleMeshGeometry&>(shape.getGeometry());
    const auto* mesh=static_cast<const Gu::TriangleMesh*>(geometry.triangleMesh);
    if(!mesh || mesh->getNbTrianglesFast()>PX_MAX_NB_DEFORMABLE_SURFACE_TRI ||
       mesh->getNbVerticesFast()>PX_MAX_NB_DEFORMABLE_SURFACE_VTX || !mesh->getNbTriangleReferences() ||
       !mVulkan.attach(mesh->getNbVerticesFast()))
        return invalid("Invalid Vulkan surface mesh, missing eENABLE_VERT_MAPPING, or allocation failed.");
    mShape=&np;
    np.onActorAttach(*this);
    updateMaterials();
    return true;
}

void NpDeformableSurface::detachShape()
{
    NP_WRITE_CHECK(getNpScene());
    if(getNpScene()) { invalid("Remove surface from scene before detaching its shape."); return; }
    if(!mShape) return;
    mVulkan.detach();
    mCore.getCore().dirtyFlags=PxDeformableSurfaceDataFlags();
    mCore.clearMaterials();
    NpShape* shape=mShape;
    mShape=nullptr;
    shape->onActorDetach();
}

PxCudaContextManager* NpDeformableSurface::getCudaContextManager() const { return nullptr; }
PxVec4* NpDeformableSurface::getPositionInvMassBufferD() { return noCuda(); }
PxVec4* NpDeformableSurface::getVelocityBufferD() { return noCuda(); }
PxVec4* NpDeformableSurface::getRestPositionBufferD() { return noCuda(); }
void NpDeformableSurface::markDirty(PxDeformableSurfaceDataFlags flags)
{
    NP_WRITE_CHECK(getNpScene());
    if(isAPIWriteForbidden() || !mShape || (PxU32(flags)&~PxU32(Field::eALL)))
    {
        invalid("Mark only attached Vulkan surface arrays dirty while idle.");
        return;
    }
    mVulkan.initialized|=PxU32(flags);
    mCore.getCore().dirtyFlags|=flags;
}

PxVulkanContext* PxGetVulkanSurfaceContext(PxDeformableSurface& surface)
{
    return &static_cast<NpDeformableSurface&>(surface).vulkan().ctx;
}

bool PxGetVulkanSurfaceBuffer(PxDeformableSurface& surface,Field::Enum field,VkDescriptorBufferInfo& range)
{
    auto& actor=static_cast<NpDeformableSurface&>(surface);
    NP_READ_CHECK(actor.getNpScene());
    range={};
    if(actor.isAPIWriteForbidden() || !actor.vulkan().vertices) return false;
    for(PxU32 i=0;i<3;++i) if(PxU32(field)==(1u<<i))
    {
        const auto& b=actor.vulkan().fields[i];
        range={b.handle,0,b.size};
        return true;
    }
    return false;
}

namespace {
bool transfer(NpDeformableSurface& actor,const PxVulkanSurfaceHostData& data,PxU32 mask,bool upload)
{
    if(actor.isAPIWriteForbidden() || (mask&~PxU32(Field::eALL))) return false;
    if(!mask) return true;
    auto& a=actor.vulkan();
    if(!a.vertices || data.count!=a.vertices || (!upload && (a.initialized&mask)!=mask)) return false;
    PxVec4* arrays[]={data.positionInvMass,data.velocity,data.restPosition};
    for(PxU32 i=0;i<3;++i) if((mask&(1u<<i)) && !arrays[i]) return false;
    const size_t bytes=16ull*a.vertices;
    vk::ComputePass pass(a.ctx);
    vk::Buffer staging;
    if(!pass.createCommands() || !staging.create(a.ctx,3*bytes,true,false,!upload)) return false;
    const auto copy=[&](){
        for(PxU32 i=0;i<3;++i) if(mask&(1u<<i))
        {
            void* ptr=static_cast<PxU8*>(staging.mapped)+i*bytes;
            if(upload) PxMemCopy(ptr,arrays[i],bytes);
            else PxMemCopy(arrays[i],ptr,bytes);
        }
    };
    if(upload) copy();
    const bool ok=pass.begin() && a.transfer(pass.cmd,staging,mask,!upload) && pass.finish();
    if(ok && !upload) copy();
    staging.destroy(a.ctx.device);
    return ok;
}
}
bool PxUploadVulkanSurfaceData(PxDeformableSurface& surface,const PxVulkanSurfaceHostData& data,
                               PxDeformableSurfaceDataFlags fields)
{
    auto& actor=static_cast<NpDeformableSurface&>(surface);
    NP_WRITE_CHECK(actor.getNpScene());
    if(!transfer(actor,data,PxU32(fields),true)) return false;
    if(fields) actor.markDirty(fields);
    return true;
}
bool PxDownloadVulkanSurfaceData(PxDeformableSurface& surface,const PxVulkanSurfaceHostData& data,
                                 PxDeformableSurfaceDataFlags fields)
{
    auto& actor=static_cast<NpDeformableSurface&>(surface);
    NP_READ_CHECK(actor.getNpScene());
    return transfer(actor,data,PxU32(fields),false);
}
}
