// SPDX-License-Identifier: Apache-2.0
#include "ContactModify.h"
#include "SDFContacts.h"
#include "RigidPartition.h"
#include "PxsContext.h"
#include "PxsContactManager.h"
#include "PxsVulkanContactCount.h"
#include "PxvGlobals.h"
#include "PxvDynamics.h"
#include "PxvGeometry.h"

namespace physx { namespace vk {
namespace {
struct ContactSet : PxContactSet
{
    ContactSet(PxU32 n,PxModifiableContact* data) { mCount=n; mContacts=data; }
};
static_assert(sizeof(PxContactPatch)==64 && sizeof(PxModifiableContact)==64 &&
              sizeof(PxExtendedContact)==sizeof(TgsPoint) && sizeof(PxContact)==16,"contact modification ABI");
static_assert(offsetof(PxContactPatch,internalFlags)==48 && offsetof(PxContactPatch,startContactIndex)==44 &&
              offsetof(PxContactPatch,pad)==54 &&
              PxContactPatch::eMODIFIABLE==2 && PxContactPatch::eREGENERATE_PATCHES==64 &&
              PxContactPatch::eCOMPRESSED_MODIFIED_CONTACT==128,"patch regeneration ABI");

// CUDA routes modifiable managers through its host narrow phase. It inserts
// a real average point even for dedicated box and plane kernels. GJK already
// inserted one on device. Mesh reports reserve an extra slot per patch.
bool insertAverage(const PxcNpWorkUnit& u,bool enabled)
{
    if(!enabled) return false;
    const auto lo=PxMin(u.getGeomType0(),u.getGeomType1()),hi=PxMax(u.getGeomType0(),u.getGeomType1());
    return !(hi==PxGeometryType::eCONVEXMESH && lo!=PxGeometryType::ePLANE) &&
           !(lo==PxGeometryType::eCAPSULE && hi==PxGeometryType::eBOX);
}
PxU32 capacity(const PxcNpWorkUnit& u,const PxsContactManagerOutput& out,bool enabled)
{
    const auto* patch=reinterpret_cast<const PxContactPatch*>(out.contactPatches);
    const bool extra=insertAverage(u,enabled) && !(patch->internalFlags&PxContactPatch::eHAS_FACE_INDICES);
    return out.nbContacts+(extra ? out.nbPatches : 0);
}
}

bool ContactModify::dispatch(PxU32 stage)
{
    if(!begin()) return false;
    VkMemoryBarrier inputs={};
    inputs.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    inputs.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    inputs.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&inputs,0,NULL,0,NULL);
    bind();
    const PxU32 groups=(pairs.size()+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    const PxU32 params[]={pairs.size(),128*width,stage};
    vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),params);
    vkCmdDispatch(cmd,width,rows,1);
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_HOST_READ_BIT|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,NULL,0,NULL);
    return finish();
}

bool ContactModify::run(PxsContext& ll,const PartitionBucket& bucket,const Buffer& reports,PxU32 candidates,
                        const SDFContacts* sdf,PxU64 pointBase)
{
    typedef PxcNpWorkUnitFlag U;
    points=0;
    pairs.clear();
    zeroThresholds.clear();
    owners.clear();
    toSolver.clear();
    fromSolver.clear();
    if(!candidates) return true;
    if(!ranges.resize(bucket.count)) return false;
    PxU64 vectors=0;
    PxU32 active=0;
    for(PxU32 i=0;i<bucket.count;i++)
    {
        const auto& u=bucket.managers[i]->getWorkUnit();
        const auto& out=bucket.outputs[i];
        if(!(u.mFlags&U::eMODIFIABLE_CONTACT) || !out.nbPatches) continue;
        // Reserve one possible patch per point, all callback contacts, and
        // the force/face area following the contacts. Each job is aligned.
        const bool field=u.getGeomType0()==PxGeometryType::eTRIANGLEMESH && u.getGeomType1()==PxGeometryType::eTRIANGLEMESH;
        const bool coreMesh=PxMin(u.getGeomType0(),u.getGeomType1())==PxGeometryType::eCONVEXCORE &&
                            (PxMax(u.getGeomType0(),u.getGeomType1())==PxGeometryType::eTRIANGLEMESH ||
                             PxMax(u.getGeomType0(),u.getGeomType1())==PxGeometryType::eHEIGHTFIELD);
        if(!out.contactPatches || !out.contactPoints || out.nbPatches>(field ? 128 : coreMesh ? 16 : 4) ||
           out.nbPatches>out.nbContacts) return false;
        const PxU32 n=capacity(u,out,ll.getCreateAveragePoint());
        if(n>(field ? 896u : coreMesh ? 80u : 28u)) return false;
        vectors+=2+8*n+(n+1)/2;
        ++active;
    }
    if(!active) return true;
    if(vectors*16>ctx.properties.limits.maxStorageBufferRange ||
       !pairs.resize(active) || !toSolver.reserve(active) || !fromSolver.reserve(active) || !zeroThresholds.reserve(active) ||
       !owners.reserve(PxU32(vectors/8))) return false;
    if(!pipeline)
    {
        static const PxU32 code[]={
#include "ContactModify.inl"
        };
        if(!create(code,sizeof(code),12,3)) return false;
    }
    if(packet.size<vectors*16)
    {
        packet.destroy(device);
        if(!packet.create(ctx,vectors*16,true)) return false;
    }
    auto* jobs=static_cast<Job*>(packet.mapped);
    const auto* base=static_cast<const PxU8*>(reports.mapped);
    PxU32 id=0,cursor=2*active;
    for(PxU32 i=0;i<bucket.count;i++)
    {
        const auto& u=bucket.managers[i]->getWorkUnit();
        const auto& out=bucket.outputs[i];
        if(!(u.mFlags&U::eMODIFIABLE_CONTACT) || !out.nbPatches) continue;
        const auto* patch=reinterpret_cast<const PxContactPatch*>(out.contactPatches);
        const bool faces=patch->internalFlags&PxContactPatch::eHAS_FACE_INDICES;
        const bool average=insertAverage(u,ll.getCreateAveragePoint());
        const PxU32 n=capacity(u,out,ll.getCreateAveragePoint()),real=n-(average ? out.nbPatches : 0);
        const PxU32 flags=PxContactPatch::eMODIFIABLE|(faces ? 1u : 0u)|(average ? 256u : 0u)|
                          ((u.mFlags&U::eDISABLE_RESPONSE) ? 4u : 0u);
        const bool d0=(u.mFlags&(U::eDYNAMIC_BODY0|U::eARTICULATION_BODY0))!=0;
        const bool d1=(u.mFlags&(U::eDYNAMIC_BODY1|U::eARTICULATION_BODY1))!=0;
        const float limit=PxMin(d0 ? static_cast<const PxsBodyCore*>(u.mRigidCore0)->maxContactImpulse : PX_MAX_F32,
                                d1 ? static_cast<const PxsBodyCore*>(u.mRigidCore1)->maxContactImpulse : PX_MAX_F32);
        const PxU64 patchByte=PxU64(out.contactPatches-base),pointByte=PxU64(out.contactPoints-base);
        const PxU64 faceByte=faces ? PxU64(reinterpret_cast<const PxU8*>(out.getInternalFaceIndice())-base) : 0;
        if(!real || patchByte+64*out.nbPatches>reports.size || pointByte+16*real>reports.size ||
           ((patchByte|pointByte)&15) || (faces && ((faceByte&3) || faceByte+4*real>reports.size))) return false;
        const bool field=u.getGeomType0()==PxGeometryType::eTRIANGLEMESH &&
                         u.getGeomType1()==PxGeometryType::eTRIANGLEMESH;
        PxU32 aux=faces ? PxU32(faceByte/4) : PX_MAX_U32;
        if(field)
        {
            if(faces || !sdf || pointByte<pointBase ||
               pointByte-pointBase+16ull*real>sdf->resultBytes()-sdf->normalOffset()) return false;
            aux=PxU32((sdf->normalOffset()+pointByte-pointBase)/16);
        }
        jobs[id]={PxU32(patchByte/16),PxU32(pointByte/16),aux,
                  cursor,out.nbPatches,real,flags|(field ? 512u : 0u),0};
        PxMemCopy(&jobs[id].result,&limit,4);
        cursor+=8*n+(n+1)/2;
        auto& pair=pairs[id++];
        gPxvOffsetTable.fillPairPointers(pair,u.getShapeCore0(),u.getShapeCore1(),u.mRigidCore0,u.mRigidCore1,d0,d1);
        pair.transform[0]=ll.getTransformCache().getTransformCache(u.mTransformCache0).transform;
        pair.transform[1]=ll.getTransformCache().getTransformCache(u.mTransformCache1).transform;
    }
    const Buffer* bindings[]={&reports,&packet,sdf ? &sdf->result() : &reports};
    updateBindings(bindings,3);
    if(!dispatch(0)) return false;
    auto* data=static_cast<PxU8*>(packet.mapped);
    for(PxU32 j=0;j<active;j++)
    {
        const auto& job=jobs[j];
        if(job.result!=1 || !job.count || job.count>896 || job.base+8*job.count+(job.count+1)/2>
           (j+1<active ? jobs[j+1].base : cursor)) return false;
        auto* contacts=reinterpret_cast<PxModifiableContact*>(data+16*job.base+64*job.count);
        pairs[j].contacts=ContactSet(job.count,contacts);
    }
    if(auto* callback=ll.getContactModifyCallback()) callback->onContactModify(pairs.begin(),active);
    if(!dispatch(1)) return false;
    id=0;
    for(PxU32 i=0;i<bucket.count;i++)
    {
        const auto& u=bucket.managers[i]->getWorkUnit();
        auto& out=bucket.outputs[i];
        if(!(u.mFlags&U::eMODIFIABLE_CONTACT) || !out.nbPatches) continue;
        const auto& job=jobs[id++];
        if(job.result!=1 || job.patches>job.count) return false;
        out.nbPatches=PxU8(PxMin(job.patches,255u));
        out.nbContacts=job.patches ? PxU16(job.count) : 0;
        out.contactPatches=data+16*job.base;
        if(getVulkanPatchCount(out)!=job.patches) return false;
        out.contactPoints=out.contactPatches+64*job.count;
        out.contactForces=reinterpret_cast<PxReal*>(out.contactPoints+64*job.count);
        if(!job.patches)
        {
            // The device removed the entire response. Keep geometric touch
            // independent of the force transition so the SDK can emit LOST.
            if((u.mFlags&U::eFORCE_THRESHOLD) && !(u.mFlags&U::eDISABLE_RESPONSE))
            {
                if(!bucket.managers[i]->getShapeInteraction()) return false;
                zeroThresholds.pushBack(i);
            }
            continue;
        }
        ranges[i]={owners.size(),points};
        for(PxU32 j=0;j<job.patches;j++) owners.pushBack(i);
        toSolver.pushBack({VkDeviceSize(out.contactPoints-data),VkDeviceSize(points)*sizeof(TgsPoint),
                           VkDeviceSize(job.count)*sizeof(TgsPoint)});
        fromSolver.pushBack({VkDeviceSize(points)*4,VkDeviceSize(reinterpret_cast<PxU8*>(out.contactForces)-data),
                             VkDeviceSize(job.count)*4});
        points+=job.count;
    }
    return true;
}

// Each list is rebuilt for this frame and recorded exactly once.
void ContactModify::gather(VkCommandBuffer target,const Buffer& source,VkDeviceSize pointOffset)
{
    if(!points) return;
    for(auto& r:toSolver) r.dstOffset+=pointOffset;
    vkCmdCopyBuffer(target,packet.handle,source.handle,toSolver.size(),toSolver.begin());
}
void ContactModify::scatter(VkCommandBuffer target,const Buffer& cache,VkDeviceSize forceOffset)
{
    if(!points) return;
    for(auto& r:fromSolver) r.srcOffset+=forceOffset;
    vkCmdCopyBuffer(target,cache.handle,packet.handle,fromSolver.size(),fromSolver.begin());
}
} }
