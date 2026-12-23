// SPDX-License-Identifier: Apache-2.0
#include "SceneMeshes.h"

namespace physx { namespace vk {
namespace {
PxU32 timestamp(PxRefCounted* mesh)
{
    const PxHeightField* field=mesh->is<PxHeightField>();
    return field ? field->getTimestamp() : 0;
}

VkDeviceSize packBytes(PxU32 records)
{
    return VkDeviceSize(records)*sizeof(MeshRecord);
}

void synchronize(VkCommandBuffer cmd)
{
    const VkPipelineStageFlags stages=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    VkMemoryBarrier barrier={};
    barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,stages,stages,0,1,&barrier,0,nullptr,0,nullptr);
}
}

void SceneMeshes::release()
{
    for(const auto& entry:live) entry.mesh->release();
    live.clear();
}

SceneMeshes::~SceneMeshes()
{
    release();
    resident.destroy(ctx.device);
    replacement.destroy(ctx.device);
    upload.destroy(ctx.device);
}

void SceneMeshes::begin()
{
    PX_ASSERT(!recorded);
    pending.clear();
    offsets.clear();
    planned=false;
}

bool SceneMeshes::collect(PxRefCounted* mesh)
{
    if(!mesh || planned || recorded) return false;
    if(offsets.find(mesh)) return true;
    if(pending.size()==pending.capacity() && !pending.reserve(PxMax(4u,pending.size()*2))) return false;
    if(!offsets.insert(mesh,{PX_MAX_U32,PX_MAX_U32})) return false;
    pending.pushBack(mesh);
    return true;
}

bool SceneMeshes::allocate(Buffer& buffer,VkDeviceSize required,bool host)
{
    if(buffer.size>=required) return true;
    const VkDeviceSize limit=ctx.properties.limits.maxStorageBufferRange;
    if(required>limit) return false;
    Buffer temp;
    if(!temp.create(ctx,PxMin(limit,required+required/2),host))
    {
        temp.destroy(ctx.device);
        return false;
    }
    buffer.destroy(ctx.device);
    buffer=temp;
    return true;
}

bool SceneMeshes::prepare()
{
    if(recorded || planned) return false;
    next.clear();
    fresh.clear();
    copies.clear();
    dirty.clear();
    migrations.clear();
    replacement.destroy(ctx.device);
    bytes=moved=records=0;
    const PxU32 limit=ctx.properties.limits.maxStorageBufferRange/sizeof(MeshRecord);
    const PxU32 n=pending.size();
    if(n && (!next.reserve(n) || !migrations.reserve(n) || !dirty.reserve(n) || !copies.reserve(n))) return false;
    bool relocate=false;
    for(const auto& old:live)
    {
        if(!offsets.find(old.mesh)) continue;
        const PxU32 stamp=timestamp(old.mesh);
        const bool edited=stamp!=old.timestamp;
        // A dirty field is still at old.base for the purposes of copying
        // storage. Only the contact history must lose its prior offset.
        offsets[old.mesh]={records,edited ? PX_MAX_U32 : old.base};
        next.pushBack({old.mesh,records,old.records,stamp});
        if(edited)
        {
            auto* field=old.mesh->is<PxHeightField>();
            if(!field || (PxU64(field->getNbRows())*field->getNbColumns()+3)/4+1!=old.records) return false;
            dirty.pushBack(field);
        }
        relocate|=records!=old.base;
        const VkDeviceSize src=packBytes(old.base),dst=packBytes(records),size=packBytes(old.records);
        if(migrations.size() && migrations.back().srcOffset+migrations.back().size==src)
            migrations.back().size+=size;
        else migrations.pushBack({src,dst,size});
        records+=old.records;
    }
    const PxU32 retained=records;
    changed=next.size()!=live.size() || next.size()!=n;
    for(PxRefCounted* mesh:pending)
    {
        if(offsets.find(mesh)->second.current!=PX_MAX_U32) continue;
        PxU32 start=0;
        if(const auto* field=mesh->is<PxHeightField>())
        {
            if(!fresh.append(*field,start)) return false;
        }
        else if(const auto* hull=mesh->is<PxConvexMesh>())
        {
            if(!fresh.append(*hull,start)) return false;
        }
        else if(!fresh.append(*static_cast<PxTriangleMesh*>(mesh),start)) return false;
        const PxU32 length=fresh.size()-start;
        if(!length || length>limit-records) return false;
        offsets[mesh].current=records;
        next.pushBack({mesh,records,length,timestamp(mesh)});
        records+=length;
    }
    if(relocate || packBytes(records)>resident.size)
    {
        // Vulkan forbids overlapping source/destination memory for copies.
        // Keep the previous allocation through the traversal fence.
        if(!allocate(replacement,packBytes(records),false)) return false;
        moved=packBytes(retained);
    }
    else migrations.clear();

    bytes=packBytes(fresh.size());
    if(bytes) copies.pushBack({0,packBytes(retained),bytes});
    for(auto* field:dirty)
    {
        const VkDeviceSize size=VkDeviceSize(field->getNbRows())*field->getNbColumns()*sizeof(PxHeightFieldSample);
        copies.pushBack({bytes,packBytes(base(field)+1),size});
        bytes+=size;
    }
    if(bytes)
    {
        if(!allocate(upload,bytes,true)) return false;
        if(fresh.size()) PxMemCopy(upload.mapped,fresh.data(),size_t(packBytes(fresh.size())));
        for(PxU32 i=0;i<dirty.size();++i)
        {
            const auto& copy=copies[copies.size()-dirty.size()+i];
            auto* dst=static_cast<PxU8*>(upload.mapped)+copy.srcOffset;
            if(dirty[i]->saveCells(dst,PxU32(copy.size))!=copy.size) return false;
        }
    }
    ++generation;
    planned=true;
    return true;
}

bool SceneMeshes::record(VkCommandBuffer cmd)
{
    if(!cmd || !planned || recorded || !records) return false;
    if(migrations.size() || copies.size()) synchronize(cmd);
    if(migrations.size())
    {
        vkCmdCopyBuffer(cmd,resident.handle,replacement.handle,migrations.size(),migrations.begin());
        // An edit and a relocation may affect the very same samples.
        synchronize(cmd);
    }
    if(copies.size())
    {
        vkCmdCopyBuffer(cmd,upload.handle,buffer().handle,copies.size(),copies.begin());
        synchronize(cmd);
    }
    recorded=true;
    return true;
}

bool SceneMeshes::publish()
{
    if(!planned || (records && !recorded)) return false;
    // Pin new references first, so an old and a new allocation can never
    // be confused even when SDK mesh addresses are reused.
    if(changed)
    {
        for(auto& entry:next) entry.mesh->acquireReference();
        release();
    }
    live.swap(next);
    if(replacement.handle)
    {
        PxSwap(resident,replacement);
        replacement.destroy(ctx.device);
    }
    if(!records)
    {
        resident.destroy(ctx.device);
        upload.destroy(ctx.device);
    }
    planned=recorded=false;
    return true;
}
} }
