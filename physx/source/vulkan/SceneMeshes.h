// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "MeshMidphase.h"
#include "foundation/PxHashMap.h"

namespace physx { namespace vk {
// The SDK retains cooked meshes through the shapes. Hold one reference per
// resident mesh as well so address reuse can never alias a packed allocation.
class SceneMeshes
{
    PxArray<PxRefCounted*> resident,pending;
    PxArray<PxU32> timestamps;
    static PxU32 timestamp(PxRefCounted* mesh)
    {
        const auto* field=mesh->is<PxHeightField>();
        return field ? field->getTimestamp() : 0;
    }
    struct Location { PxU32 current,previous; };
    PxHashMap<PxRefCounted*,Location> offsets;
    TriangleMeshes packed;
    PxArray<VkBufferCopy> copies;
    PxArray<PxHeightField*> dirty;
    VkDeviceSize bytes=0;
    void release()
    {
        for(PxU32 i=0;i<resident.size();i++) resident[i]->release();
        resident.clear();
    }
public:
    SceneMeshes() : offsets(0) {}
    ~SceneMeshes() { release(); }
    void begin() { pending.clear(); offsets.clear(); }
    bool collect(PxRefCounted* mesh)
    {
        if(!mesh) return false;
        if(offsets.find(mesh)) return true;
        if(pending.size()==pending.capacity() && !pending.reserve(PxMax(4u,pending.size()*2))) return false;
        if(!offsets.insert(mesh,{PX_MAX_U32,PX_MAX_U32})) return false;
        pending.pushBack(mesh);
        return true;
    }
    bool prepare()
    {
        copies.clear();
        dirty.clear();
        bytes=0;
        bool changed=resident.size()!=pending.size();
        // Manager swaps may reorder queries without changing the resident
        // set. Only repack on membership changes. Match the old offset by
        // object identity before dropping any of the previous references.
        for(PxU32 i=0;i<resident.size();i++)
        {
            if(!offsets.find(resident[i])) { changed=true; continue; }
            const bool edited=timestamp(resident[i])!=timestamps[i];
            offsets[resident[i]]={bases[i],edited ? PX_MAX_U32 : bases[i]};
        }
        if(!copies.reserve(PxMax(1u,pending.size()))) return false;
        if(changed)
        {
            packed.clear();
            if(!resident.reserve(pending.size()) || !bases.resize(pending.size()) || !timestamps.resize(pending.size())) return false;
            for(PxU32 i=0;i<pending.size();i++)
            {
                if(const auto* field=pending[i]->is<PxHeightField>())
                {
                    if(!packed.append(*field,bases[i])) return false;
                }
                else if(const auto* hull=pending[i]->is<PxConvexMesh>())
                {
                    if(!packed.append(*hull,bases[i])) return false;
                }
                else if(!packed.append(*static_cast<PxTriangleMesh*>(pending[i]),bases[i])) return false;
                timestamps[i]=timestamp(pending[i]);
                offsets[pending[i]].current=bases[i];
            }
            for(PxU32 i=0;i<pending.size();i++) pending[i]->acquireReference();
            release();
            for(PxU32 i=0;i<pending.size();i++) resident.pushBack(pending[i]);
            bytes=VkDeviceSize(packed.size())*sizeof(MeshRecord);
            if(bytes) copies.pushBack({0,0,bytes});
        }
        else
        {
            // modifySamples cannot resize a heightfield. Stage its native
            // samples directly, keeping every other allocation and header.
            for(PxU32 i=0;i<resident.size();i++)
            {
                if(previous(resident[i])!=PX_MAX_U32) continue;
                auto* field=resident[i]->is<PxHeightField>();
                if(!field || !dirty.reserve(resident.size())) return false;
                const auto& h=packed.data()[bases[i]];
                if(h.y!=field->getNbRows() || h.z!=field->getNbColumns()) return false;
                const VkDeviceSize count=VkDeviceSize(h.w)*sizeof(PxHeightFieldSample);
                copies.pushBack({bytes,VkDeviceSize(bases[i]+1)*sizeof(MeshRecord),count});
                bytes+=count;
                dirty.pushBack(field);
                timestamps[i]=field->getTimestamp();
            }
        }
        return true;
    }
    VkDeviceSize uploadBytes() const { return bytes; }
    bool stage(void* mapped) const
    {
        if(!bytes) return true;
        if(!mapped) return false;
        // A full rebuild always reads current SDK data. After an edit only
        // the layout of the old packed samples remains authoritative.
        if(!dirty.size()) PxMemCopy(mapped,packed.data(),size_t(bytes));
        for(PxU32 i=0;i<dirty.size();i++)
        {
            const auto& copy=copies[i];
            auto* dst=static_cast<PxU8*>(mapped)+copy.srcOffset;
            if(dirty[i]->saveCells(dst,PxU32(copy.size))!=copy.size) return false;
        }
        return true;
    }
    void upload(VkCommandBuffer cmd,VkBuffer staging,VkBuffer target) const
    {
        if(copies.size()) vkCmdCopyBuffer(cmd,staging,target,copies.size(),copies.begin());
    }
    PxU32 base(PxRefCounted* mesh) const { return offsets.find(mesh)->second.current; }
    PxU32 previous(PxRefCounted* mesh) const { return offsets.find(mesh)->second.previous; }
    PxU32 size() const { return packed.size(); }
private:
    PxArray<PxU32> bases;
};
} }
