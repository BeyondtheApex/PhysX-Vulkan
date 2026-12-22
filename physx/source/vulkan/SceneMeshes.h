// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "MeshMidphase.h"
#include "foundation/PxHashMap.h"

namespace physx { namespace vk {
// The SDK retains cooked meshes through the shapes. Hold one reference per
// resident mesh as well so address reuse can never alias a packed allocation.
class SceneMeshes
{
    PxArray<PxTriangleMesh*> resident,pending;
    struct Location { PxU32 current,previous; };
    PxHashMap<PxTriangleMesh*,Location> offsets;
    TriangleMeshes packed;
    void release()
    {
        for(PxU32 i=0;i<resident.size();i++) resident[i]->release();
        resident.clear();
    }
public:
    SceneMeshes() : offsets(0) {}
    ~SceneMeshes() { release(); }
    void begin() { pending.clear(); offsets.clear(); }
    bool collect(PxTriangleMesh* mesh)
    {
        if(!mesh) return false;
        if(offsets.find(mesh)) return true;
        if(pending.size()==pending.capacity() && !pending.reserve(PxMax(4u,pending.size()*2))) return false;
        if(!offsets.insert(mesh,{PX_MAX_U32,PX_MAX_U32})) return false;
        pending.pushBack(mesh);
        return true;
    }
    bool prepare(bool& changed)
    {
        changed=resident.size()!=pending.size();
        // Manager swaps may reorder queries without changing the resident
        // set. Only repack on membership changes. Match the old offset by
        // object identity before dropping any of the previous references.
        for(PxU32 i=0;i<resident.size();i++)
        {
            if(!offsets.find(resident[i])) { changed=true; continue; }
            offsets[resident[i]]={bases[i],bases[i]};
        }
        if(changed)
        {
            packed.clear();
            if(!resident.reserve(pending.size()) || !bases.resize(pending.size())) return false;
            for(PxU32 i=0;i<pending.size();i++)
            {
                if(!packed.append(*pending[i],bases[i])) return false;
                offsets[pending[i]].current=bases[i];
            }
            for(PxU32 i=0;i<pending.size();i++) pending[i]->acquireReference();
            release();
            for(PxU32 i=0;i<pending.size();i++) resident.pushBack(pending[i]);
        }
        return true;
    }
    PxU32 base(PxTriangleMesh* mesh) const { return offsets.find(mesh)->second.current; }
    PxU32 previous(PxTriangleMesh* mesh) const { return offsets.find(mesh)->second.previous; }
    PxU32 size() const { return packed.size(); }
    const MeshRecord* data() const { return packed.data(); }
private:
    PxArray<PxU32> bases;
};
} }
