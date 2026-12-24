// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "foundation/PxHashMap.h"
#include "foundation/PxVec3.h"

namespace physx { namespace vk {

// Single-attribute loads and articulation computations read device
// properties until the next simulation upload. Save the first pre-edit
// value for each changed body. Owners discard a retiring key before reuse.
struct DeviceMass { PxReal inverse; PxVec3 inertia; };
template<class Key,class Value> class DirectSnapshot
{
    PxHashMap<Key,Value> changes{0};
    bool complete=true;
public:
    bool valid() const { return complete; }
    bool empty() const { return !changes.size(); }
    void invalidate() { complete=false; }
    void remember(Key key,const Value& value)
    {
        if(!complete || changes.find(key)) return;
        complete=changes.reserve(2*(changes.size()+1));
        if(complete) changes.insert(key,value);
    }
    const Value* find(Key key) const
    {
        const auto* entry=changes.find(key);
        return entry?&entry->second:nullptr;
    }
    Value* editable(Key key)
    {
        return changes.find(key)?&changes[key]:nullptr;
    }
    void discard(Key key) { if(!empty()) changes.erase(key); }
    void flush()
    {
        if(!empty()) changes.clear();
        complete=true;
    }
};
template<class Key> class DirectMass : public DirectSnapshot<Key,DeviceMass>
{
public:
    void remember(Key key,PxReal inverse,const PxVec3& inertia)
    {
        DirectSnapshot<Key,DeviceMass>::remember(key,{inverse,inertia});
    }
};
} }
