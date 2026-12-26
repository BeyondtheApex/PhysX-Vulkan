// SPDX-License-Identifier: Apache-2.0
#include "ContactEvents.h"
#include "ContactChanges.h"
#include "PxContact.h"
#include <cstddef>
#include "PxsContactManager.h"
#include "PxcNpThreadContext.h"

namespace physx { namespace vk {
PxU32 ContactEvents::initialState(const PxsContactManager& manager,PxI32 touching,PxU8 patchCount)
{
    typedef PxcNpWorkUnitFlag Unit;
    typedef PxsContactManagerStatusFlag Status;
    const PxU32 flags=manager.getWorkUnit().mFlags;
    PxU32 state=(flags&Unit::eOUTPUT_CONSTRAINTS) ? Status::eREQUEST_CONSTRAINTS : 0;
    if((flags&Unit::eHAS_KINEMATIC_ACTOR) || !(flags&(Unit::eDYNAMIC_BODY0|Unit::eDYNAMIC_BODY1|Unit::eSOFT_BODY)))
        state|=Status::eSTATIC_OR_KINEMATIC;
    if(touching>0) state|=Status::eHAS_TOUCH;
    if(touching<0) state|=Status::eHAS_NO_TOUCH;
    return (state<<16)|(PxU32(patchCount)<<8);
}

bool ContactEvents::bindReports(const ContactChangeHeader& header,PxU64 bytes,PxU8* reports,PxU64 reportBytes,
                               PxReal* forces,PxU32 forceCount,PxsContactManagerOutput* outputs,PxU32 pairs,PxU32 pointLimit,
                               const PxU32* outputSlots,bool deviceChecked,PxU64 denseImpulseBytes)
{
    static_assert(offsetof(PxsContactManagerOutput,prevPatches)==offsetof(PxsContactManagerOutput,allflagsStart)+3,
                  "packed manager state");
    // A missing completion cookie or any device mismatch rejects the
    // entire packet before publishing a single output pointer.
    if(deviceChecked && (bytes<sizeof(header) || header.reserved0 || header.reserved1!=0x564b4350u)) return false;
    if(bytes<ContactChanges::dataBytes(pairs) || header.status || header.pairs!=pairs ||
       header.active>pairs || header.points<header.active || (pointLimit!=2 && pointLimit!=6) || header.points>PxU64(header.active)*pointLimit ||
       (pairs && (!reports || !outputs || (size_t(reports)&15))) ||
       reportBytes<ContactChanges::reportBytes(pairs,pointLimit) || (forces && forceCount<header.points)) return false;
    // Optional dense registration derives every offset from the same
    // checked map as the SDK pointers. A single contiguous impulse region
    // holds forceCount floats followed by one friction record per slot.
    if(denseImpulseBytes && (!deviceChecked || outputSlots || header.active!=pairs ||
       !forces || (size_t(forces)&3) || (PxU64(forceCount)+13ull*pairs)*4>denseImpulseBytes)) return false;
    const PxU8* base=reinterpret_cast<const PxU8*>(&header);
    const ActiveContact* active=reinterpret_cast<const ActiveContact*>(base+ContactChanges::activeOffset(pairs));
    const ContactLocation* map=reinterpret_cast<const ContactLocation*>(base+ContactChanges::locationOffset(pairs));
    const PxContactPatch* patches=reinterpret_cast<const PxContactPatch*>(reports);
    PxU32 point=0,patch=0;
    for(PxU32 i=0;i<pairs;++i)
    {
        const ContactLocation& m=map[i];
        const PxU32 touch=(m.state>>16)&PxsContactManagerStatusFlag::eTOUCH_KNOWN;
        if(((m.state>>8)&255)!=PxU32(m.count!=0) ||
           touch!=PxU32(m.count ? PxsContactManagerStatusFlag::eHAS_TOUCH : PxsContactManagerStatusFlag::eHAS_NO_TOUCH))
            return false;
        if(!m.count)
        {
            if(m.patch!=PX_MAX_U32 || m.firstPoint!=PX_MAX_U32) return false;
            continue;
        }
        if(m.count>pointLimit || m.patch!=patch || patch>=header.active || m.firstPoint!=point ||
           active[patch].slot!=i || active[patch].firstPoint!=point ||
           m.count>header.points-point || (!deviceChecked && (patches[patch].nbContacts!=m.count ||
           patches[patch].startContactIndex || patches[patch].internalFlags))) return false;
        ++patch;
        point+=m.count;
    }
    if(point!=header.points || patch!=header.active) return false;
    for(PxU32 i=0;i<pairs;++i)
    {
        const ContactLocation& m=map[i];
        PxsContactManagerOutput& out=outputs[outputSlots ? outputSlots[i] : i];
        PxMemCopy(&out.allflagsStart,&m.state,sizeof(m.state));
        out.nbContacts=PxU16(m.count);
        out.contactPatches=m.count ? reports+m.patch*sizeof(PxContactPatch) : NULL;
        out.contactPoints=m.count ? reports+pairs*sizeof(PxContactPatch)+m.firstPoint*sizeof(PxContact) : NULL;
        out.contactForces=forces && m.count ? forces+m.firstPoint : NULL;
        if(denseImpulseBytes) out.frictionPatches=reinterpret_cast<PxU8*>(forces+forceCount+13*i);
    }
    return true;
}

bool ContactEvents::publish(const ContactBucket* buckets,PxU32 size,PxBitMap& changed)
{
    found=lost=0;
    patches.clear();
    counts.clear();
    if(size && !buckets) return false;
    PxU64 patchCount=0,touchCount=0;
    PxU32 bits=0;
    for(PxU32 i=0;i<size;++i)
    {
        const ContactBucket& b=buckets[i];
        if(!b.header || b.bytes<sizeof(ContactChangeHeader) || (b.pairs && !b.managers)) return false;
        const ContactChangeHeader& h=*b.header;
        if(h.status || h.pairs!=b.pairs || h.touches>b.pairs || h.total<h.touches || h.total-h.touches>b.pairs ||
           h.active>b.pairs || h.points<h.active ||
           (b.pointLimit!=2 && b.pointLimit!=6 && b.pointLimit!=24 && b.pointLimit!=768) ||
           h.points>PxU64(b.pointLimit)*h.active ||
           sizeof(h)+PxU64(h.total)*sizeof(ContactChange)>b.bytes) return false;
        patchCount+=h.total-h.touches;
        touchCount+=h.touches;
        if(patchCount>0x7fffffffu || touchCount>PX_MAX_U32) return false;
        const ContactChange* entries=reinterpret_cast<const ContactChange*>(b.header+1);
        for(PxU32 j=0;j<h.total;++j)
        {
            const ContactChange& e=entries[j];
            const PxU32 touch=e.status&PxsContactManagerStatusFlag::eTOUCH_KNOWN;
            if(e.slot>=b.pairs || !b.managers[e.slot] ||
               (j && j!=h.touches && e.slot<=entries[j-1].slot) ||
               (j>=h.touches && e.patches==e.previous) ||
               touch!=PxU32(e.patches ? PxsContactManagerStatusFlag::eHAS_TOUCH : PxsContactManagerStatusFlag::eHAS_NO_TOUCH))
                return false;
            if(j<h.touches)
            {
                const PxU32 index=b.managers[e.slot]->getIndex();
                if(index>PX_MAX_U32-32) return false; // PxBitMap rounds up to words
                bits=PxMax(bits,index+1);
            }
        }
    }
    if(!patches.reserve(PxU32(patchCount)) || !counts.reserve(PxU32(patchCount)) || !changed.resize(bits))
        return false;

    for(PxU32 i=0;i<size;++i)
    {
        const ContactBucket& b=buckets[i];
        const ContactChangeHeader& h=*b.header;
        const ContactChange* entries=reinterpret_cast<const ContactChange*>(b.header+1);
        for(PxU32 j=0;j<h.touches;++j)
        {
            const ContactChange& e=entries[j];
            PxsContactManager& cm=*b.managers[e.slot];
            cm.getWorkUnit().mStatusFlags=e.status;
            changed.set(cm.getIndex());
            if(e.patches) ++found;
            else ++lost;
        }
        for(PxU32 j=h.touches;j<h.total;++j)
        {
            const ContactChange& e=entries[j];
            if(b.patchCache) b.patchCache[e.slot].nbPatches=e.patches;
            patches.pushBack(b.managers[e.slot]);
            counts.pushBack(PxsContactManagerOutputCounts{e.patches,e.previous,e.status,0});
        }
    }
    return true;
}

bool ContactEvents::publish(const ContactBucket* buckets,PxU32 size,PxcNpThreadContext& thread)
{
    if(!publish(buckets,size,thread.getLocalChangeTouch())) return false;
    thread.addLocalNewTouchCount(found);
    thread.addLocalLostTouchCount(lost);
    return true;
}
} }
