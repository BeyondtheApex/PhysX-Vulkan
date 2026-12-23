// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "GuSDF.h"

namespace physx { namespace vk { namespace sdf {
// Word addresses, except for fine-grid byte widths. Packed as cooked,
// including quantized subgrids and the original 10:10:10 block indices.
struct Field
{
    PxVec3 lower;
    float spacing;
    PxU32 x,y,z,block;
    PxU32 coarse,starts,fine,bytes;
    PxU32 sx,sy,sz;
    float minimum,range;
};
inline bool valid(const Gu::SDF& s)
{
    const auto& d=s.mDims;
    if(!d.x || !d.y || !d.z || !s.mSdf || !(s.mSpacing>0) || !PxIsFinite(s.mSpacing) ||
       !PxIsFinite(1.f/s.mSpacing) || !s.mMeshLower.isFinite()) return false;
    auto volume=[](PxU32 x,PxU32 y,PxU32 z,PxU32 n) {
        return PxU64(x)*y<=n && PxU64(x)*y*z==n;
    };
    const PxU32 b=s.mSubgridSize;
    if(!b) return volume(d.x,d.y,d.z,s.mNumSdfs) && !s.mNumStartSlots && !s.mNumSubgridSdfs;
    if(b==PX_MAX_U32 || d.x%b || d.y%b || d.z%b || !s.mSubgridStartSlots ||
       !volume(d.x/b,d.y/b,d.z/b,s.mNumStartSlots) ||
       !volume(d.x/b+1,d.y/b+1,d.z/b+1,s.mNumSdfs)) return false;
    const auto& t=s.mSdfSubgrids3DTexBlockDim;
    const PxU32 bytes=s.mBytesPerSparsePixel;
    if((bytes!=1 && bytes!=2 && bytes!=4) || s.mNumSubgridSdfs%bytes ||
       !PxIsFinite(s.mSubgridsMinSdfValue) || !PxIsFinite(s.mSubgridsMaxSdfValue-s.mSubgridsMinSdfValue) ||
       PxMax(t.x,PxMax(t.y,t.z))>PX_MAX_U32/(b+1) ||
       !volume(t.x*(b+1),t.y*(b+1),t.z*(b+1),s.mNumSubgridSdfs/bytes) ||
       (s.mNumSubgridSdfs && !s.mSubgridSdf)) return false;
    for(PxU32 i=0;i<s.mNumStartSlots;i++)
    {
        const PxU32 v=s.mSubgridStartSlots[i];
        if(v!=PX_MAX_U32 && ((v&1023)>=t.x || ((v>>10)&1023)>=t.y || ((v>>20)&1023)>=t.z)) return false;
    }
    return true;
}

inline PxU64 words(const Gu::SDF& s)
{
    static_assert(sizeof(Field)==68 && offsetof(Field,coarse)==32 && offsetof(Field,minimum)==60,"SDF atlas ABI");
    return sizeof(Field)/4+PxU64(s.mNumSdfs)+s.mNumStartSlots+(PxU64(s.mNumSubgridSdfs)+3)/4;
}

// base is an absolute word offset after the status word and shape table.
// The owner must reserve words(s) after base, including fine-grid padding.
inline void pack(PxU32* dst,PxU32 base,const Gu::SDF& s)
{
    const auto& d=s.mDims;
    const auto& t=s.mSdfSubgrids3DTexBlockDim;
    const PxU32 b=s.mSubgridSize;
    const PxU32 coarse=base+sizeof(Field)/4,starts=coarse+s.mNumSdfs,fine=starts+s.mNumStartSlots;
    const Field h={s.mMeshLower,s.mSpacing,d.x,d.y,d.z,b,coarse,starts,fine,s.mBytesPerSparsePixel,
                   t.x*(b+1),t.y*(b+1),t.z*(b+1),s.mSubgridsMinSdfValue,s.mSubgridsMaxSdfValue-s.mSubgridsMinSdfValue};
    PxMemCopy(dst+base,&h,sizeof(h));
    PxMemCopy(dst+coarse,s.mSdf,size_t(s.mNumSdfs)*4);
    if(b) PxMemCopy(dst+starts,s.mSubgridStartSlots,size_t(s.mNumStartSlots)*4);
    if(s.mNumSubgridSdfs)
    {
        dst[fine+(s.mNumSubgridSdfs-1)/4]=0;
        PxMemCopy(dst+fine,s.mSubgridSdf,s.mNumSubgridSdfs);
    }
}
} } }
