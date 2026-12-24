// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "PrimitiveData.h"
#include "foundation/PxHashMap.h"
#include "convex/GuConvexMesh.h"

namespace physx { namespace vk {
// Offsets are uint4 indices in the geometry section of the input. Vertices
// stay in mesh space so every instance, including nonuniform scales, can
// share the same topology. No host pointer is persisted across submissions.
class ConvexHulls
{
    PxHashMap<const PxConvexMesh*,PxU32> offsets;
    PxArray<HullRecord> records;

    void append(const PxVec3& v,float w)
    {
        const TgsVector value={v.x,v.y,v.z,w};
        HullRecord r;
        PxMemCopy(&r,&value,sizeof(r));
        records.pushBack(r);
    }
public:
    ConvexHulls() : offsets(0) {}
    void clear() { offsets.clear(); records.clear(); }
    PxU32 size() const { return records.size(); }
    const HullRecord* data() const { return records.begin(); }

    bool lookup(const PxConvexMesh* mesh,PxU32& offset) const
    {
        const auto* entry=offsets.find(mesh);
        if(!entry) return false;
        offset=entry->second;
        return true;
    }

    bool collect(const PxConvexMeshGeometry& geo)
    {
        return collect(geo.convexMesh);
    }

    bool collect(const PxConvexMesh* mesh)
    {
        if(!mesh) return false;
        if(offsets.find(mesh)) return true;
        if(!mesh->isGpuCompatible()) return false;
        const Gu::ConvexHullData& h=static_cast<const Gu::ConvexMesh*>(mesh)->getHull();
        const PxU32 nv=h.mNbHullVertices,nf=h.mNbPolygons,ne=h.mNbEdges;
        const PxU16* vertices=h.getVerticesByEdges16();
        if(!vertices || nv<4 || nf<4 || nv>64 || nf>64 || ne!=nv+nf-2) return false;
        // Every edge is visited by two faces. Keep the cooked winding,
        // adjacency and vertex numbering, including ties between faces.
        const PxU32 count=2*ne;
        const PxU8* faces=h.getFacesByEdges8();
        const PxU8* indices=h.getVertexData8();
        // Validate before publishing the offset. The device uses these
        // indices directly in shared memory, including face support minima.
        for(PxU32 i=0;i<nf;++i)
        {
            const Gu::HullPolygonData& face=h.mPolygons[i];
            if(face.mNbVerts<3 || face.mNbVerts>32 || face.mMinIndex>=nv ||
               PxU32(face.mVRef8)+face.mNbVerts>count) return false;
        }
        for(PxU32 i=0;i<count;++i)
            if(indices[i]>=nv || vertices[i]>=nv || faces[i]>=nf) return false;
        const PxU32 required=3+nv+2*nf+ne+(count+3)/4;
        constexpr PxU32 maxRecords=PX_MAX_U32/sizeof(HullRecord);
        if(size()>maxRecords-required) return false;
        if(size()+required>records.capacity() &&
           !records.reserve(PxMax(size()+required,PxMin(maxRecords,2*records.capacity())))) return false;
        if(!offsets.insert(mesh,size())) return false;
        records.pushBack({nv,nf,ne,count});
        append(h.mInternal.mInternalExtents,h.mInternal.mInternalRadius);
        append(h.mCenterOfMass,0);
        for(PxU32 i=0;i<nv;++i) append(h.getHullVertices()[i],0);
        for(PxU32 i=0;i<nf;++i) append(h.mPolygons[i].mPlane.n,h.mPolygons[i].mPlane.d);
        for(PxU32 i=0;i<nf;++i)
        {
            const Gu::HullPolygonData& face=h.mPolygons[i];
            records.pushBack({face.mVRef8,face.mNbVerts,face.mMinIndex,0});
        }
        for(PxU32 i=0;i<2*ne;i+=2)
            records.pushBack({faces[i],faces[i+1],vertices[i],vertices[i+1]});
        for(PxU32 i=0;i<count;i+=4)
            records.pushBack({indices[i],indices[i+1],i+2<count ? PxU32(indices[i+2]) : 0u,
                                                       i+3<count ? PxU32(indices[i+3]) : 0u});
        return true;
    }
    void copyTo(void* dst) const
    {
        if(size()) PxMemCopy(dst,records.begin(),sizeof(HullRecord)*size());
    }
    bool instance(PrimitiveShape& s,const PxConvexMeshGeometry& geo,HullRecord* dst,PxU32 rotation) const
    {
        if(!lookup(geo.convexMesh,s.reserved[0])) return false;
        const PxVec3& scale=geo.scale.scale;
        s.x=scale.x; s.y=scale.y; s.z=scale.z;
        s.reserved[1]=rotation;
        PxMemCopy(dst+rotation,&geo.scale.rotation,sizeof(PxQuat));
        return true;
    }
};
} }
