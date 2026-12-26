// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Host topology, rest configuration and partition ordering from
// PxgFEMCloth.cpp and PxgFEMClothCore.cpp, with sparse vertex forwarding.
#include "SurfaceTopology.h"
#include "GuTriangleMesh.h"
#include "foundation/PxSort.h"
#include "foundation/PxBitUtils.h"
#include <cmath>
#include <cstring>

namespace physx { namespace vk {
namespace {
using Words=PxArray<PxU32>;
struct Unit { PxU32 v[4],a,b; };
struct Edge { PxU32 a,b,opposite,face; };
struct Incident { PxU32 src,partition; };
struct EdgeOrder
{
    PxU32 n;
    bool operator()(const Edge& a,const Edge& b) const
    {
        // Keep the stock order, including wrapped keys. Above 65536
        // vertices, distinct edges may share a 32-bit key. Break just
        // those ties so the following adjacency scan sees every face.
        const PxU32 lhs=a.a+n*a.b,rhs=b.a+n*b.b;
        return lhs!=rhs?lhs>rhs:a.b>b.b;
    }
};
void store(Words& data,PxU32 index,const PxVec4& value)
{
    std::memcpy(data.begin()+4*index,&value,16);
}
bool order(PxU32 n,const PxArray<Unit>& units,bool pairs,Words& sequence,Words& ends)
{
    const PxU32 count=units.size(),arity=pairs?4:3;
    Words colors,masks,pending,offsets;
    if(!sequence.resize(count) || !colors.resize(count) || !masks.resize(n) || !pending.resize(count)) return false;
    for(PxU32 i=0;i<count;++i) pending[i]=i;
    PxU32 left=count,total=0;
    for(PxU32 base=0;left;base+=32)
    {
        PxMemZero(masks.begin(),n*sizeof(PxU32));
        PxU32 next=0;
        for(PxU32 i=0;i<left;++i)
        {
            const PxU32 index=pending[i];
            const auto& u=units[index];
            PxU32 freeBits=~0u;
            for(PxU32 j=0;j<arity;++j) freeBits&=~masks[u.v[j]];
            if(!freeBits) { pending[next++]=index; continue; }
            const PxU32 bit=PxLowestSetBit(freeBits);
            for(PxU32 j=0;j<arity;++j) masks[u.v[j]]|=1u<<bit;
            colors[index]=base+bit;
            total=PxMax(total,colors[index]+1);
        }
        left=next;
    }
    // Match the eight shell partitions by interleaving the original colors.
    // Stable scatter within each color preserves constraint order.
    const PxU32 partitions=pairs?PxMin(8u,total):total;
    if(!offsets.resize(total,0) || !ends.resize(partitions,0)) return false;
    for(auto color:colors) ++offsets[color];
    PxU32 start=0;
    for(PxU32 i=0;i<partitions;++i)
    {
        for(PxU32 k=i;k<total;k+=partitions)
        {
            PxU32 size=offsets[k];
            offsets[k]=start;
            start+=size;
        }
        ends[i]=start;
    }
    for(PxU32 i=0;i<count;++i) sequence[offsets[colors[i]]++]=i;
    return true;
}

bool forward(SurfaceBatch& batch,PxU32 n)
{
    const PxU32 count=batch.count(),base=4*count;
    auto* ids=batch.words.begin();
    auto* target=ids+base;
    auto* prefix=ids+28*count;
    Words begin;
    PxArray<Incident> incidents;
    if(!begin.resize(n+1,0) || !incidents.resize(base)) return false;
    for(PxU32 i=0;i<base;++i) ++begin[ids[i]+1];
    for(PxU32 i=1;i<=n;++i) begin[i]+=begin[i-1];
    // Fill backwards. Slots for each vertex are in partition order.
    PxU32 part=batch.ends.size()-1;
    for(PxU32 i=count;i--;)
    {
        while(part && i<batch.ends[part-1]) --part;
        for(PxU32 j=0;j<4;++j)
            incidents[--begin[ids[4*i+j]+1]]={4*i+j,part};
    }
    for(PxU32 v=0;v<n;++v)
    {
        const PxU32 end=v+1<n?begin[v+2]:base;
        PxU32 next=begin[v+1];
        for(PxU32 i=next;i<end;++i)
        {
            while(next<end && incidents[next].partition<=incidents[i].partition) ++next;
            if(next==end) target[incidents[i].src]=base+batch.copies++;
            else
            {
                const PxU32 slot=incidents[next++].src;
                target[incidents[i].src]=slot/4+(slot%4)*count;
            }
        }
        prefix[v]=batch.copies;
    }
    return true;
}
PxVec4 restTriangle(const PxVec3* p,const Unit& u)
{
    const PxVec3 a=p[u.v[1]]-p[u.v[0]],b=p[u.v[2]]-p[u.v[0]];
    const PxVec3 x=a.getNormalized(),y=a.cross(b).cross(x).getNormalized();
    const float xx=x.dot(a),yx=y.dot(a),xy=x.dot(b),yy=y.dot(b);
    const float det=xx*yy-xy*yx;
    return PxVec4(yy,-yx,-xy,xx)*(det==0.f?1.f:1.f/det);
}
float area(float base,float a,float b)
{
    const float half=.5f*(base+a+b);
    return PxSqrt(half*(half-base)*(half-a)*(half-b));
}
PxVec4 restPair(const PxVec3* p,const Unit& u,const SurfaceMaterial& a,const SurfaceMaterial& b,
                bool flatten,PxVec4& edges,PxVec4& lengths)
{
    const PxVec3 x02=p[u.v[2]]-p[u.v[0]],x03=p[u.v[3]]-p[u.v[0]];
    const PxVec3 x12=p[u.v[2]]-p[u.v[1]],x13=p[u.v[3]]-p[u.v[1]];
    const PxVec3 side=p[u.v[3]]-p[u.v[2]];
    const float length=side.magnitude();
    const PxVec3 axis=side/length;
    const PxVec3 n0=x02.cross(x03).getNormalized(),n1=x13.cross(x12).getNormalized();
    const float angle=flatten?0.f:float(std::atan2(double(n0.cross(n1).dot(axis)),double(n0.dot(n1))));
    const float stiffness=.5f*(a.stiffness+b.stiffness),thickness=.5f*(a.membrane.z+b.membrane.z);
    float inverse=-1.f;
    if(stiffness>0)
    {
        const float area0=area(length,x02.magnitude(),x03.magnitude());
        const float area1=area(length,x12.magnitude(),x13.magnitude());
        const float dual=2.f*(area0+area1)/(3.f*length);
        inverse=1.f/((stiffness*thickness*thickness*thickness)*(length/dual));
    }
    const PxVec3 y0=axis.cross(-x02).cross(axis).getNormalized();
    const PxVec3 y1=axis.cross(-x12).cross(axis).getNormalized();
    edges=PxVec4(axis.dot(-x02),y0.dot(-x02),axis.dot(-x12),y1.dot(-x12));
    lengths=PxVec4(length,0,0,0);
    return PxVec4(angle,inverse,.5f*(a.bendingDamping+b.bendingDamping),0);
}
}

bool SurfaceTopology::cook(const Gu::TriangleMesh& mesh,const SurfaceMaterial* materials,PxU32 count,bool flatten,
                           const SurfaceMaterial* rest)
{
    if(!rest) rest=materials;
    const PxU32 n=mesh.getNbVerticesFast(),t=mesh.getNbTrianglesFast();
    const auto* indices=mesh.getMaterials();
    const auto* points=mesh.getVertices();
    if(triangles || !t || !n || !count || !materials || !points || !mesh.mGRB_triIndices ||
       (indices && !mesh.mGRB_faceRemap) || t>PX_MAX_U32/12 || n>PX_MAX_U32/2) return false;
    triangles=t;
    PxArray<Edge> edges;
    PxArray<Unit> faces,single,combined,extra;
    PxArray<PxU8> used;
    if(!edges.resize(3*t) || !faces.resize(t) || !used.resize(t,0) || !slots.resize(2*t)) return false;
    for(PxU32 i=0;i<t;++i)
    {
        Unit& face=faces[i];
        auto* v=face.v;
        Gu::getVertexRefs(i,v[0],v[1],v[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
        v[3]=0;
        if(indices && mesh.mGRB_faceRemap[i]>=t) return false;
        face.a=face.b=indices?indices[mesh.mGRB_faceRemap[i]]:0;
        if(face.a>=count) return false;
        slots[i]=PxU16(face.a);
        for(PxU32 j=0;j<3;++j)
        {
            const PxU32 a=v[j],b=v[(j+1)%3];
            if(a>=n || a==b) return false;
            edges[3*i+j]={PxMin(a,b),PxMax(a,b),v[(j+2)%3],i};
        }
    }
    PxSort(edges.begin(),edges.size(),EdgeOrder{n});
    // The order in which an edge is assigned determines both its direction
    // and which triangle may emit a candidate for it.
    Words boundary,interior,edgeId,claimed,degree;
    if(!boundary.reserve(3*t) || !interior.reserve(3*t) || !edgeId.resize(3*t) ||
       !claimed.resize(3*t,0) || !degree.resize(n,0) || !contact.resize(2*n,0.f)) return false;
    for(PxU32 i=0;i<edges.size();)
    {
        PxU32 end=i+1;
        while(end<edges.size() && edges[end].a==edges[i].a && edges[end].b==edges[i].b) ++end;
        if(i+1==end) boundary.pushBack(edges[i].face);
        else
        {
            interior.pushBack(edges[end-1].face);
            for(PxU32 j=i;j+1<end;++j) interior.pushBack(edges[j].face);
        }
        for(PxU32 j=i;j<end;++j)
        {
            const PxU32 face=edges[j].face;
            for(PxU32 k=0;k<3;++k)
                if(faces[face].v[(k+2)%3]==edges[j].opposite) edgeId[3*face+k]=i;
        }
        for(PxU32 j=i;j<end;++j) for(PxU32 k=j+1;k<end;++k)
        {
            const Edge& a=edges[j];
            const Edge& b=edges[k];
            if(a.opposite==b.opposite) continue;
            const Unit unit={{a.opposite,b.opposite,a.a,a.b},faces[a.face].a,faces[b.face].a};
            if(++pairs>(PX_MAX_U32-n)/28) return false;
            const bool share=!used[a.face] && !used[b.face];
            if(!(share?combined:extra).pushBack(unit)) return false;
            if(share) used[a.face]=used[b.face]=1;
        }
        i=end;
    }
    auto assign=[&](const Words& list,PxU32 gain){
        for(PxU32 face:list)
        {
            auto& bits=faces[face].v[3];
            if(bits) continue;
            PxU32 mask=0,found=0;
            for(PxU32 j=0;j<3;++j)
                if(!claimed[edgeId[3*face+j]]) { mask|=1u<<j; ++found; }
            if(found<gain) continue;
            bits=mask;
            for(PxU32 j=0;j<3;++j) claimed[edgeId[3*face+j]]=1;
        }
    };
    assign(boundary,1);
    for(PxU32 gain=3;gain;--gain) assign(interior,gain);
    for(const Unit& face:faces) for(PxU32 j=0;j<3;++j)
    {
        const PxU32 v=face.v[j];
        contact[2*v]+=rest[face.a].friction;
        contact[2*v+1]=materials[face.a].rest;
        ++degree[v];
    }
    for(PxU32 i=0;i<n;++i) if(degree[i]) contact[2*i]/=float(degree[i]);
    const PxU32 all=t+pairs;
    if(!damping.resize(8*all)) return false;
    for(PxU32 i=0;i<t;++i)
    {
        const Unit& face=faces[i];
        if(!used[i] && !single.pushBack(face)) return false;
        std::memcpy(damping.begin()+4*i,face.v,16);
        store(damping,all+i,PxVec4(materials[face.a].membrane.w,0,0,0));
    }
    Words sequence;
    const PxU32 num=single.size();
    if(num)
    {
        if(!order(n,single,false,sequence,membrane.ends) || !membrane.words.resize(12*num)) return false;
        for(PxU32 i=0;i<num;++i)
        {
            const auto& u=single[sequence[i]];
            slots[t+i]=PxU16(u.a);
            std::memcpy(membrane.words.begin()+4*i,u.v,16);
            store(membrane.words,num+i,restTriangle(points,u));
            store(membrane.words,2*num+i,materials[u.a].membrane);
        }
    }
    PxU32 damp=t;
    auto shell=[&](const PxArray<Unit>& units,SurfaceBatch& batch){
        const PxU32 m=units.size();
        if(!m) return true;
        if(!order(n,units,true,sequence,batch.ends) || !batch.words.resize(28*m+n)) return false;
        for(PxU32 i=0;i<m;++i)
        {
            const Unit& u=units[sequence[i]];
            const auto& a=materials[u.a];
            const auto& b=materials[u.b];
            PxVec4 restEdges,lengths;
            const PxVec4 hinge=restPair(points,u,rest[u.a],rest[u.b],flatten,restEdges,lengths);
            if(&batch==&shared)
            {
                slots[t+num+i]=PxU16(u.a);
                slots[t+num+m+i]=PxU16(u.b);
            }
            std::memcpy(batch.words.begin()+4*i,u.v,16);
            store(batch.words,2*m+i,hinge);
            store(batch.words,3*m+i,restEdges);
            store(batch.words,4*m+i,lengths);
            store(batch.words,5*m+i,a.membrane);
            store(batch.words,6*m+i,b.membrane);
            std::memcpy(damping.begin()+4*damp,u.v,16);
            store(damping,all+damp,hinge);
            ++damp;
        }
        return forward(batch,n);
    };
    return shell(combined,shared) && shell(extra,bending) && damp==all;
}
} }
