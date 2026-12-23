// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cooking/PxCooking.h"
#include "geometry/PxMeshScale.h"
#include "convex/GuConvexMesh.h"
#include "GuBounds.h"
#include "geometry/PxHeightField.h"
#include "geometry/PxHeightFieldDesc.h"
#include "../../source/vulkan/MeshData.h"
#include "../../source/vulkan/PrimitiveData.h"
#include <cmath>
#include <vector>

namespace regression { namespace mesh {
using namespace physx;
enum class Kind { Candidates, Sphere, Capsule, Box, Hull };
constexpr vk::PrimitiveMaterial materials[]={
    {0.5f,0.625f,0.2f,0,0,0,0,0},
    {0.75f,0.25f,0.8f,0,0,1,3,1},
    {0.1f,0.4f,0.15f,0,1,2,2,2},
    {0.35f,0.6f,-32.f,2.f,16,3,1,3},
    {0.45f,0.8f,-64.f,5.f,0,2,2,0}
};
constexpr unsigned materialCount=sizeof(materials)/sizeof(materials[0]);
constexpr unsigned gridQueries=1057;
constexpr unsigned layers[]={6,7,31,32,33,64,65,129};
constexpr float spacing=1.f/1048576;
constexpr unsigned queryCount(bool spheres) { return gridQueries+(spheres ? sizeof(layers)/sizeof(*layers) : 0); }
constexpr unsigned sizes[]={3,38,71,129};
inline PxTriangleMesh* cook(unsigned index,bool gpu=true)
{
    const unsigned side=sizes[index],pitch=side+1;
    std::vector<PxVec3> vertices;
    std::vector<PxU32> faces;
    std::vector<PxMaterialTableIndex> slots;
    if(index==3) {
        // All projected points coincide in sphere space. Depths differ
        // by less than the cluster bias, including across batch boundaries.
        for(unsigned i=0;i<side;i++) {
            const float y=-float(i+1)*spacing;
            vertices.emplace_back(-1.f,y,-1.f);
            vertices.emplace_back(0.f,y,1.f);
            vertices.emplace_back(1.f,y,-1.f);
            faces.insert(faces.end(),{3*i,3*i+1,3*i+2});
            slots.push_back(PxMaterialTableIndex(i%7));
        }
    } else for(unsigned z=0;z<=side;z++)
        for(unsigned x=0;x<=side;x++)
        {
            const int noise=int((13*x+z*17+x*z)%23)-11;
            vertices.emplace_back(float(x)-0.5f*side,index ? noise*(1.f/64) : 0.f,float(z)-0.5f*side);
            if(x==side || z==side) continue;
            const unsigned a=x+pitch*z,b=a+pitch;
            faces.insert(faces.end(),{a,b,a+1,a+1,b,b+1});
            slots.push_back(PxMaterialTableIndex((x+2*z)%7));
            slots.push_back(PxMaterialTableIndex((5*x+z+3)%7));
        }
    PxTriangleMeshDesc desc;
    desc.points.count=PxU32(vertices.size());
    desc.points.stride=sizeof(PxVec3);
    desc.points.data=vertices.data();
    desc.triangles.count=PxU32(faces.size()/3);
    desc.triangles.stride=3*sizeof(PxU32);
    desc.triangles.data=faces.data();
    if(index!=1) {
        desc.materialIndices.data=slots.data();
        desc.materialIndices.stride=sizeof(slots[0]);
    }
    PxCookingParams params{PxTolerancesScale()};
    params.buildGPUData=gpu;
    params.suppressTriangleMeshRemapTable=index==1;
    if(index==2) params.meshPreprocessParams|=PxMeshPreprocessingFlag::eFORCE_32BIT_INDICES;
    return PxCreateTriangleMesh(params,desc);
}
inline vk::TgsVector pack(PxVec3 v,float w=0) { return {v.x,v.y,v.z,w}; }
inline vk::TgsVector pack(PxQuat q) { return {q.x,q.y,q.z,q.w}; }
inline unsigned meshIndex(unsigned i) { return i<gridQueries ? i%3 : 3; }
inline vk::MeshQuery query(unsigned i,bool spheres)
{
    const unsigned index=meshIndex(i);
    const unsigned variant=(i/3)%8;
    const PxQuat meshQ=variant&1 ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity);
    const PxVec3 meshPos=variant&1 ? PxVec3(3.25f,6.75f,-1.5f) : PxVec3(0);
    const PxVec3 scale=variant&2 ? PxVec3(variant&4 ? -1.35f : 1.35f,0.85f,0.75f) : PxVec3(1);
    const PxQuat scaleQ=variant&2 ? PxQuat(0,0.28f,0,0.96f) : PxQuat(PxIdentity);
    const PxMeshScale transform(scale,scaleQ);
    const float x=(float((i*37)%211)/211.f-0.5f)*(sizes[index]+2);
    const float z=(float((i*103)%197)/197.f-0.5f)*(sizes[index]+2);
    const float y=i%11==0 ? -0.35f : i%7==0 ? 1.4f : 0.287f;
    const PxVec3 center=spheres && i==24 ? PxVec3(0) : i<3 ? PxVec3(0,0.5f,0) : meshPos+meshQ.rotate(transform.transform(PxVec3(x,y,z)));
    const float radius=i<3 ? 80.f : 0.33f+float(i%9)*0.071f;
    PxVec3 ext(radius);
    if(!spheres && (i/24)%3==1) ext.x+=0.75f;
    if(!spheres && (i/24)%3==2) ext.z+=0.375f;
    vk::MeshQuery q={};
    q.minimum=pack(center-ext,0.0125f);
    q.maximum=pack(center+ext,0.02f);
    q.shapePos=pack(center,radius);
    q.shapeRotation=pack(spheres && (variant&4) ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity));
    q.meshPos=pack(meshPos);
    q.meshRotation=pack(meshQ);
    q.scale=pack(scale);
    q.scaleRotation=pack(scaleQ);
    // On the horizontal mesh put the center exactly on, immediately
    // inside and immediately outside the inflated radius. The face test
    // must exclude equality even when the broad bounds still touch.
    if(spheres && (i==48 || i==72 || i==96)) {
        const float height=i==48 ? 0.5f : std::nextafter(0.5f,i==72 ? 0.f : 1.f);
        const PxVec3 c(-0.125f,height,-0.125f);
        q.minimum=pack(c-PxVec3(0.46875f),0.015625f);
        q.maximum=pack(c+PxVec3(0.46875f),0.015625f);
        q.shapePos=pack(c,0.46875f);
    }
    if(index==3) {
        const float r=layers[i-gridQueries]*spacing;
        q.minimum=pack(PxVec3(-r),spacing*0.25f);
        q.maximum=pack(PxVec3(r),spacing*0.25f);
        q.shapePos=pack(PxVec3(0),r);
        q.meshPos=pack(PxVec3(0));
        q.scale=pack(PxVec3(1));
        q.meshRotation=q.shapeRotation=q.scaleRotation=pack(PxQuat(PxIdentity));
    }
    q.sphereMaterial=i%materialCount;
    q.meshMaterial=(i/materialCount)%materialCount;
    q.flip=i%2;
    q.initialState=((i%3)<<16)|((i%5)<<8)|((i%2)<<20);
    q.manager=i;
    q.meshShape=2*i+1;
    return q;
}
constexpr unsigned fieldRows=73,fieldCols=65;
constexpr unsigned fieldInterior=1065,fieldQueries=fieldInterior+8+128;
inline PxHeightField* cookField()
{
    std::vector<PxHeightFieldSample> samples(fieldRows*fieldCols);
    for(unsigned r=0;r<fieldRows;r++) for(unsigned c=0;c<fieldCols;c++) {
        auto& s=samples[r*fieldCols+c];
        s.height=PxI16(int((17*r+31*c+5*r*c)%41)-20);
        s.materialIndex0=PxU8((r+7*c)%11 ? r%5 : 127);
        s.materialIndex1=PxU8((r+3*c)%13 ? c%5 : 127);
        if((r+c)%2) s.setTessFlag();
    }
    PxHeightFieldDesc desc;
    desc.nbRows=fieldRows;
    desc.nbColumns=fieldCols;
    desc.samples.stride=sizeof(samples[0]);
    desc.samples.data=samples.data();
    return PxCreateHeightField(desc);
}
inline vk::MeshQuery fieldQuery(unsigned i)
{
    vk::MeshQuery q={};
    const PxVec3 scale(i%3 ? 0.25f : 0.375f,1.f/64.f,i%5 ? 0.3125f : 0.4375f);
    const PxVec3 origin(-4,5,-7);
    const PxQuat rotation=i>=fieldInterior+8 ? PxQuat(0.6f,0,0,0.8f) :
                          i&1 ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(PxIdentity);
    const float radius=i<3 ? 2.25f : 0.125f+float(i%13)/16.f;
    const float row=12+float((i*223)%1537)/32.f;
    const float col=12+float((i*163)%1281)/32.f;
    const float y=i%7==6 ? 3.f : float(int(i%11)-3)/16.f;
    PxVec3 local(row*scale.x,y,col*scale.z);
    float r=radius;
    if(i>=fieldInterior && i<fieldInterior+8) {
        // Probe all four grid boundaries and the exactly tangent exterior
        // bounds. At maximum sample height the strict distance test cannot
        // create a spurious contact with an out-of-grid neighbor.
        const unsigned side=i-fieldInterior;
        r=0.25f;
        const float extra=side>=4 ? r+3.f/64.f : 0.f;
        local.y=20.f/64.f+r+3.f/64.f;
        if(side%4==0) local.x=-extra;
        if(side%4==1) local.x=float(fieldRows-1)*scale.x+extra;
        if(side%4==2) local.z=-extra;
        if(side%4==3) local.z=float(fieldCols-1)*scale.z+extra;
    }
    const PxVec3 center=origin+rotation.rotate(local);
    q.minimum=pack(center-PxVec3(r),1.f/64.f);
    q.maximum=pack(center+PxVec3(r),1.f/32.f);
    q.shapePos=pack(center,r);
    q.shapeRotation=pack(PxQuat(PxIdentity));
    q.meshPos=pack(origin);
    q.meshRotation=pack(rotation);
    q.scale=pack(scale);
    q.scaleRotation=pack(PxQuat(PxIdentity));
    q.sphereMaterial=i%materialCount;
    q.meshMaterial=(i/materialCount)%materialCount;
    q.initialState=((i%3)<<16)|((i%5)<<8)|((i%2)<<20);
    q.manager=i;
    q.meshShape=2*i+1;
    return q;
}
inline vk::MeshQuery capsuleQuery(unsigned i,bool field)
{
    auto q=field ? fieldQuery(i) : query(i,true);
    const float half=0.125f*(1+i%7);
    // Parallel layers produce up to 258 contacts in a single patch.
    const PxQuat rotation=!field && i>=gridQueries ? PxQuat(PxIdentity) : i%4==1 ? PxQuat(0.5f,0.5f,0.5f,0.5f) :
                          i%4==2 ? PxQuat(0,0.6f,0,0.8f) : PxQuat(PxIdentity);
    const PxVec3 center(q.shapePos.x,q.shapePos.y,q.shapePos.z);
    if(!field && i<3) q.shapePos.w=2.25f;
    const PxVec3 ext=rotation.getBasisVector0().abs()*half+PxVec3(q.shapePos.w);
    q.minimum=pack(center-ext,q.minimum.w);
    q.maximum=pack(center+ext,q.maximum.w);
    q.meshPos.w=half;
    q.shapeRotation=pack(rotation);
    return q;
}
inline vk::MeshQuery boxQuery(unsigned i,bool field)
{
    auto q=field ? fieldQuery(i) : query(i,true);
    const bool layer=!field && i>=gridQueries;
    const float y=layer ? q.shapePos.w : !field && i<3 ? 1.25f : q.shapePos.w;
    const PxVec3 scale(0.25f+(i%4)*0.125f,y,0.25f+(i%5)*0.0625f);
    const PxQuat r=layer || i%3==0 ? PxQuat(PxIdentity) :
                   i%3==1 ? PxQuat(0.5f,0.5f,0.5f,0.5f) : PxQuat(0,0.6f,0,0.8f);
    const PxVec3 c(q.shapePos.x,q.shapePos.y,q.shapePos.z);
    const PxVec3 ext=r.getBasisVector0().abs()*scale.x+r.getBasisVector1().abs()*scale.y+r.getBasisVector2().abs()*scale.z;
    q.minimum=pack(c-ext,q.minimum.w);
    q.maximum=pack(c+ext,q.maximum.w);
    q.shapePos.w=PxMin(0.05f,0.25f*scale.minElement());
    q.hull=PX_MAX_U32;
    q.polyScale[0]=scale.x; q.polyScale[1]=scale.y; q.polyScale[2]=scale.z;
    q.shapeRotation=pack(r);
    q.polyRotation.w=1;
    return q;
}
// Seventeen side faces force vertex and edge projections across tiles.
// Offset the prism to distinguish the local origin from the center of mass.
inline Gu::ConvexMesh* cookPrism()
{
    PxVec3 vertices[34];
    for(unsigned i=0;i<17;i++) {
        const float a=PxTwoPi*i/17;
        vertices[i]=PxVec3(PxCos(a)+0.125f,-1.f,PxSin(a)-0.25f);
        vertices[i+17]=vertices[i]+PxVec3(0,2,0);
    }
    PxCookingParams params{PxTolerancesScale()};
    params.buildGPUData=true;
    PxConvexMeshDesc desc;
    desc.points.count=34;
    desc.points.data=vertices;
    desc.points.stride=sizeof(PxVec3);
    desc.flags=PxConvexFlag::eCOMPUTE_CONVEX;
    return static_cast<Gu::ConvexMesh*>(PxCreateConvexMesh(params,desc));
}
inline vk::MeshQuery prismQuery(unsigned i,bool field,Gu::ConvexMesh& hull)
{
    auto q=boxQuery(i,field);
    const PxMeshScale scale(PxVec3(q.polyScale[0],q.polyScale[1],q.polyScale[2]),
                            i%2 ? PxQuat(0,0.28f,0,0.96f) : PxQuat(PxIdentity));
    const auto& r=q.shapeRotation;
    const PxTransform pose(PxVec3(q.shapePos.x,q.shapePos.y,q.shapePos.z),PxQuat(r.x,r.y,r.z,r.w));
    PxBounds3 bounds;
    Gu::computeBounds(bounds,PxConvexMeshGeometry(&hull,scale),pose,0.f,1.f);
    q.minimum=pack(bounds.minimum,q.minimum.w);
    q.maximum=pack(bounds.maximum,q.maximum.w);
    const auto& h=hull.getHull();
    const auto c=scale.transform(h.mCenterOfMass);
    q.localCenter[0]=c.x; q.localCenter[1]=c.y; q.localCenter[2]=c.z;
    q.polyRotation=pack(scale.rotation);
    q.shapePos.w=PxMin(0.05f,0.25f*h.mInternal.mInternalExtents.multiply(scale.scale).minElement());
    return q;
}
constexpr unsigned historyFrames=9;
// CUDA keeps a stable manager array. Vulkan also permutes the dispatch
// order between frames to exercise explicit source slots.
inline unsigned dispatchSlot(unsigned i,unsigned frame)
{
    return (i+frame*197)%queryCount(true);
}
inline vk::MeshQuery movingSphere(unsigned i,unsigned frame)
{
    auto q=query(i,true);
    if(!frame) return q;
    q.cacheSlot=dispatchSlot(i,frame-1)+1;
    const float radius=q.shapePos.w;
    PxVec3 shift(0.f);
    if(frame>=2 && frame<=4)
        shift=PxVec3((frame-1)*0.008f,0.006f,-0.004f)*radius;
    if(frame==5 || frame==6) {
        // Dot is signed in invalidateManifold. In particular, negating
        // the quaternion also requests a rebuild.
        if(i%3==0) {
            const float w=frame==5 ? 0.9998f : std::nextafter(0.9998f,0.f);
            q.shapeRotation=pack(PxQuat(std::sqrt(1-w*w),0,0,w));
        } else if(i%3==1) q.shapeRotation=pack(PxQuat(0,0,0,-1));
    }
    if(frame==7 && i%4==0) shift=PxVec3(0,3*radius,0);
    if(frame>=8) shift=PxVec3((frame==8 ? -0.019f : 0.019f)*radius);
    if(i<2 && frame<=6) shift=PxVec3(0);
    // Recreate manager 24 after separation. A recycled ID must not use the
    // old anchor even if it happens to be near the new sphere.
    if(i==24 && frame==8) q.cacheSlot=0;
    if(i==24) {
        // Identity transforms at the origin isolate the translation limit.
        const float threshold=radius*0.02f;
        if(frame==2) shift=PxVec3(threshold,0,0);
        if(frame==3) shift=PxVec3(std::nextafter(threshold,1.f),0,0);
    }
    const PxVec3 c=PxVec3(q.shapePos.x,q.shapePos.y,q.shapePos.z)+shift;
    q.shapePos=pack(c,radius);
    q.minimum=pack(c-PxVec3(radius),q.minimum.w);
    q.maximum=pack(c+PxVec3(radius),q.maximum.w);
    return q;
}
} }
