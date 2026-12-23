// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFCases.h"
#include "mesh/GuBV32.h"
#include "geometry/PxMeshScale.h"

namespace regression { namespace sdf {
struct PatchReference
{
    PxVec4 normal,points[6];
    unsigned count;
};
static_assert(sizeof(PatchReference)==116,"SDF patch reference ABI");
struct MeshCases
{
    static constexpr unsigned slots=4,objects=5,managers=9;
    struct Instance
    {
        PxTransform pose;
        PxMeshScale scale;
        float margin;
        unsigned id,material;
    };
    struct Manager { unsigned x,y,id,seed; };
    Manager links[managers]={{4,0,17,11},{0,4,3,77},{1,4,49,65},{2,1,31,1},{1,2,25,2},
                             {0,3,68,101},{3,0,13,0},{0,2,100,31},{2,0,63,4}};
    Gu::TriangleMesh* mesh[objects]={};
    Instance shapes[objects];
    ~MeshCases() { for(auto* m:mesh) if(m) m->release(); }
    bool cook()
    {
        auto& callback=*PxGetStandaloneInsertionCallback();
        for(unsigned i=0;i<3;++i)
            mesh[i]=static_cast<Gu::TriangleMesh*>(scenesdf::cook(i,i!=0,callback));
        PxCookingParams params{PxTolerancesScale()};
        params.buildGPUData=true;
        PxTriangleMeshDesc desc;
        PxSDFDesc sdf;
        sdf.spacing=0.08f;
        sdf.subgridSize=4;
        sdf.bitsPerSubgridPixel=PxSdfBitsPerSubgridPixel::e32_BIT_PER_PIXEL;
        const PxVec3 pyramid[]={{-1,-1,-0.6f},{1,-1,-0.6f},{1,1,-0.6f},{-1,1,-0.6f},{0,0,0.9f}};
        const unsigned indices[]={0,2,1,0,3,2,0,1,4,1,2,4,2,3,4,3,0,4};
        desc.points.count=5;
        desc.points.stride=sizeof(PxVec3);
        desc.points.data=pyramid;
        desc.triangles.count=6;
        desc.triangles.stride=3*sizeof(unsigned);
        desc.triangles.data=indices;
        desc.sdfDesc=&sdf;
        mesh[3]=static_cast<Gu::TriangleMesh*>(PxCreateTriangleMesh(params,desc,callback));
        PxVec3 grid[81];
        unsigned triangles[384];
        for(unsigned i=0;i<81;++i)
            grid[i]=PxVec3(0.73f*(float(i%9)-4),0.61f*(float(i/9)-4),float(i%7)*0.00625f);
        for(unsigned i=0;i<64;++i)
        {
            const unsigned v=i+i/8;
            unsigned* t=triangles+6*i;
            t[0]=v; t[1]=v+1; t[2]=v+10; t[3]=v; t[4]=v+10; t[5]=v+9;
        }
        params.meshPreprocessParams|=PxMeshPreprocessingFlag::eFORCE_32BIT_INDICES;
        desc.points.data=grid;
        desc.points.count=81;
        desc.triangles.data=triangles;
        desc.triangles.count=128;
        desc.sdfDesc=nullptr;
        mesh[4]=static_cast<Gu::TriangleMesh*>(PxCreateTriangleMesh(params,desc,callback));
        for(unsigned i=0;i<objects;++i)
            if(!mesh[i] || !mesh[i]->mGRB_triIndices || !mesh[i]->mGRB_faceRemap ||
               bool(mesh[i]->getSDF())!=(i<slots)) return false;
        mesh[2]->setPreferSDFProjection(false);
        return mesh[0]->has16BitIndices() && !mesh[4]->has16BitIndices();
    }
    struct Probe
    {
        Instance a,b;
        unsigned x,y;
    };
    static constexpr unsigned mixed=128*129+19,separated=131;
    PxBounds3 rootBounds(unsigned i) const
    {
        const auto& node=mesh[i]->mGRB_BV32Tree->mPackedNodes[0];
        PxBounds3 bounds=PxBounds3::empty();
        for(unsigned j=0;j<node.mNbNodes;++j)
        {
            bounds.include(node.mMin[j].getXYZ());
            bounds.include(node.mMax[j].getXYZ());
        }
        return bounds;
    }
    std::vector<Probe> probes(bool empty) const
    {
        std::vector<Probe> result(empty ? separated : mixed);
        const auto box=rootBounds(0);
        unsigned state=532481;
        auto rnd=[&]() { state=1664525u*state+1013904223u; return float(state>>8)/8388608.f-1; };
        for(unsigned i=0;i<result.size();++i)
        {
            unsigned x=i%4,y=(i/4)%4;
            Instance a=shapes[x],b=shapes[y];
            const float u=rnd(),v=rnd(),w=rnd();
            a.pose.q=PxQuat(2.1f*u,PxVec3(v,w,0.4f).getNormalized());
            b.pose.q=PxQuat(2.7f*w,PxVec3(0.25f,u,v).getNormalized());
            a.scale.scale=PxVec3(1+u*0.74f,1+v*0.6f,1+w*0.63f);
            b.scale.scale=PxVec3(1-v*0.55f,1-u*0.74f,1-w*0.87f);
            a.pose.p=PxVec3(u*2.6f,w*2.f,v*2.25f);
            if(i<32)
            {
                // Coincident centers, then one-ulp steps across the margin
                // on the actual cooked BV32 box (including its inflation).
                x=y=0;
                a.pose=PxTransform(PxIdentity);
                b.pose=PxTransform(PxIdentity);
                a.scale=b.scale=PxMeshScale();
                a.margin=b.margin=0.015625f;
                if(i>0) a.pose.p.x=(box.maximum.x-box.minimum.x)+0.03125f+(float(i)-16)*0x1p-22f;
            }
            if(i%128>=120 || empty)
            {
                x=4;
                a.pose.p.x+=12.f;
            }
            if(i&1) { PxSwap(a,b); PxSwap(x,y); }
            a.id=128+2*i;
            b.id=a.id+1;
            result[i]={a,b,x,y};
        }
        return result;
    }
    void frame(unsigned step)
    {
        const float f=float(step);
        const PxVec3 p[]={{0.213f,-0.175f,0.378f},{-0.817f+0.24f*f,0.113f,0.41f},
                          {0.36f,0.34f,0.68f},{0.521f,-0.019f,1.168f},{0,0,-0.025f}};
        for(unsigned i=0;i<objects;++i)
        {
            const PxVec3 axis=PxVec3(0.2f,float(i+1),-0.81f).getNormalized();
            PxQuat q(0.073f*float(i+1),axis);
            PxMeshScale scale(PxVec3(1.23f,0.91f,1.12f),PxQuat(-0.21f,axis));
            if(i==4) { q=PxQuat(PxIdentity); scale=PxMeshScale(); }
            shapes[i]={PxTransform(p[i],q),scale,0.017f+0.0005f*float(i),17*i+3,7*i+2};
        }
    }
};
} }
