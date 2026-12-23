// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"
#include "HeightField.slangh"
#include "CapsuleTriangle.slangh"

float3 scaled(Query q,float3 v)
{
    if(all(q.scale.xyz==1)) return v;
    return rotate(inv(q.scaleQ),rotate(q.scaleQ,v)*q.scale.xyz);
}
bool activeEdge(uint edge)
{
    return edge==0xffffffffu || (edge&0x80000000u)==0;
}
// Classify the closest Voronoi feature before testing adjacency. The
// bit encodings follow ConvexTriIntermediateData, with zero for a face.
float3 closestPoint(float3 center,float3 a,float3 b,float3 c,uint3 adj,out uint feature,out bool active)
{
    float3 ab=b-a,ac=c-a,ap=center-a,bp=center-b,cp=center-c;
    float d1=inner(ab,ap),d2=inner(ac,ap);
    if(d1<0 && d2<0) { feature=1; active=activeEdge(adj.x)||activeEdge(adj.z); return a; }
    float d3=inner(ab,bp),d4=inner(ac,bp);
    if(d3>0 && d4<d3) { feature=2; active=activeEdge(adj.x)||activeEdge(adj.y); return b; }
    float d5=inner(ab,cp),d6=inner(ac,cp);
    if(d6>0 && d5<d6) { feature=3; active=activeEdge(adj.y)||activeEdge(adj.z); return c; }

    precise float3 sub=float3(d5*d4,d1*d6,d3*d2);
    float3 area=mad(float3(d3,d5,d1),float3(d6,d2,d4),-sub);
    float sum=(area.x+area.y)+area.z;
    float edgeTol=sum*1e-5;
    if(area.z<0 && d1>=0 && d3<=0) {
        feature=4; active=activeEdge(adj.x)||area.z> -edgeTol;
        return mad(ab,d1/(d1-d3),a);
    }
    if(area.y<0 && d2>=0 && d6<=0) {
        feature=5; active=activeEdge(adj.z)||area.y> -edgeTol;
        return mad(ac,d2/(d2-d6),a);
    }
    if(area.x<0 && d4>=d3 && d5>=d6) {
        feature=6; active=activeEdge(adj.y)||area.x> -edgeTol;
        return mad(c-b,(d4-d3)/((d4-d3)+(d5-d6)),b);
    }
    feature=0; active=true;
    return mad(mad(ab,area.y,ac*area.z),rcp(sum),a);
}
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint id=128*(group.x+p.rowSize*group.y)+lane;
    if(id>=scratch[0].y) return;
    uint triangle=candidates[2*id].y;
    uint4 meta=candidates[2*id+1];
    Query q=queries[meta.w];
    if(q.hull!=0) return;
    uint4 header=geometry[q.base];
    bool field=header.x==fieldTag;
    float3 a,b,c;
    uint3 adj;
    if(field) {
        fieldTriangle(q,header.z,triangle,a,b,c);
        adj=fieldNeighbors(q.base,header.yz,triangle);
    } else {
        uint verts=q.base+header.w;
        uint face=verts+header.y+3*triangle;
        uint3 indices=geometry[face].xyz;
        adj=geometry[face+1].xyz;
        if(q.scale.x*q.scale.y*q.scale.z<0) {
            indices=indices.xzy;
            adj=adj.zyx;
        }
        a=scaled(q,asfloat(geometry[verts+indices.x].xyz));
        b=scaled(q,asfloat(geometry[verts+indices.y].xyz));
        c=scaled(q,asfloat(geometry[verts+indices.z].xyz));
    }
    float3 center=rotate(inv(q.meshQ),q.shapePos.xyz-q.meshPos.xyz);
    float3 n=cross3(b-a,c-a);
    n*=rsqrt(inner(n,n));
    float3 normal=0;
    float depth=3.402823466e+38;
    uint index=meta.x&0x07ffffffu,key=triangle,mask=0;
    if(q.meshPos.w>0) {
        capsuleTriangle(q,id,triangle,header.z,field,adj,a,b,c,n,center,normal,depth,index,key,mask);
    } else if(field ? inner(center-a,n)>=0 : inner(center,n)>=inner(a,n)) {
        bool active;
        uint feature;
        float3 delta=center-closestPoint(center,a,b,c,adj,feature,active);
        float dist2=inner(delta,delta);
        float limit=q.shapePos.w+(q.lo.w+q.hi.w);
        if(field && active && dist2<limit*limit && feature>=4) {
            uint neighbor=feature==4 ? adj.x : feature==5 ? adj.z : adj.y;
            if(neighbor!=noNeighbor) {
                float3 v0,v1,v2;
                fieldTriangle(q,header.z,neighbor,v0,v1,v2);
                float3 side=cross3(v1-v0,v2-v0);
                float3 opposite=feature==4 ? c : feature==5 ? b : a;
                active=inner(side*rsqrt(inner(side,side)),opposite-v0)<0;
            }
        }
        if(active && dist2<limit*limit) {
            depth=sqrt(dist2);
            float3 local=feature==0 ? n : (dist2>0 ? delta*rsqrt(dist2) : float3(0));
            index|=1u<<27;
            if(inner(local,n)<=0.996) {
                index|=0x80000000u;
                mask=feature<<29;
                if(feature>=4 && !field) key|=0xc0000000u;
            } else key|=0x80000000u;
            normal=rotate(inv(q.shapeQ),rotate(q.meshQ,-local));
        }
    }
    uint outId=2*(p.capacity+id);
    candidates[outId]=asuint(float4(normal,depth));
    candidates[outId+1]=uint4(index,key,mask,index);
    if((key&0x80000000u)!=0) {
        uint head=bucket(scratch[2+meta.w],triangle);
        uint prev;
        InterlockedExchange(scratch[head].x,id+1,prev);
        scratch[p.level+id].y=prev;
        scratch[p.level+id].z=key;
    }
}
