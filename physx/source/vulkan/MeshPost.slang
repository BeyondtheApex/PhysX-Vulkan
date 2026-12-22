// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "MeshShared.slangh"
#include "HeightField.slangh"

// Search only the immutable keys from the contact generation pass. In
// particular an edge can suppress a vertex even if a face suppresses that
// edge concurrently. The traversal order within a bucket is irrelevant.
bool hasContact(uint4 range,uint triangle,bool includeEdges)
{
    uint link=scratch[bucket(range,triangle&0x3fffffffu)].x;
    while(link!=0) {
        uint2 entry=scratch[p.level+link-1].yz;
        if(entry.y==(triangle|0x80000000u) ||
           (includeEdges && entry.y==(triangle|0xc0000000u))) return true;
        link=entry.x;
    }
    return false;
}
bool covered(Query q,uint4 range,uint triangle,uint feature)
{
    uint4 h=geometry[q.base];
    if(h.x==fieldTag) {
        if(feature>=4) {
            uint3 adj=fieldNeighbors(q.base,h.yz,triangle);
            uint neighbor=feature==4 ? adj.x : feature==5 ? adj.z : adj.y;
            if(neighbor==noNeighbor) return true;
            return hasContact(range,neighbor,false);
        }
        // A grid vertex belongs to at most four cells. Only an incident
        // face contact can suppress a deferred heightfield vertex.
        uint v=fieldIndices(q.base,h.z,triangle)[feature-1];
        uint2 coord=uint2(v/h.z,v%h.z);
        uint2 first=max(coord,uint2(1))-1,last=min(coord,h.yz-2);
        for(uint r=first.x;r<=last.x;r++) {
            for(uint c=first.y;c<=last.y;c++) {
                for(uint j=0;j<2;j++) {
                    uint tri=2*(r*h.z+c)+j;
                    if(any(fieldIndices(q.base,h.z,tri)==v) && hasContact(range,tri,false)) return true;
                }
            }
        }
        return false;
    }
    uint verts=q.base+h.w,faces=verts+h.y;
    uint3 indices=geometry[faces+3*triangle].xyz;
    uint3 adj=geometry[faces+3*triangle+1].xyz;
    if(q.scale.x*q.scale.y*q.scale.z<0) {
        indices=indices.xzy;
        adj=adj.zyx;
    }
    if(feature>=4) {
        uint edge=feature==4 ? adj.x : (feature==5 ? adj.z : adj.y);
        return edge!=0xffffffffu && hasContact(range,edge,false);
    }
    uint2 edges=feature==1 ? adj.xz : (feature==2 ? adj.xy : adj.yz);
    if(all(edges==0xffffffffu)) return false;
    uint vertex=indices[feature-1];
    uint begin=geometry[verts+vertex].w;
    uint end=vertex+1==h.y ? 3*h.z : geometry[verts+vertex+1].w;
    uint refs=faces+3*h.z;
    for(uint i=begin;i<end;i++) {
        uint tri=geometry[refs+(i>>2)][i&3];
        if(hasContact(range,tri,true)) return true;
    }
    return false;
}
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint id=128*(group.x+p.rowSize*group.y)+lane;
    if(id>=scratch[0].y) return;
    uint slot=2*(p.capacity+id)+1;
    uint feature=candidates[slot].z>>29;
    if((candidates[slot].x&0x78000000u)==0 || (candidates[slot].x&0x80000000u)==0) return;
    uint query=candidates[2*id+1].w;
    if(feature==0 || covered(queries[query],scratch[2+query],candidates[2*id].y,feature))
        candidates[slot].w=candidates[slot].x&0x00ffffffu; // convexTrimeshPostProcessCore
}
