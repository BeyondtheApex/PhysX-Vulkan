// SPDX-License-Identifier: Apache-2.0
// Own one shape pair per invocation, including any new patches produced
// by the callback. Keep the unmodified narrow-phase cache independent.
struct Params { uint jobs,width,stage; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> input;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> packet;
[[vk::binding(2,0)]] StructuredBuffer<uint4> sdfNormals;

uint faceAt(uint word)
{
    return input[word/4][word%4];
}
void putWord(uint word,uint value)
{
    packet[word/4][word%4]=value;
}

void expand(uint id,uint4 a,uint4 b)
{
    packet[2*id+1].w=0;
    // a: first patch, first point, face word or SDF normal vector, output base.
    // b: patch count, point count, flags, pair impulse limit.
    uint total=0;
    for(uint i=0;i<b.x;i++) {
        uint h=input[a.x+4*i+2].w;
        uint n=(h>>16)&255;
        if((h&65535)!=total || n==0 || n>6) return;
        total+=n;
    }
    if(total!=b.y) return;
    bool average=(b.z&256)!=0;
    bool field=(b.z&512)!=0;
    uint count=total;
    if(average) for(uint i=0;i<b.x;i++)
        if(((input[a.x+4*i+2].w>>16)&255)>1) count++;
    uint pts=a.w+4*count;
    uint force=4*(pts+4*count);
    uint cursor=0;
    for(uint i=0;i<b.x;i++) {
        uint k=a.x+4*i,dst=a.w+4*i;
        uint4 normal=input[k+1],mat=input[k+2],meta=input[k+3];
        uint first=mat.w&65535,n=(mat.w>>16)&255;
        uint extra=uint(average && n>1);
        packet[dst]=uint4(0x3f800000u);
        packet[dst+1]=normal;
        packet[dst+2]=uint4(mat.xyz,cursor|((n+extra)<<16)|(mat.w&0xff000000u));
        packet[dst+3]=uint4((meta.x&0xffff0000u)|(b.z&255),meta.y,0,0);
        precise float4 sum=0;
        if(extra!=0) for(uint j=0;j<n;j++) sum+=asfloat(input[a.y+first+j]);
        for(uint j=0;j<n+extra;j++) {
            uint src=first+(j==0 ? 0 : j-extra);
            uint pt=pts+4*cursor;
            packet[pt]=j<extra ? asuint(sum*(1.0/float(n))) : input[a.y+src];
            packet[pt+1]=uint4(0,0,0,b.w);
            // An inserted average inherits the first point's normal.
            if(field) packet[pt+2]=uint4(sdfNormals[a.z+src].xyz,normal.w);
            else packet[pt+2]=normal;
            packet[pt+3]=uint4(mat.w>>24,(meta.x>>16)|(meta.y<<16),mat.y,mat.x);
            putWord(force+cursor,0);
            if(!field && a.z!=0xffffffffu) putWord(force+count+cursor,faceAt(a.z+src));
            cursor++;
        }
    }
    packet[2*id+1].y=count;
    packet[2*id+1].w=1;
}

void rebuild(uint id,uint4 a,uint4 b)
{
    // PxContactSet edits the first patch's flags and mass scales only.
    uint count=b.y,pts=a.w+4*count;
    uint4 scales=packet[a.w];
    uint flags=(packet[a.w+3].x&0xffffu);
    packet[2*id+1].w=0;
    if(any(asfloat(scales)<0) || !all(isfinite(asfloat(scales)))) return;
    uint used=0,cursor=0;
    bool live=false;
    for(uint i=0;i<b.x;i++) {
        uint k=a.x+4*i;
        uint4 mat=input[k+2];
        uint n=(mat.w>>16)&255;
        if((b.z&256)!=0 && n>1) n++;
        if(n>count-cursor) return;
        uint end=cursor+n;
        while(cursor<end) {
            uint first=cursor,src=pts+4*first;
            uint4 normal=packet[src+2],values=packet[src+3];
            float3 axis=asfloat(normal.xyz);
            while(cursor<end) {
                uint at=pts+4*cursor;
                float4 point=asfloat(packet[at]),target=asfloat(packet[at+1]);
                float4 edit=asfloat(packet[at+2]);
                float2 friction=asfloat(packet[at+3].zw);
                if(!all(isfinite(point)) || !all(isfinite(target)) || target.w<0 ||
                   !all(isfinite(edit)) || abs(dot(edit.xyz,edit.xyz)-1)>0.002 ||
                   !all(isfinite(friction)) || any(friction<0)) return;
                if(cursor!=first && (flags&64)!=0 && target.w>0 &&
                   dot(axis,edit.xyz)<0.999) break;
                live=live || target.w>0;
                cursor++;
            }
            // Preserve the first point's material for each regenerated patch.
            uint dst=a.w+4*used++;
            packet[dst]=scales;
            packet[dst+1]=normal;
            packet[dst+2]=uint4(values.wz,mat.z,first|((cursor-first)<<16)|(mat.w&0xff000000u));
            packet[dst+3]=uint4((input[k+3].x&0xffff0000u)|(flags&~64u)|128u,input[k+3].y,0,0);
        }
    }
    if(cursor!=count) return;
    // Store the full regenerated count in PxContactPatch::pad[0].
    if(used>255) packet[a.w+3].y|=used<<16;
    // Compact 64-byte PxModifiableContact into 32-byte PxExtendedContact
    // in place. The SDK force and face region keeps its original address.
    for(uint j=0;j<count;j++) {
        packet[pts+2*j]=packet[pts+4*j];
        packet[pts+2*j+1]=packet[pts+4*j+1];
    }
    packet[2*id+1].x=live ? used : 0;
    packet[2*id+1].w=1;
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+p.width*tid.y;
    if(id>=p.jobs) return;
    uint4 a=packet[2*id],b=packet[2*id+1];
    if(p.stage==0) expand(id,a,b);
    else rebuild(id,a,b);
}
