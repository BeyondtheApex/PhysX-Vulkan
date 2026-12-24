// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "Material.slangh"

struct Params
{
    uint stage,width,managers,directions;
    uint materials,maxPatches,maxHits,groups;
    uint patches,points,patchBase,pointBase,normalBase,fields;
};
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint4> reduced;
[[vk::binding(1,0)]] StructuredBuffer<uint4> frames;
// Material records during allocation, SdfHit records during emission.
[[vk::binding(2,0)]] StructuredBuffer<uint4> inputData;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> report;

uint location(uint i) { return 4+8*i; }
uint material(uint i) { return 4+8*pc.managers+8*i; }
uint groupBase(uint i) { return 4+16*pc.managers+4*i; }
void store4(uint dst,uint4 v)
{
    report[dst]=v.x;
    report[dst+1]=v.y;
    report[dst+2]=v.z;
    report[dst+3]=v.w;
}
uint4 load4(uint src)
{
    return uint4(report[src],report[src+1],report[src+2],report[src+3]);
}

groupshared uint2 partial[128];
uint2 rank(uint lane,uint2 value,out uint2 total)
{
    partial[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2)
    {
        uint j=(lane+1)*step*2-1;
        if(j<128) partial[j]+=partial[j-step];
        GroupMemoryBarrierWithGroupSync();
    }
    total=partial[127];
    GroupMemoryBarrierWithGroupSync();
    if(lane==0) partial[127]=0;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=64;step>0;step/=2)
    {
        uint j=(lane+1)*step*2-1;
        if(j<128)
        {
            uint2 left=partial[j-step];
            partial[j-step]=partial[j];
            partial[j]+=left;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint2 result=partial[lane];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

bool validMaterial(uint index)
{
    if(index>=pc.materials || index>65535) return false;
    uint4 f=inputData[2*index+1];
    return f.x<=255 && all(f.yzw<=3) && all(isfinite(asfloat(inputData[2*index])));
}

uint2 prepareManager(uint i)
{
    uint4 m,info;
    if(i>=pc.fields)
    {
        uint addr=82*(i-pc.fields);
        m=reduced[addr];
        info=reduced[addr+1];
        if(m.x!=0 || m.y>16 || m.z<m.y || m.z>4*m.y)
        {
            InterlockedOr(report[0],32768u);
            return 0;
        }
    }
    else
    {
        m=reduced[1+2*i];
        info=reduced[2+2*i];
        uint frame=7*pc.directions+4*i;
        if(m.w!=0 || m.y>128 || m.z<m.y || m.z>6*m.y || m.x>pc.maxPatches || m.y>pc.maxPatches-m.x ||
           any(frames[frame+2]!=info) || frames[frame+1].w>1)
        {
            InterlockedOr(report[0],2048u);
            return 0;
        }
    }
    if(!validMaterial(info.y) || !validMaterial(info.z))
    {
        InterlockedOr(report[0],4096u);
        return 0;
    }
    uint a=2*info.y,b=2*info.z,flags;
    float4 coeff=combineMaterials(asfloat(inputData[a]),asfloat(inputData[b]),inputData[a+1],inputData[b+1],flags);
    if(!all(isfinite(coeff))) InterlockedOr(report[0],4096u);
    store4(material(i),asuint(coeff));
    store4(material(i)+4,uint4(flags,info.y,info.z,0));

    uint prev=(info.w>>8)&255,old=(info.w>>16)&255;
    bool hasTouch=m.y!=0;
    uint next=(old&~3u)|(hasTouch ? 2u : 1u);
    uint changed=uint(((old&2)!=0)!=hasTouch || (old&3)==0);
    store4(location(i)+4,uint4((prev<<24)|(next<<16)|(m.y<<8),changed,uint(prev!=m.y),info.x));
    return m.yz;
}

void allocateGroup(uint group,uint lane)
{
    if(group>=pc.groups) return;
    uint i=group*128+lane;
    uint2 counts=0,total;
    if(i<pc.fields && reduced[0].x==0 && reduced[0].w==pc.fields)
        counts=prepareManager(i);
    if(i>=pc.fields && i<pc.managers)
        counts=load4(location(i)).zw;
    uint2 offset=rank(lane,counts,total);
    if(i<pc.managers) store4(location(i),uint4(offset,counts));
    if(lane==0) store4(groupBase(group),uint4(total,0,0));
}

void scanGroups(uint lane)
{
    uint2 carry=0;
    for(uint first=0;first<pc.groups;first+=128)
    {
        uint i=first+lane;
        uint2 counts=0,total;
        if(i<pc.groups) counts=load4(groupBase(i)).xy;
        uint2 offset=rank(lane,counts,total);
        if(i<pc.groups) store4(groupBase(i),uint4(carry+offset,counts));
        carry+=total;
    }
    if(lane==0)
    {
        uint4 header=pc.fields!=0 ? reduced[0] : 0;
        uint error=report[0]|header.x;
        uint2 fields=carry;
        if(pc.managers!=pc.fields)
            fields=load4(location(pc.fields)).xy+load4(groupBase(pc.fields/128)).xy;
        if(error==0 && (header.w!=pc.fields || any(header.yz!=fields))) error=2048;
        if(error==0)
        {
            if(carry.x>pc.patches) error|=8192;
            if(carry.y>pc.points) error|=16384;
        }
        store4(0,uint4(error,error==0 ? pc.managers : 0,carry));
    }
}

groupshared uint2 globalBase;
void writeManager(uint i,uint lane)
{
    if(i>=pc.managers || report[1]==0) return;
    bool core=i>=pc.fields;
    uint address=core ? 82*(i-pc.fields) : 1+2*i;
    uint4 m=reduced[address];
    if(lane==0) globalBase=load4(location(i)).xy+load4(groupBase(i/128)).xy;
    // Broadcast the offsets via the shared scan barrier. Only lane zero
    // accesses the location fields being updated.
    uint src=core ? address+2+5*lane : 1+2*pc.fields+3*(m.x+lane);
    uint n=0;
    if(lane<m.y) n=core ? reduced[src].w : reduced[src+2].z;
    uint2 sum;
    uint start=rank(lane,uint2(n,0),sum).x;
    uint2 base=globalBase;
    if(lane==0)
    {
        report[location(i)]=base.x;
        report[location(i)+1]=base.y;
    }
    if(lane>=m.y) return;
    if(n==0 || n>(core ? 4 : 6) || sum.x!=m.z || start>m.z || n>m.z-start)
    {
        InterlockedOr(report[0],32768u);
        return;
    }
    uint f=7*pc.directions+4*i;
    float4 q=0;
    float3 p=0;
    uint2 dirs=0;
    bool edited=false;
    float3 normal=asfloat(reduced[src].xyz);
    if(!core)
    {
        q=asfloat(frames[f]);
        p=asfloat(frames[f+1].xyz);
        dirs=frames[f+3].xy;
        edited=pc.normalBase!=0 && (frames[5*dirs.x+4].x&4)!=0;
        if(!edited) normal=rotate(q,normal);
        if(frames[f+1].w==0) normal=-normal;
    }
    if(!all(isfinite(normal))) InterlockedOr(report[0],32768u);
    uint4 coeff=load4(material(i)),mat=load4(material(i)+4);
    uint patch=pc.patchBase+16*(base.x+lane);
    store4(patch,uint4(0x3f800000u));
    store4(patch+4,uint4(asuint(normal),coeff.z));
    store4(patch+8,uint4(coeff.yxw,start|(n<<16)|(mat.x<<24)));
    // No face-index stream for mesh/mesh. Preserve original shape order.
    store4(patch+12,uint4(mat.y<<16,mat.z,0,0));
    for(uint j=0;j<n;++j)
    {
        if(core)
        {
            uint4 point=reduced[src+1+j];
            if(!all(isfinite(asfloat(point)))) InterlockedOr(report[0],32768u);
            store4(pc.pointBase+4*(base.y+start+j),point);
            continue;
        }
        uint index=reduced[src+1+j/4][j%4];
        if(index>=pc.maxHits) { InterlockedOr(report[0],32768u); continue; }
        uint hit=3*index;
        float4 v=asfloat(inputData[hit+1]);
        float3 world=edited ? v.xyz : rotate(q,v.xyz)+p;
        if(inputData[hit].w-dirs.x>=dirs.y || (inputData[hit+2].w&2)==0 ||
           !all(isfinite(world)) || !isfinite(v.w))
        {
            InterlockedOr(report[0],32768u);
            continue;
        }
        uint offset=4*(base.y+start+j);
        store4(pc.pointBase+offset,asuint(float4(world,v.w)));
        if(edited)
        {
            float3 axis=asfloat(inputData[hit+2].xyz);
            if(frames[f+1].w==0) axis=-axis;
            if(!all(isfinite(axis))) InterlockedOr(report[0],32768u);
            store4(pc.normalBase+offset,uint4(asuint(axis),0));
        }
    }
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint i=group.x+pc.width*group.y;
    if(pc.stage==0) allocateGroup(i,lane);
    else if(pc.stage==1) scanGroups(lane);
    else if(pc.stage==2) writeManager(i,lane);
    else if(pc.stage==4)
    {
        uint k=pc.fields+128*i+lane;
        if(k<pc.managers)
        {
            uint2 count=prepareManager(k);
            store4(location(k),uint4(0,0,count));
        }
    }
    else if(pc.stage==5) writeManager(i+pc.fields,lane);
    else if(lane==0 && report[0]!=0) report[1]=0;
}
