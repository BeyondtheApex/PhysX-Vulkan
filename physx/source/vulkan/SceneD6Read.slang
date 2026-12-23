// SPDX-License-Identifier: Apache-2.0
struct Params
{
    uint capacity,d6,jobs,inputBase;
    uint reports,count,indices,force;
    uint torque,status,width,stage;
    float invDt;
    uint linked,lanes;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> source;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
// [request status, map status, ownerLo/ownerHi per ID, one-based job per ID]
[[vk::binding(3,0)]] RWStructuredBuffer<uint> packet;
static const uint none=0xffffffffu;
static const uint invalid=1u<<24, badValue=1u<<26, badMap=1u<<27;

uint2 owner(uint id) { return uint2(packet[2+2*id],packet[3+2*id]); }
float3 impulse(uint word)
{
    return asfloat(uint3(source[word],source[word+1],source[word+2]));
}
void store3(uint k,float3 v)
{
    data[k]=asuint(v.x);
    data[k+1]=asuint(v.y);
    data[k+2]=asuint(v.z);
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+p.width*tid.y;
    uint base=2+2*p.capacity;
    if(p.stage==0)
    {
        if(i>=p.d6) return;
        uint k=p.inputBase+i*116;
        uint job=source[k],id=source[k+1];
        uint2 tag=uint2(source[k+2],source[k+3]);
        if(job>=p.jobs || id>=p.capacity || all(tag==0)) { InterlockedOr(packet[1],badMap); return; }
        // A removed joint, rebound actor or reused pool slot cannot
        // acquire an old impulse, even if the same index is live again.
        if(any(owner(id)!=tag)) return;
        uint lane=job;
        if(p.linked!=0) lane=source[16*job+15];
        if(lane>=p.lanes) { InterlockedOr(packet[1],badMap); return; }
        uint prior;
        InterlockedCompareExchange(packet[base+id],0,(lane+1)|(p.linked<<31),prior);
        if(prior!=0) InterlockedOr(packet[1],badMap);
        return;
    }
    if(i>=p.count) return;
    if(p.stage==2)
    {
        uint status=packet[0];
        if(i==0 && p.linked==0 && p.status!=none) data[p.status]=status;
        if(status!=0) return;
    }
    else if(packet[1]!=0) { InterlockedOr(packet[0],badMap); return; }
    uint id=indices[p.indices+i];
    if(id>=p.capacity) { InterlockedOr(packet[0],invalid); return; }
    if(all(owner(id)==0)) { InterlockedOr(packet[0],invalid); return; }
    uint job=packet[base+id];
    if((job>>31)!=p.linked) return;
    job&=0x7fffffffu;
    if(job>p.lanes) { InterlockedOr(packet[0],badMap); return; }
    float3 force=0,torque=0;
    if(job!=0)
    {
        uint row=p.reports+(p.linked!=0?40:8)*(job-1);
        if(p.force!=none) force=impulse(row)*p.invDt;
        if(p.torque!=none) torque=impulse(row+4)*p.invDt;
    }
    if(p.stage==1)
    {
        if(!all(isfinite(force)) || !all(isfinite(torque))) InterlockedOr(packet[0],badValue);
        return;
    }
    if(p.force!=none) store3(p.force+3*i,force);
    if(p.torque!=none) store3(p.torque+3*i,torque);
}
