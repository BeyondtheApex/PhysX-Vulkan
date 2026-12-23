// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "RigidInertia.slangh"
struct Params {
    uint capacity,count,indexOffset,dataOffset;
    uint flagsBase,historyBase,field,write;
    uint rowSize,commit,stagedBase;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> tracking;

float3 load3(uint k) { return asfloat(uint3(data[k],data[k+1],data[k+2])); }
void store3(uint k,float3 v)
{
    data[k]=asuint(v.x); data[k+1]=asuint(v.y); data[k+2]=asuint(v.z);
}
void storeHistory(uint k,float4 v)
{
    tracking[k]=asuint(v.x); tracking[k+1]=asuint(v.y);
    tracking[k+2]=asuint(v.z); tracking[k+3]=asuint(v.w);
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.y*p.rowSize+tid.x;
    if(i>=p.count) return;
    uint node=indices[p.indexOffset+i];
    bool commit=p.commit!=0;
    bool owner=false;
    if(!commit)
    {
        if(node>=p.capacity) { InterlockedOr(tracking[0],1u<<24); return; }
        if((tracking[p.flagsBase+node]&1)==0) { InterlockedOr(tracking[0],1u<<24); return; }
        if(p.write!=0)
        {
            uint bit=1u<<(node&31),old;
            InterlockedOr(tracking[1+(node>>5)],bit,old);
            owner=(old&bit)==0;
            if(!owner) InterlockedOr(tracking[0],1u<<25);
        }
    }
    else if(tracking[0]!=0) return;

    uint b=node*14,k=p.dataOffset+i*(p.field==0 ? 7 : 3);
    float4 q=float4(0,0,0,1);
    precise float3 v;
    if(p.field==0)
    {
        float4 localQ=asfloat(scene[b+9]);
        float3 localP=asfloat(scene[b+10].xyz);
        if(p.write!=0)
        {
            float4 actor=float4(load3(k),asfloat(data[k+3]));
            if(!commit && !(abs(length(actor)-1.0)<0.001)) InterlockedOr(tracking[0],1u<<26);
            q=product(actor,localQ);
            v=rotate(actor,localP)+load3(k+4);
            if(owner && p.stagedBase!=0)
            {
                uint offset=p.stagedBase+node*8;
                storeHistory(offset,q);
                storeHistory(offset+4,float4(v,0));
            }
        }
        else
        {
            float4 world=asfloat(scene[b+7]);
            q=product(world,float4(-localQ.xyz,localQ.w));
            v=rotate(world,rotateInv(localQ,-localP))+asfloat(scene[b+8].xyz);
        }
    }
    else if(p.write==0)
    {
        uint src=p.field<=2 ? b+p.field-1 : p.capacity*14+node*3+p.field-2;
        v=asfloat(scene[src].xyz);
    }
    else
    {
        v=load3(k);
        if(p.field==3) v*=asfloat(scene[b].w);
        if(p.field==4)
        {
            Tensor t=inertia(asfloat(scene[b+7]),asfloat(scene[b+3].xyz));
            v=transform(t.x,t.y,t.z,v);
        }
    }
    // A separate dispatch commits only after all workgroups have validated
    // their nodes and results, including overflow in force/torque conversion.
    if(!commit)
    {
        if(!all(isfinite(q)) || !all(isfinite(v))) InterlockedOr(tracking[0],1u<<26);
        return;
    }
    if(p.write==0)
    {
        if(p.field==0) { store3(k,q.xyz); data[k+3]=asuint(q.w); k+=4; }
        store3(k,v);
        return;
    }
    if(p.field==0)
    {
        scene[b+7]=asuint(q);
        scene[b+8]=asuint(float4(v,0));
    }
    else if(p.field<=2)
    {
        uint dst=b+p.field-1;
        uint4 value=uint4(asuint(v),scene[dst].w);
        scene[dst]=value;
        if(p.historyBase!=0) storeHistory(p.historyBase+node*8+(p.field-1)*4,asfloat(value));
    }
    else scene[b+9+p.field]=asuint(float4(v,0));
    tracking[p.flagsBase+node]|=2u<<p.field;
}
