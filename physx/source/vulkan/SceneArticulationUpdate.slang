// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "RigidInertia.slangh"
struct Params
{
    uint count,capacity,indices,status;
    uint trees,output,input,width;
    uint automatic,stage,operation,destination,results,groups;
    float gx,gy,gz;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> indices;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> packet;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> workspace;

float4 conjQ(float4 q) { return float4(-q.xyz,q.w); }
float4 relativeProduct(float4 a,float4 b)
{
    precise float x=a.x*b.x;
    float w=mad(-a.z,b.z,mad(-a.y,b.y,mad(a.w,b.w,-x)));
    precise float3 v=mad(b.www,a.xyz,a.www*b.xyz);
    v=mad(a.yzx,b.zxy,v);
    v=mad(-b.yzx,a.zxy,v);
    return float4(v,w);
}
float4 normalizedQ(float4 q)
{
    return q*rsqrt(mad(q.w,q.w,inner(q.xyz,q.xyz)));
}

// One workgroup per requested tree. Shift all moments by the root COM
// before the balanced sum so a large world translation does not consume
// the precision of the root-frame result. No float atomics are needed.
groupshared float4 partial[64];
void centerOfMass(uint job,uint lane)
{
    if(job>=p.count || packet[0].x!=0 || packet[0].y!=0) return;
    uint id=indices[p.indices+job];
    uint first=packet[p.trees+id].x,count=packet[p.trees+id].y;
    uint root=p.output+8*first;
    float3 origin=asfloat(packet[root+1].xyz);
    precise float4 sum=0;
    for(uint i=lane;i<count;i+=64)
    {
        uint row=root+8*i;
        float mass=1.0/asfloat(packet[row+6].x);
        float3 delta=asfloat(packet[row+1].xyz)-origin;
        sum+=float4(delta*mass,mass);
    }
    partial[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=32;stride!=0;stride>>=1)
    {
        if(lane<stride) partial[lane]+=partial[lane+stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0)
    {
        float4 total=partial[0];
        float3 shift=total.xyz*(1.0/total.w);
        float3 value=p.operation==5?origin+shift:rotateInv(asfloat(packet[root]),shift);
        if(total.w<=0 || !isfinite(total.w) || !all(isfinite(value))) InterlockedOr(packet[0].z,1u<<26);
        packet[p.results+job]=uint4(asuint(value),0);
    }
}

// Dirty kinematics have consumed the two joint-state rows. Reuse them
// for a reverse-order force reduction, once per distinct tree. Projection
// onto the joint axes is parallel and uses the same columns as J.
void gravityWrenches(uint first,uint count)
{
    for(uint i=first;i<first+count;++i)
    {
        uint dst=p.input+8*i;
        float im=asfloat(packet[p.output+8*i+6].x);
        float mass=im==0?0:1.0/im;
        float3 f=-float3(p.gx,p.gy,p.gz)*mass;
        packet[dst+6]=uint4(asuint(f),0);
        packet[dst+7]=0;
    }
}
void reduceWrenches(uint first,uint count)
{
    for(uint i=first+count-1;i>first;--i)
    {
        uint src=p.input+8*i;
        uint parent=packet[src].x;
        uint dst=p.input+8*parent;
        float3 r=asfloat(packet[p.output+8*i+1].xyz)-asfloat(packet[p.output+8*parent+1].xyz);
        float3 f=asfloat(packet[src+6].xyz);
        precise float3 torque=asfloat(packet[src+7].xyz)+orderedCross(r,f);
        precise float3 moment=asfloat(packet[dst+7].xyz)+torque;
        precise float3 force=asfloat(packet[dst+6].xyz)+f;
        packet[dst+6]=uint4(asuint(force),0);
        packet[dst+7]=uint4(asuint(moment),0);
    }
}
void worldAxis(uint i,uint localDof,out float3 v,out float3 w)
{
    uint src=p.input+8*i;
    uint axis=packet[src+5][localDof];
    float3 basis=0;
    basis[axis%3]=1;
    float3 u=normalize(rotate(asfloat(packet[src+4]),basis));
    float4 q=asfloat(packet[p.output+8*i]);
    w=axis<3?rotate(q,u):float3(0);
    v=rotate(q,axis<3?orderedCross(u,-asfloat(packet[src+3].xyz)):u);
}
#include "SceneArticulationDynamics.slangh"

void prepareDynamics(uint first,uint count)
{
    if(p.operation==2) compositeInertias(first,count);
    if(p.operation==3 || p.operation==4)
    {
        if(p.operation==3) coriolisWrenches(first,count);
        else gravityWrenches(first,count);
        reduceWrenches(first,count);
    }
}

void projectWrenches(uint first,uint count,uint base,uint start,uint lane)
{
    for(uint i=first+lane;i<first+count;i+=64)
    {
        uint src=p.input+8*i;
        float3 f=asfloat(packet[src+6].xyz),torque=asfloat(packet[src+7].xyz);
        if(!all(isfinite(f)) || !all(isfinite(torque))) InterlockedOr(packet[0].z,1u<<26);
        if(i==first)
        {
            if(base!=0)
            {
                for(uint j=0;j<3;++j)
                {
                    workspace[start+j]=asuint(f[j]);
                    workspace[start+3+j]=asuint(torque[j]);
                }
            }
            continue;
        }
        uint4 info=packet[src];
        for(uint k=0;k<info.y;++k)
        {
            float3 v,w;
            worldAxis(i,k,v,w);
            precise float effort=inner(w,torque)+inner(v,f);
            if(!isfinite(effort)) InterlockedOr(packet[0].z,1u<<26);
            workspace[start+base+info.w+k]=asuint(effort);
        }
    }
}

// A lane owns whole columns, including every parent value it consumes.
// This avoids a workgroup barrier per link and works for any tree depth.
// First evaluate in device-private storage. Only publish after the batch
// and all transformed axes passed validation.
void computeColumns(uint job,uint lane)
{
    if(job>=p.count) return;
    uint status=packet[0].x | (packet[0].y!=0?1u<<27:0);
    if(p.stage==2)
    {
        status|=packet[0].z;
        if(job==0 && lane==0 && p.status!=0xffffffffu) data[p.status]=status;
    }
    if(status!=0) return;
    uint id=indices[p.indices+job],first=packet[p.trees+id].x;
    uint count=packet[p.trees+id].y,root=p.output+8*first;
    uint base=packet[root+6].y,cols=base+packet[root+6].z;
    if(p.operation==7)
    {
        if(base!=0) centroidal(job,lane,cols);
        return;
    }
    uint start=p.results*job;
    if(p.stage==2)
    {
        uint entries=p.operation==1?cols*(base+6*(count-1)):p.operation==2?cols*cols:cols;
        for(uint k=lane;k<entries;k+=64) data[p.destination+start+k]=workspace[start+k];
        return;
    }
    if(p.operation==2)
    {
        massMatrix(first,count,base,cols,start,lane);
        return;
    }
    if(p.operation==3 || p.operation==4)
    {
        projectWrenches(first,count,base,start,lane);
        return;
    }
    for(uint col=lane;col<cols;col+=64)
    {
        uint at=start+col;
        for(uint row=0;row<base;++row) workspace[at+row*cols]=asuint(float(col==row));
        for(uint i=first+1;i<first+count;++i)
        {
            uint src=p.input+8*i;
            uint4 joint=packet[src];
            uint offset=base+joint.w;
            uint link=p.output+8*i;
            float3 v=0,w=0;
            if(col>=offset && col-offset<joint.y)
            {
                worldAxis(i,col-offset,v,w);
            }
            else if(col<offset && (base!=0 || joint.x!=first))
            {
                uint prev=at+(base+6*(joint.x-first)-6)*cols;
                v=asfloat(uint3(workspace[prev],workspace[prev+cols],workspace[prev+2*cols]));
                w=asfloat(uint3(workspace[prev+3*cols],workspace[prev+4*cols],workspace[prev+5*cols]));
                float3 delta=asfloat(packet[link+1].xyz)-asfloat(packet[p.output+8*joint.x+1].xyz);
                v+=orderedCross(w,delta);
            }
            if(!all(isfinite(v)) || !all(isfinite(w))) InterlockedOr(packet[0].z,1u<<26);
            uint pos=at+(base+6*(i-first-1))*cols;
            workspace[pos]=asuint(v.x); workspace[pos+cols]=asuint(v.y); workspace[pos+2*cols]=asuint(v.z);
            workspace[pos+3*cols]=asuint(w.x); workspace[pos+4*cols]=asuint(w.y); workspace[pos+5*cols]=asuint(w.z);
        }
    }
}

// Stages 3 and 4 rebind the matrix workspace to the committed state.
// One lane per link owns all its DOFs. Stage 4 is the only writer and
// runs after selection, shape and numeric validation have completed.
uint4 stateAt(uint row)
{
    uint b=4*row;
    return uint4(workspace[b],workspace[b+1],workspace[b+2],workspace[b+3]);
}
void storeVector(uint row,uint4 value)
{
    uint b=4*row;
    workspace[b]=value.x;
    workspace[b+1]=value.y;
    workspace[b+2]=value.z;
}
void transferState(uint i)
{
    if(i>=p.trees-1) return;
    uint4 route=packet[1+i];
    if(route.y==0) return;
    uint header=p.trees+route.w;
    uint r=route.y-1,dst=p.output+8*i,src=p.input+8*i;
    if(p.stage==3)
    {
        packet[dst]=stateAt(r+3);
        packet[dst+1]=stateAt(r+2);
        packet[dst+2]=stateAt(r+1);
        packet[dst+3]=stateAt(r);
        packet[dst+4]=stateAt(r+4);
        packet[dst+5]=stateAt(r+5);
        if(route.z==0)
        {
            // Consume the exact result of all earlier committed commands
            // on this queue, including writes whose producer is delayed.
            if(p.operation==0 && p.automatic==0) packet[header].w=workspace[4*(r+10)+3];
            return;
        }
        uint4 joint=packet[src];
        for(uint k=0;k<joint.y;++k)
        {
            uint4 v=stateAt(route.z+2*(joint.w+k));
            packet[src+6][k]=v.w;
            packet[src+7][k]=v.y;
        }
        return;
    }
    uint4 head=packet[header];
    if(any(packet[0].xyz!=0) || head.z==0 || (head.w==0 && p.operation!=3)) return;
    if(i==head.x && head.w!=0) workspace[4*(r+10)+3]=0;
    if(route.x!=0)
    {
        storeVector(r+2,packet[dst+1]);
        storeVector(r+3,packet[dst]);
        workspace[4*(r+3)+3]=packet[dst].w;
    }
    if(p.automatic!=0) return;
    storeVector(r+4,packet[dst+4]);
    storeVector(r+5,packet[dst+5]);
    if(head.w==0) return;
    for(uint j=6;j<10;++j) storeVector(r+j,uint4(0));
    if(i==head.x) return;
    uint4 joint=packet[src];
    for(uint k=0;k<joint.y;++k) workspace[4*(route.z+2*(joint.w+k))]=0;
}

// Each tree owns a disjoint interval in topological order. No shared
// memory limit on depth and no subgroup size or forward-progress assumption.
[numthreads(64,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint k=tid.x+tid.y*p.width;
    if(p.stage>=3) { transferState(k); return; }
    if(p.stage!=0 && ((p.operation>=1 && p.operation<=4) || p.operation==7))
    {
        computeColumns(group.x+p.groups*group.y,lane);
        return;
    }
    if(p.stage==1)
    {
        centerOfMass(group.x+p.groups*group.y,lane);
        return;
    }
    if(k>=p.count) return;
    if(p.stage==2)
    {
        uint status=packet[0].x | (packet[0].y!=0?1u<<27:0) | packet[0].z;
        if(k==0 && p.status!=0xffffffffu) data[p.status]=status;
        if(status==0 && p.operation!=0)
        {
            uint3 v=packet[p.results+k].xyz;
            uint dst=p.destination+3*k;
            data[dst]=v.x; data[dst+1]=v.y; data[dst+2]=v.z;
        }
        return;
    }
    uint id=k;
    if(p.automatic==0) id=indices[p.indices+k];
    if(id>=p.capacity) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint head=p.trees+id;
    if(p.automatic!=0 && packet[head].w==0) return;
    uint first=packet[head].x,count=packet[head].y;
    if(count==0) { InterlockedOr(packet[0].x,1u<<24); return; }
    uint old;
    InterlockedCompareExchange(packet[head].z,0u,1u,old);
    if(old!=0)
    {
        if(p.operation==0) InterlockedOr(packet[0].x,1u<<25);
        return;
    }
    if(packet[head].w==0)
    {
        prepareDynamics(first,count);
        return;
    }
    bool pose=p.automatic==0 || (packet[head].w&1)!=0;
    if(!pose) return;
    packet[1+first].x=first+1;
    for(uint i=first+1;i<first+count;++i)
    {
        uint src=p.input+8*i,dst=p.output+8*i;
        uint4 info=packet[src];
        uint parent=p.output+8*info.x;
        float3 offset=asfloat(packet[src+1].xyz);
        float4 qa=asfloat(packet[src+2]);
        float3 arm=-asfloat(packet[src+3].xyz);
        float4 qb=asfloat(packet[src+4]);
        uint3 axes=packet[src+5].xyz;
        float3 positions=asfloat(packet[src+6].xyz);
        float3 velocities=asfloat(packet[src+7].xyz);
        float3 u[3]={float3(0),float3(0),float3(0)};
        for(uint j=0;j<info.y;++j)
        {
            float3 basis=0;
            basis[axes[j]%3]=1;
            u[j]=normalize(rotate(qb,basis));
        }
        float4 rel=normalizedQ(product(qb,conjQ(qa)));
        if(info.z>=2)
        {
            precise float angle=-positions.x;
            precise float3 axis=u[0];
            if(info.z==4)
            {
                float3 v=0;
                for(uint j=0;j<info.y;++j) v=mad(u[j],-positions[j],v);
                angle=sqrt(inner(v,v));
                axis=angle<1e-10?float3(0):v*(1.0/max(angle,1.17549435e-38));
                if(angle<1e-10) angle=0;
            }
            precise float4 turn=float4(axis*sin(.5*angle),cos(.5*angle));
            if(turn.w<0) turn=-turn;
            rel=normalizedQ(relativeProduct(turn,rel));
        }
        float3 r=rotate(rel,offset)+arm;
        if(info.z==1) r=mad(u[0],positions.x,r);
        float4 q=normalizedQ(relativeProduct(asfloat(packet[parent]),conjQ(rel)));
        float3 base=asfloat(packet[parent+1].xyz);
        precise float3 pos=base+rotate(q,r);
        if(!all(isfinite(q)) || !all(isfinite(pos))) InterlockedOr(packet[0].x,1u<<26);
        packet[dst]=asuint(q);
        packet[dst+1]=uint4(asuint(pos),0);
        packet[1+i].x=i+1;
        if(p.automatic==0)
        {
            float3 omega=asfloat(packet[parent+4].xyz);
            float3 linear=asfloat(packet[parent+5].xyz)+orderedCross(omega,pos-base);
            for(uint j=0;j<info.y;++j)
            {
                bool angular=axes[j]<3;
                float3 m=angular?orderedCross(u[j],arm):u[j];
                if(angular) omega=mad(rotate(q,u[j]),velocities[j],omega);
                linear=mad(rotate(q,m),velocities[j],linear);
            }
            if(!all(isfinite(omega)) || !all(isfinite(linear))) InterlockedOr(packet[0].x,1u<<26);
            packet[dst+4]=uint4(asuint(omega),0);
            packet[dst+5]=uint4(asuint(linear),0);
        }
    }
    prepareDynamics(first,count);
}
