// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"

// Per tree the committed bank stores 12 float4 rows per link (local
// frame, pose, angular and linear velocity, acceleration, wrench, loads)
// followed by two per joint DOF (integrated state and drive commands).
struct Params { uint trees,links,joints,stage,springs,tendons,base,width; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> bank;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> state;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> bodies;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> aux;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+tid.y*p.width;
    if(p.stage==3)
    {
        // The third binding is Pending here. Topology is immutable while
        // registered, but the spring and each child have independent data.
        if(i>=p.tendons) return;
        uint t=p.springs+2*i;
        uint4 meta=aux[t];
        uint to=p.base+i+2*meta.x;
        uint a=p.springs+2*p.tendons+3*meta.x;
        if(meta.w!=0)
        {
            aux[t].w=0;
            aux[t+1]=bank[meta.w-1];
        }
        bodies[to]=aux[t+1];
        for(uint j=0;j<meta.y;++j)
        {
            if(meta.w!=0)
            {
                aux[a+3*j+1]=bank[meta.w+2*j];
                aux[a+3*j+2]=bank[meta.w+2*j+1];
            }
            bodies[to+2*j+1]=aux[a+3*j+1];
            bodies[to+2*j+2]=aux[a+3*j+2];
        }
        return;
    }
    if(i>=p.links) return;
    uint b=11*i,s=p.trees+10*i;
    uint4 route=state[s+4];
    uint4 link=bodies[b];
    uint first=link.z,count=link.w;
    if(p.stage==0)
    {
        uint r=route.x;
        if(r==0xffffffffu) return;
        uint4 pos=bank[r+2],rot=bank[r+3];
        if(any(state[s].xyz!=bank[r].xyz) || any(state[s+1]!=bank[r+1]))
        {
            // A local mass-frame edit preserves the actor pose.
            float4 old=asfloat(bank[r+1]);
            float4 q=product(asfloat(rot),float4(-old.xyz,old.w));
            float3 delta=asfloat(state[s].xyz)-asfloat(bank[r].xyz);
            pos.xyz=asuint(asfloat(pos.xyz)+rotate(q,delta));
            rot=asuint(product(q,asfloat(state[s+1])));
        }
        bodies[b+2].xyz=pos.xyz;
        bodies[b+3]=rot;
        bodies[b+5].xyz=bank[r+4].xyz;
        bodies[b+6].xyz=bank[r+5].xyz;
        bodies[b+9].xyz=bank[r+10].xyz;
        bodies[b+10].xyz=bank[r+11].xyz;
        for(uint k=0;k<count;++k)
        {
            uint d=first+k;
            uint4 v=bank[route.y+2*k];
            uint4 drive=bank[route.y+2*k+1];
            aux[3*d].w=v.y;
            aux[3*d+2].yz=drive.xx;
            state[s+5+k]=drive;
        }
        return;
    }
    if(p.stage==1)
    {
        if(route.x==0xffffffffu) return;
        for(uint k=0;k<count;++k)
        {
            uint at=route.y+2*k;
            aux[6*p.links+5*(first+k)+1].xyz=uint3(bank[at].w,bank[at+1].yz);
        }
        return;
    }
    uint r=route.z,src=p.trees+10*p.links+s;
    bank[r]=state[s];
    bank[r+1]=state[s+1];
    for(uint j=0;j<8;++j) bank[r+2+j]=state[src+j];
    bool retain=(bodies[b+1].x&4u)!=0;
    // The root's force padding holds pose/velocity propagation bits
    // between simulations. A successful step consumes both.
    bank[r+10]=retain?uint4(bodies[b+9].xyz,0):uint4(0);
    bank[r+11]=retain?bodies[b+10]:uint4(0);
    for(uint k=0;k<count;++k)
    {
        uint d=first+k;
        bank[route.w+2*k]=aux[p.joints+d];
        bank[route.w+2*k+1]=state[s+5+k];
    }
}
