// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"

void planeVertex(uint face,float3 x)
{
    float3 r=x-p.originDistance.xyz;
    float4 q=p.rotation;
    // Match the contraction order of inverse rotation before subtracting
    // rest separation. A one-ulp distance change can change contact activity.
    precise float3 v=r*2.f;
    precise float w2=fma(q.w,q.w,-.5f);
    precise float first=fma(v.x,w2,-wedge(q.xyz,v).x*q.w);
    precise float dist=fma(q.x,inner(q.xyz,v),first);
    if(!isfinite(dist)) { fail(0x800000); return; }
    if(dist>p.originDistance.w) return;
    float3 normal=-float3(fma(q.x,2*q.x,fma(q.w,2*q.w,-1.f)),fma(q.z,2*q.w,2*q.y*q.x),fma(-q.y,2*q.w,2*q.z*q.x));
    // Keep the same atomic ticket, capacity check and per-face vertex
    // order. Stage 3 later maps each ticket in place, without reordering.
    if(p.stage==7) rawContact(face,x,normal,dist);
    else writeContact(face,x,normal,dist);
}

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(p.stage==0 || p.stage==7)
    {
        uint face=p.begin+i;
        Tetra t;
        if(i>=p.count) return;
        if(!loadRigidTet(face,t)) return;
        [loop] for(uint j=0;j<4;++j) planeVertex(face,t.v[j]);
    }
    else if(p.stage==4)
    {
        if(i==0)
        {
            uint reason=contacts[0].y;
            if(reason!=0) fail(reason);
            uint groups=(min(contacts[0].x,p.slots)+127)/128;
            contacts[0].yzw=uint3(min(groups,65535u),(groups+65534)/65535,1);
        }
    }
    else if(i<p.slots && i<contacts[0].x)
    {
        uint at=1+4*i;
        uint4 item=contacts[at];
        if((item.y&0x80000000u)==0) return;
        float4 pt=asfloat(contacts[at+1]),n=asfloat(contacts[at+2]);
        mapRigid(at,item.x,pt.xyz,n.xyz,n.w,pt.w,asfloat(item.z),asfloat(item.w),item.y&0x7fffffffu);
    }
}
