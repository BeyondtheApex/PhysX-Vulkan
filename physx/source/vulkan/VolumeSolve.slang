// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"

// TGS advances prescribed displacements after each position iteration.
// Linear locks affect the displacement. Angular locks apply to the rigid
// transform integration, while FEM consumes the unmasked angular delta.
void advanceMotion(uint index)
{
    uint base=p.begin+5*index;
    uint locks=uint(asfloat(contacts[base].w));
    float3 v=asfloat(contacts[base+1].xyz),omega=asfloat(contacts[base+2].xyz);
    if((locks&1)!=0) v.x=0;
    if((locks&2)!=0) v.y=0;
    if((locks&4)!=0) v.z=0;
    contacts[base+3].xyz=asuint(fma(v,p.dt.xxx,asfloat(contacts[base+3].xyz)));
    contacts[base+4].xyz=asuint(fma(omega,p.dt.xxx,asfloat(contacts[base+4].xyz)));
}
void solve(uint at)
{
    uint4 item=contacts[at];
    uint4 ids=tet(item.x);
    float4 w=asfloat(contacts[at+1]);
    float4 n=asfloat(contacts[at+2]);
    uint motion=item.y>>1;
    float3 arm=asfloat(contacts[at+3].yzw);
    float3 v=0,omega=0,dx=0,da=0;
    if(motion!=0)
    {
        v=asfloat(contacts[motion+1].xyz);
        omega=asfloat(contacts[motion+2].xyz);
        dx=asfloat(contacts[motion+3].xyz);
        da=asfloat(contacts[motion+4].xyz);
    }
    float3 rel=dx-displacement(ids,w);
    float invDt=1.f/p.dt;
    float3 rn=wedge(arm,n.xyz);
    float vn=inner(v,n.xyz)+inner(omega,rn);
    float cn=max(asfloat(item.w),(n.w+inner(rel,n.xyz)+inner(da,rn))*invDt)+vn;
    if(!isfinite(cn)) { fail(0x2000000); return; }
    if(p.stage==1)
    {
        // Active contacts remain active for the rest of this step.
        if((item.y&1)==0 && cn>=0) return;
        contacts[at].y=item.y|1;
        for(uint j=0;j<4;++j)
            if(w[j]>1.e-3f && delta(ids[j]).w!=0) scatter(ids[j],3,1.f);
        return;
    }
    if((item.y&1)==0) return;
    float4 masses;
    for(uint k=0;k<4;++k)
    {
        uint refs;
        InterlockedOr(work[1+p.n+ids[k]].w,0,refs);
        masses[k]=delta(ids[k]).w*asfloat(refs);
    }
    float4 w2=w*w;
    float unit=fma(w2.w,masses.w,inner(w2.xyz,masses.xyz));
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(contacts[at+3].x);
    float dn=max(-cn*mult,-old);
    float3 right=tangentAxis(n.xyz);
    float3 up=wedge(n.xyz,right);
    float3 rt=wedge(arm,right),ru=wedge(arm,up);
    float2 velocity=float2(inner(v,right)+inner(omega,rt),inner(v,up)+inner(omega,ru));
    float2 ct=fma(float2(inner(right,rel)+inner(da,rt),inner(up,rel)+inner(da,ru)),invDt.xx,velocity);
    precise float3 tangentVel=fma(right,ct.xxx,up*ct.y);
    float len2=sq(tangentVel);
    float3 tangent=0;
    float df=0;
    if(len2>1.e-14f)
    {
        // FEM rigid friction uses reciprocal square root directly. Rounding
        // sqrt first changes the tangential impulse during sustained contact.
        tangent=tangentVel*rsqrt(len2);
        float2 lt=ct*mult;
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(0x2000000); return; }
    contacts[at+3].x=asuint(old+dn);
    for(uint i=0;i<4;++i)
    {
        if(masses[i]<=0) continue;
        float3 dx=shift*(masses[i]*w[i]);
        for(uint j=0;j<3;++j) scatter(ids[i],j,dx[j]);
    }
}

[numthreads(128,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(p.stage==5) { if(i<p.count) advanceMotion(i); return; }
    if(i<p.slots && i<contacts[0].x) solve(1+4*i);
}
