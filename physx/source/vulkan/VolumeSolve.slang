// SPDX-License-Identifier: Apache-2.0
#include "VolumeRigid.slangh"

// TGS advances prescribed displacements after each position iteration.
// Linear locks affect the displacement. Angular locks apply to the rigid
// transform integration, while FEM consumes the unmasked angular delta.
void advanceMotion(uint index)
{
    uint base=p.begin+5*index;
    uint locks=contacts[base].w;
    if((locks&0x80000000u)!=0) return;
    float3 v=asfloat(contacts[base+1].xyz),omega=asfloat(contacts[base+2].xyz);
    if((locks&1)!=0) v.x=0;
    if((locks&2)!=0) v.y=0;
    if((locks&4)!=0) v.z=0;
    contacts[base+3].xyz=asuint(fma(v,p.dt.xxx,asfloat(contacts[base+3].xyz)));
    contacts[base+4].xyz=asuint(fma(omega,p.dt.xxx,asfloat(contacts[base+4].xyz)));
}
#ifdef PX_VOLUME_DYNAMIC
float3 rotateResponse(uint a,float3 r)
{
    return fma(asfloat(state[a+3].xyz),r.zzz,
           fma(asfloat(state[a+1].xyz),r.xxx,asfloat(state[a+2].xyz)*r.y));
}
void addImpulse(uint row,uint k,float value)
{
    uint prior;
    InterlockedOr(state[row][k],0,prior);
    for(;;)
    {
        float total=asfloat(prior)+value;
        if(!isfinite(total)) { fail(0x2000000); return; }
        uint old;
        InterlockedCompareExchange(state[row][k],prior,asuint(total),old);
        if(old==prior) return;
        prior=old;
    }
}
// Combine equal solver slots inside a workgroup before the global
// compare-exchange. Keep complete records for mixed bodies: each
// unmatched right branch is flushed once at its first differing key.
struct Delta
{
    uint row;
    float3 linear,angular;
};
groupshared Delta partial[128];
void publish(Delta d)
{
    if(d.row==0) return;
    for(uint axis=0;axis<3;++axis)
    {
        addImpulse(d.row,axis,d.linear[axis]);
        addImpulse(d.row+1,axis,d.angular[axis]);
    }
}
void reduceDeltas(uint lane,Delta d)
{
    partial[lane]=d;
    [loop] for(uint stride=1;stride<128;stride*=2)
    {
        GroupMemoryBarrierWithGroupSync();
        if((lane&(2*stride-1))==0)
        {
            Delta other=partial[lane+stride];
            if(d.row==0) d=other;
            else if(d.row==other.row)
            {
                d.linear+=other.linear;
                d.angular+=other.angular;
            }
            else publish(other);
            partial[lane]=d;
        }
    }
    if(lane==0) publish(d);
}

void solve(uint at,out Delta result)
{
    result=(Delta)0;
#else
void solve(uint at)
{
#endif
    uint4 item=contacts[at];
    uint4 ids=tet(item.x);
    float4 w=asfloat(contacts[at+1]);
    float4 n=asfloat(contacts[at+2]);
    uint motion=item.y>>1;
    float3 arm=asfloat(contacts[at+3].yzw);
    float3 v=0,omega=0,dx=0,da=0;
#ifdef PX_VOLUME_DYNAMIC
    uint rigid=motion!=0?contacts[motion].w:0;
    bool dynamic=(rigid&0x80000000u)!=0;
    uint slot=0,a=0,sums=0;
    float mass=0;
    if(dynamic)
    {
        uint node=rigid&0x7fffffffu;
        if(node>=p.hull) { fail(0x2000000); return; }
        slot=state[node].x;
        if(slot==0 || slot>=p.mode) { fail(0x2000000); return; }
        a=p.hull+8*slot;
        sums=p.hull+8*p.mode+2*slot;
        float4 center=asfloat(state[a]);
        mass=center.w;
        arm-=center.xyz;
        v=asfloat(state[a+4].xyz);
        omega=asfloat(state[a+5].xyz);
        dx=asfloat(state[a+6].xyz);
        da=asfloat(state[a+7].xyz);
    }
    else
#endif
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
#ifdef PX_VOLUME_DYNAMIC
    if(dynamic) rn=rotateResponse(a,rn);
#endif
    float vn=inner(v,n.xyz)+inner(omega,rn);
    float cn=max(asfloat(item.w),(n.w+inner(rel,n.xyz)+inner(da,rn))*invDt)+vn;
    if(!isfinite(cn)) { fail(0x2000000); return; }
    if(p.stage==1)
    {
        // Active contacts remain active for the rest of this step.
        if((item.y&1)==0 && cn>=0) return;
        contacts[at].y=item.y|1;
#ifdef PX_VOLUME_DYNAMIC
        if(dynamic && mass!=0) InterlockedAdd(state[sums].w,1);
#endif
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
#ifdef PX_VOLUME_DYNAMIC
    float volumeTerm=unit;
    float refs=0;
    if(dynamic)
    {
        refs=float(state[sums].w);
        unit=fma(refs,sq(rn)+mass,volumeTerm);
    }
#endif
    float mult=unit>0?1.f/unit:0;
    float old=asfloat(contacts[at+3].x);
    float dn=max(-cn*mult,-old);
    float3 right=tangentAxis(n.xyz);
    float3 up=wedge(n.xyz,right);
    float3 rt=wedge(arm,right),ru=wedge(arm,up);
#ifdef PX_VOLUME_DYNAMIC
    if(dynamic)
    {
        rt=rotateResponse(a,rt);
        ru=rotateResponse(a,ru);
    }
#endif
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
#ifdef PX_VOLUME_DYNAMIC
        float2 inverse=mult.xx;
        if(dynamic)
        {
            float2 response=fma(refs.xx,float2(sq(rt),sq(ru))+mass,volumeTerm.xx);
            inverse=select(response>0,1.f/response,float2(0));
        }
        float2 lt=ct*inverse;
#else
        float2 lt=ct*mult;
#endif
        df=-min(sqrt(fma(lt.x,lt.x,lt.y*lt.y)),asfloat(item.z)*abs(dn));
    }
    precise float3 shift=-fma(n.xyz,dn.xxx,tangent*df)*p.dt;
    if(!isfinite(old+dn) || !isfinite(unit) || !all(isfinite(shift))) { fail(0x2000000); return; }
    contacts[at+3].x=asuint(old+dn);
#ifdef PX_VOLUME_DYNAMIC
    if(dynamic && mass!=0)
    {
        precise float3 torque=fma(rt,inner(tangent,right).xxx,ru*inner(tangent,up));
        precise float3 dv=fma(n.xyz,dn.xxx,tangent*df)*mass*refs;
        precise float3 dw=fma(rn,dn.xxx,torque*df)*refs;
        result.row=sums;
        result.linear=dv;
        result.angular=dw;
    }
#endif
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
    bool live=i<p.slots && i<contacts[0].x;
#ifdef PX_VOLUME_DYNAMIC
    Delta d=(Delta)0;
    if(live) solve(1+4*i,d);
    if(p.stage==2)
    {
        if(p.slots<32) publish(d);
        else reduceDeltas(index.x&127,d);
    }
#else
    if(live) solve(1+4*i);
#endif
}
