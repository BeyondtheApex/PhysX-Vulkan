// SPDX-License-Identifier: Apache-2.0
// Keep accumulation in sorted neighbor order.
// A failed material or density evaluation never publishes a partial bank.
struct Push
{
    uint n,groups,materials,stride,limit,flags,row,stage;
    float radius,invRadius,restOffset,restDensity,invRestDensity,surfaceScale;
    float spiky1,spiky2,lambdaScale,boundary;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> grid;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] StructuredBuffer<uint> contacts;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> fluid;

void fail(uint at,uint error)
{
    uint old;
    InterlockedOr(fluid[at],error,old);
}
float4 vectorAt(uint index)
{
    uint a=4*index;
    return asfloat(uint4(grid[a],grid[a+1],grid[a+2],grid[a+3]));
}
void save(uint at,float4 v)
{
    uint4 u=asuint(v);
    fluid[at]=u.x; fluid[at+1]=u.y; fluid[at+2]=u.z; fluid[at+3]=u.w;
}
// The projection reads normals for every positive raw surface tension.
// A positive material can still normalize to zero under FP32 rounding.
// In this case publish the zero scaled normal instead of stale scratch.
bool publishesNormals(uint group,float scale)
{
    if(scale>0.0f) return true;
    uint material=metadata[1+p.n+group];
    return scale==0.0f && asfloat(metadata[1+p.n+p.groups+p.stride*material+8])>0.0f;
}
void derive(uint i,uint scratch)
{
    uint material=metadata[1+p.n+i];
    if(material>=p.materials) { fail(0,512); return; }
    uint at=1+p.n+p.groups+p.stride*material;
    float tension=asfloat(metadata[at+8]);
    float cohesion=asfloat(metadata[at+9]);
    float r=(2.0f*p.restOffset)/p.radius;
    precise float rr=r*r;
    float4 derived=float4((p.invRestDensity*tension)/p.surfaceScale,cohesion*p.radius,
                          -(1.0f+r)/rr,(rr+r+1.0f)/rr);
    if(!all(isfinite(derived))) { fail(0,1024); return; }
    save(scratch+4*i,derived);
}
#if defined(PX_DENSITY_TILE)
groupshared float4 gradients[128];
groupshared float2 values[128];
void density(uint i,uint live,uint base,uint scratch,uint outputBase,uint lane)
#else
void density(uint i,uint live,uint base,uint scratch,uint outputBase)
#endif
{
    uint n=p.n;
    uint phase=grid[16*n+i];
    // The private solver can bypass indirect phase reads only after proving
    // exact equality across the entire active prefix. Compare adjacent words
    // (including all phase flags), not just the material group or fluid bit.
    if((p.flags&4)!=0 && i!=0)
    {
#if defined(PX_DENSITY_TILE)
        if(lane==0)
#endif
        if(phase!=grid[16*n+i-1])
        {
            uint prior;
            InterlockedOr(fluid[3],1u,prior);
        }
    }
    if((phase&0x400000u)==0) return;
    uint group=phase&0xfffff;
    if(group>=p.groups) { fail(2,2048); return; }
    float scale=asfloat(fluid[scratch+4*group]);
    float4 xi=vectorAt(i);
    float3 vi=vectorAt(n+i).xyz;
    float rho=p.boundary>0.0f?asfloat(fluid[base+7*n+i]):0.0f;
    if(!isfinite(rho)) { fail(2,4096); return; }
    uint span=n*p.limit;
    uint count=contacts[3*span+i];
    if(count>p.limit) { fail(2,8192); return; }
    bool potentials=(p.flags&1)!=0;
    float3 normal=0.0f;
    float weight=0.0f,divergence=0.0f;
#if defined(PX_DENSITY_TILE)
    // Each lane handles the immutable inputs for one neighbor. Every
    // phase, group, density seed and count check above is group-uniform.
    for(uint index=lane;index<count;index+=PX_DENSITY_TILE)
    {
        uint j=contacts[2*span+index*live+i];
        float4 grad=0.0f;
        float2 terms=float2(-1.0f,0.0f);
        if(j>=live || i==j) terms.x=-2.0f;
        else
        {
            float3 delta=xi.xyz-vectorAt(j).xyz;
            float d2=fma(delta.z,delta.z,fma(delta.x,delta.x,delta.y*delta.y));
            if(!(d2>=p.radius*p.radius))
            {
                float invD=d2==0.0f?0.0f:rsqrt(d2);
                float dist=d2==0.0f?0.0f:1.0f/invD;
                float falloff=fma(-dist,p.invRadius,1.0f);
                terms.x=falloff*falloff;
                if((scale>0.0f || potentials) && dist>0.0f)
                {
                    precise float3 weighted=(-p.spiky2*falloff)*delta;
                    grad=float4(weighted,invD);
                    if(potentials)
                    {
                        precise float3 gradient=weighted*invD;
                        grad.xyz=gradient;
                        float3 dv=vectorAt(n+j).xyz-vi;
                        terms.y=fma(dv.z,gradient.z,fma(dv.x,gradient.x,dv.y*gradient.y));
                    }
                }
            }
        }
        gradients[index]=grad;
        values[index]=terms;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    // Keep the original sum and first-error order. Negative square values
    // denote an invalid neighbor (-2) or one outside the kernel (-1).
    for(uint k=0;k<count;++k)
    {
        float2 term=values[k];
        if(term.x==-2.0f) { fail(2,16384); return; }
        if(term.x==-1.0f) continue;
        rho=fma(p.spiky1,term.x,rho);
        weight+=1.0f;
        float4 grad=gradients[k];
        if(grad.w>0.0f)
        {
            if(!potentials) normal=fma(grad.xyz,grad.www,normal);
            else
            {
                normal+=grad.xyz;
                divergence+=term.y;
            }
        }
    }
#else
    for(uint k=0;k<count;++k)
    {
        uint j=contacts[2*span+k*live+i];
        if(j>=live || i==j) { fail(2,16384); return; }
        float3 delta=xi.xyz-vectorAt(j).xyz;
        float d2=fma(delta.z,delta.z,fma(delta.x,delta.x,delta.y*delta.y));
        if(d2>=p.radius*p.radius) continue;
        float invD=d2==0.0f?0.0f:rsqrt(d2);
        float dist=d2==0.0f?0.0f:1.0f/invD;
        float falloff=fma(-dist,p.invRadius,1.0f);
        rho=fma(p.spiky1,falloff*falloff,rho);
        weight+=1.0f;
        if((scale>0.0f || potentials) && dist>0.0f)
        {
            precise float3 weighted=(-p.spiky2*falloff)*delta;
            if(!potentials) normal=fma(weighted,invD.xxx,normal);
            else
            {
                precise float3 grad=weighted*invD;
                normal+=grad;
                // Use the same neighbor for position and velocity, even at k=0.
                float3 dv=vectorAt(n+j).xyz-vi;
                divergence+=fma(dv.z,grad.z,fma(dv.x,grad.x,dv.y*grad.y));
            }
        }
    }
#endif
    float constraint=max(rho-p.restDensity,-p.restDensity*0.005f)*p.lambdaScale;
    if(potentials && xi.w>0.0f && rho>0.0f) divergence/=xi.w*rho;
    float4 surface=float4(normal*scale,weight);
    if(!isfinite(rho) || !isfinite(constraint) || !all(isfinite(surface)) || !isfinite(divergence))
    { fail(2,32768); return; }
    if(publishesNormals(group,scale)) save(outputBase+4*i,surface);
    if(potentials)
    {
        fluid[outputBase+4*n+2*i]=asuint(divergence);
        fluid[outputBase+4*n+2*i+1]=asuint(max(1.0f-2.0f*rho,0.0f));
    }
    fluid[outputBase+6*n+i]=asuint(constraint);
}

#if defined(PX_DENSITY_TILE)
[numthreads(PX_DENSITY_TILE,1,1)]
#else
[numthreads(128,1,1)]
#endif
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    uint base=4+4*p.groups,scratch=base+8*p.n,tmp=scratch+4*p.groups;
    uint live=metadata[0];
    if(p.stage==0)
    {
        if(i==0)
        {
            fluid[2]=0;
            if((p.flags&4)!=0) fluid[3]=0;
            if(fluid[1]!=0) fail(0,fluid[1]);
            else if(live>p.n) fail(0,65536);
        }
        if(i<p.groups && fluid[1]==0) derive(i,scratch);
        return;
    }
    if(p.stage==1)
    {
#if defined(PX_DENSITY_TILE)
        uint particle=id.x/PX_DENSITY_TILE;
        if(fluid[0]==0 && particle<live && (p.flags&2)==0)
            density(particle,live,base,scratch,(p.flags&8)!=0 ? base : tmp,id.x%PX_DENSITY_TILE);
#else
        if(fluid[0]==0 && i<live && (p.flags&2)==0) density(i,live,base,scratch,(p.flags&8)!=0 ? base : tmp);
#endif
        return;
    }
    if(fluid[2]!=0)
    {
        if(i==0) fail(0,fluid[2]);
        return;
    }
    if(fluid[0]!=0) return;
    if(i<p.groups) for(uint k=0;k<4;++k) fluid[4+4*i+k]=fluid[scratch+4*i+k];
    // Private bank: stage 1 wrote its disjoint rows directly. Keep
    // the error latch and group parameter publication above.
    if(i>=live || (p.flags&10)!=0) return;
    uint phase=grid[16*p.n+i];
    if((phase&0x400000u)==0) return;
    uint group=phase&0xfffff;
    if(publishesNormals(group,asfloat(fluid[scratch+4*group])))
        for(uint m=0;m<4;++m) fluid[base+4*i+m]=fluid[tmp+4*i+m];
    if((p.flags&1)!=0)
        for(uint t=0;t<2;++t) fluid[base+4*p.n+2*i+t]=fluid[tmp+4*p.n+2*i+t];
    fluid[base+6*p.n+i]=fluid[tmp+6*p.n+i];
}
