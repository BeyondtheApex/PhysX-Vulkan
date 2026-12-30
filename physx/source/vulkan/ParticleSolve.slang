// SPDX-License-Identifier: Apache-2.0
// Density/solid contact Jacobi pass. Dispatch 0 reads an immutable sorted
// snapshot. Dispatches 1 and 2 use the alternate set to accumulate into the
// live solver buffer, preserving previous constraints until validation ends.
// Private PGS stages 9,11,10 instead own a correction bank from projection
// through integration. Only an entirely successful generation can publish.
struct Push
{
    uint n,groups,materials,stride,limit,row,stage;
    float radius,invRadius,solid,invDensity,spiky1,spiky2,dt,coefficient,relaxation,invDt;
    uint skipPosition,implicitFluidForces;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
#if defined(PX_PARTICLE_VECTOR_STATE)
// Ordered private grids have full 16-byte rows and initialized inverse
// indices after the scalar phase bank. The flat alternate is exactly 4*N
// vectors; it is never read as a phase table.
[[vk::binding(0,0)]] RWStructuredBuffer<uint4> state;
#else
[[vk::binding(0,0)]] RWStructuredBuffer<uint> state;
#endif
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> contacts;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> fluid;

void reject(uint at,uint reason)
{
    uint prior;
    InterlockedOr(fluid[at],reason,prior);
}
float dot3(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.x,b.x,a.y*b.y));
}
float4 loadState(uint a)
{
#if defined(PX_PARTICLE_VECTOR_STATE)
    return asfloat(state[a>>2]);
#else
    return asfloat(uint4(state[a],state[a+1],state[a+2],state[a+3]));
#endif
}
uint phaseAt(uint i)
{
#if defined(PX_PARTICLE_VECTOR_STATE)
    return state[4*p.n+(i>>2)][i&3u];
#else
    return state[16*p.n+i];
#endif
}
float4 loadFluid(uint a)
{
    return asfloat(uint4(fluid[a],fluid[a+1],fluid[a+2],fluid[a+3]));
}
void saveFluid(uint a,float4 v)
{
    uint4 u=asuint(v);
    fluid[a]=u.x; fluid[a+1]=u.y; fluid[a+2]=u.z; fluid[a+3]=u.w;
}

#if defined(PX_PROJECT_TILE)
// One entry per neighbor, at most 128. A lane records either an error or
// the operands of its ordered FMAs, plus the tentative contact impulse.
groupshared float4 primary[128];
groupshared float4 secondary[128];
groupshared float4 surface[128];
groupshared float2 impulses[128];
groupshared uint actions[128];
static const uint moveNormal=1, moveRelative=2, clampVelocity=4, moveSurface=8, contact=16;
void solve<let singleFluid : int>(uint i,uint live,uint span,uint base,uint tmp,uint phase,uint lane)
#else
void solve<let singleFluid : int>(uint i,uint live,uint span,uint base,uint tmp,uint phase)
#endif
{
    uint n=p.n;
    uint group=phase&0xfffffu;
    if(group>=p.groups) { reject(2,131072); return; }
    uint mi=metadata[1+n+group];
    if(mi>=p.materials) { reject(2,131072); return; }
    float4 xi=loadState(4*i);
    float3 dp=loadState(12*n+4*i).xyz;
    if(!all(isfinite(xi)) || xi.w<0 || !all(isfinite(dp))) { reject(2,262144); return; }
    uint count=contacts[3*span+i];
    if(count>p.limit) { reject(2,524288); return; }
    uint mat=1+n+p.groups+mi*p.stride;
    float friction=asfloat(metadata[mat])*asfloat(metadata[mat+13]);
    float adhesion=asfloat(metadata[mat+2])*asfloat(metadata[mat+14]);
    float aura=p.solid*asfloat(metadata[mat+4]);
    float viscosity=asfloat(metadata[mat+6])*p.dt*p.invDensity;
    float tension=asfloat(metadata[mat+8]);
    float cfl=asfloat(metadata[mat+12])*p.radius;
    float4 derived=loadFluid(4+4*group);
    float cohesion=derived.y*p.dt;
    if(!all(isfinite(float4(friction,adhesion,aura,viscosity))) ||
       !all(isfinite(float3(tension,cfl,cohesion)))) { reject(2,1048576); return; }

    float3 delta=0.0f;
    float weight=0.0f;
    // Fluid-fluid pairs leave both force components untouched. Keep validating
    // those inputs, but only stage and publish the suffix beginning at the
    // first row that can change either component.
    // The homogeneous path only reads validated fluid entries. Stage zero
    // never modifies this bank. Fetch the center once and issue independent
    // neighbor reads before the distance-dependent arithmetic.
    bool readNormal=singleFluid!=0 && tension>0.0f && derived.x>0.0f;
    float centerLambda=0.0f;
    float3 centerNormal=0.0f;
    if(singleFluid!=0) centerLambda=asfloat(fluid[base+6*n+i]);
    if(readNormal) centerNormal=loadFluid(base+4*i).xyz;
    uint first=count;
#if defined(PX_PROJECT_TILE)
    for(uint k=lane;k<count;k+=PX_PROJECT_TILE)
    {
        uint mask=0;
#else
    for(uint k=0;k<count;++k)
    {
#endif
        uint slot=k*live+i;
        uint j=contacts[2*span+slot];
#if defined(PX_PROJECT_TILE)
        if(j>=live || j==i) { actions[k]=2097152; continue; }
#else
        if(j>=live || j==i) { reject(2,2097152); return; }
#endif
        float4 xj=loadState(4*j);
        float lambdaJ=0.0f;
        float3 normalJ=0.0f,dpJ=0.0f;
        if(singleFluid!=0)
        {
            dpJ=loadState(12*n+4*j).xyz;
            lambdaJ=asfloat(fluid[base+6*n+j]);
            if(readNormal) normalJ=loadFluid(base+4*j).xyz;
        }
        uint other=singleFluid!=0?phase:phaseAt(j);
        float3 diff=xi.xyz-xj.xyz;
        float d2=dot3(diff,diff);
        bool fluidPair=singleFluid!=0 || (phase&other&0x400000u)!=0;
        // Per-frame ordering fixes both phases. A fluid-only pair can
        // never enter the impulse branch, even in a mixed column. Any
        // staged suffix still publishes +0 for these rows as before.
        float2 force=0.0f;
        if(singleFluid==0 && (!fluidPair || p.implicitFluidForces==0))
            force=asfloat(uint2(contacts[2*slot],contacts[2*slot+1]));
#if defined(PX_PROJECT_TILE)
        if(!all(isfinite(force)) || !isfinite(d2)) { actions[k]=4194304; continue; }
#else
        if(!all(isfinite(force)) || !isfinite(d2)) { reject(2,4194304); return; }
#endif
        if(xi.w!=0.0f && d2>=1.e-10f)
        {
            float d=sqrt(d2);
            precise float3 normal=diff*rsqrt(d2);
            if(singleFluid==0) dpJ=loadState(12*n+4*j).xyz;
            float3 rel=dp-dpJ;
            if(fluidPair)
            {
                if(d2<p.radius*p.radius)
                {
                    float lambda=singleFluid!=0 ? 0.5f*(centerLambda+lambdaJ) :
                        0.5f*(asfloat(fluid[base+6*n+i])+asfloat(fluid[base+6*n+j]));
                    precise float r=d*p.invRadius;
                    precise float w=1.0f-r;
                    precise float push=lambda*(p.spiky2*w);
#if defined(PX_PROJECT_TILE)
                    if(phase!=other)
                    {
                        primary[k]=float4(normal,push);
                        mask=moveNormal;
                    }
#else
                    if(phase!=other) delta=fma(normal,push.xxx,delta);
#endif
                    else
                    {
                        precise float rr=r*r;
                        float curve=fma(derived.w,rr,derived.z*(r*rr))-1.0f;
                        float strength=fma(cohesion,curve,-push);
#if defined(PX_PROJECT_TILE)
                        float damp=1.0f-1.0f/fma(viscosity,p.spiky1*(w*w),1.0f);
                        float projection=dot3(normal,rel);
                        primary[k]=float4(-normal,strength);
                        secondary[k]=float4(-rel,damp);
                        mask=moveNormal|moveRelative;
                        if(projection < -cfl) mask|=clampVelocity;
                        float3 dn=0.0f;
                        if(tension>0.0f)
                        {
                            dn=readNormal ? centerNormal-normalJ :
                                loadFluid(base+4*i).xyz-loadFluid(base+4*j).xyz;
                            mask|=moveSurface;
                        }
                        surface[k]=float4(dn,projection+cfl);
#else
                        delta=fma(-normal,strength.xxx,delta);
                        float damp=1.0f-1.0f/fma(viscosity,p.spiky1*(w*w),1.0f);
                        delta=fma(-rel,damp.xxx,delta);
                        float projection=dot3(normal,rel);
                        if(projection < -cfl)
                            delta=fma(normal*(projection+cfl),float3(-.5f),delta);
                        if(tension>0.0f)
                        {
                            float3 dn=readNormal ? centerNormal-normalJ :
                                loadFluid(base+4*i).xyz-loadFluid(base+4*j).xyz;
                            delta=fma(-dn,p.dt.xxx,delta);
                        }
#endif
                    }
                    weight+=1.0f;
                }
            }
            else
            {
#if defined(PX_PROJECT_TILE)
                mask=contact;
#else
                first=min(first,k);
#endif
                float mass=xi.w/(xi.w+xj.w);
                float e=d-p.solid;
                float attraction=0;
                if(d<aura && e>0.0f)
                {
                    float a=fma(-e,1.0f/(aura-p.solid),1.0f);
                    float b=a*a;
                    float c=b*b;
                    attraction=max(0.0f,(adhesion*(c*c))*e);
                }
                float corr=clamp(min(e,max(-force.x,attraction)),-p.solid,p.solid);
                force.x+=corr;
                if(force.x!=0.0f)
                {
#if defined(PX_PROJECT_TILE)
                    primary[k]=float4(-normal,mass*corr);
                    mask|=moveNormal;
#else
                    delta=fma(-normal,(mass*corr).xxx,delta);
#endif
                    if(friction>0.0f)
                    {
                        float3 t=fma(-normal,dot3(rel,normal).xxx,rel);
                        float l2=dot3(t,t);
                        if(l2>0.0f)
                        {
                            float cap=max(-force.x,0.0f)*friction;
                            float inc=min(cap,sqrt(l2)+force.y)-force.y;
                            force.y+=inc;
                            // CUDA rounds the tangential components before
                            // mass weighting, then fuses the normalization.
                            precise float3 impulse=(t*inc)*mass;
#if defined(PX_PROJECT_TILE)
                            secondary[k]=float4(-impulse,rsqrt(l2));
                            mask|=moveRelative;
#else
                            delta=fma(-impulse,rsqrt(l2).xxx,delta);
#endif
                        }
                    }
                    weight+=1.0f;
                }
                force.x=min(0.0f,force.x);
            }
        }
#if defined(PX_PROJECT_TILE)
        if(!all(isfinite(force))) mask=4194304;
        actions[k]=mask;
        if(singleFluid==0) impulses[k]=force;
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane!=0) return;
    // Fold in table order. A later invalid row must not mask the first
    // error or move the start of the force suffix. Only lane zero stores.
    weight=0.0f;
    for(uint k=0;k<count;++k)
    {
        uint mask=actions[k];
        if(mask>=2097152) { reject(2,mask); return; }
        if((mask&moveNormal)!=0)
        {
            float4 a=primary[k];
            delta=fma(a.xyz,a.www,delta);
            if((mask&moveRelative)!=0)
            {
                float4 b=secondary[k];
                delta=fma(b.xyz,b.www,delta);
            }
            if((mask&clampVelocity)!=0)
                delta=fma(-a.xyz*surface[k].w,float3(-.5f),delta);
            if((mask&moveSurface)!=0)
                delta=fma(-surface[k].xyz,p.dt.xxx,delta);
            weight+=1.0f;
        }
        if(singleFluid!=0) continue;
        if((mask&contact)!=0) first=min(first,k);
        float2 force=impulses[k];
        uint slot=k*live+i;
#else
        if(!all(isfinite(force))) { reject(2,4194304); return; }
#endif
        if(k>=first)
        {
            // k*live+i is unique and never in the index/count region.
            // Later iterations see these impulses only after a barrier.
            if(p.stage==9)
            {
                contacts[2*slot]=asuint(force.x);
                contacts[2*slot+1]=asuint(force.y);
            }
            else
            {
                fluid[tmp+8*n+2*slot]=asuint(force.x);
                fluid[tmp+8*n+2*slot+1]=asuint(force.y);
            }
        }
    }
    float4 sum=float4(delta*p.coefficient,weight);
    if(!all(isfinite(sum))) { reject(2,8388608); return; }
    if(p.stage==9)
    {
        // Only reached after density accepted the imported status [1].
        // That exact +0 addend preserves the original rounded FMA, including
        // signed zero. The initial flat accumulator is zero from prediction.
        float scale=1.0f/max(sum.w*p.relaxation,1.0f);
        float3 accumulated=fma(sum.xyz,scale.xxx,asfloat(fluid[1]).xxx);
        if(!all(isfinite(accumulated))) { reject(2,16777216); return; }
        saveFluid(tmp+4*i,float4(accumulated,0.0f));
        return;
    }
    saveFluid(tmp+4*i,sum);
    // w is unused in the staged XYZ correction. Stage 2 publishes +0 as
    // before. Each invocation owns the same column through all three stages.
    fluid[tmp+4*n+4*i+3]=first;
}

#if defined(PX_PROJECT_TILE)
// Projection only (stage 0 or private PGS stage 9). The scene reserves one workgroup per sorted particle.
[numthreads(PX_PROJECT_TILE,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint n=p.n,live=metadata[0],span=n*p.limit;
    uint base=4+4*p.groups,tmp=base+8*n;
    if(fluid[0]!=0 || live>n)
    {
        if(id.x==0) reject(2,fluid[0]!=0?fluid[0]:65536);
        return;
    }
    uint i=id.x/PX_PROJECT_TILE,lane=id.x%PX_PROJECT_TILE;
    if(i>=live) return;
    uint phase=phaseAt(i);
    if(p.implicitFluidForces!=0 && fluid[3]==0 && (phase&0x400000u)!=0)
        solve<1>(i,live,span,base,tmp,phase,lane);
    else
        solve<0>(i,live,span,base,tmp,phase,lane);
}
#else
// Write adjacent components together. Keep scalar storage to accommodate
// the trailing phase stream, which need not end on a vector boundary.
void saveState(uint a,float4 value)
{
    uint4 u=asuint(value);
#if defined(PX_PARTICLE_VECTOR_STATE)
    state[a>>2]=u;
#else
    state[a]=u.x; state[a+1]=u.y; state[a+2]=u.z; state[a+3]=u.w;
#endif
}

// In the update set, binding 0 is the sorted snapshot and binding 2
// is the live accumulator bank. Recompute after checking every invocation
// so update requires no further full-size scratch buffers.
void updateParticle(uint i,uint live)
{
    if(p.stage==4)
    {
        if(fluid[2]!=0) { if(i==0) reject(0,fluid[2]); return; }
    }
    if(i>=live || fluid[0]!=0) return;
    uint a=4*i,n=p.n,d=12*n+a;
    float4 dp;
    if(p.stage==10) dp=loadFluid(4+4*p.groups+8*n+a);
    else dp=asfloat(uint4(contacts[d],contacts[d+1],contacts[d+2],contacts[d+3]));
    float4 pos=loadState(a);
    if(p.skipPosition==0) pos.xyz+=dp.xyz;
    float4 velocity=fma(dp,p.invDt.xxxx,loadState(4*n+a));
    float4 delta=loadState(d)+dp;
    if(p.stage==3 || p.stage==7 || p.stage==10)
    {
        if(!all(isfinite(pos)) || !all(isfinite(velocity)) || !all(isfinite(delta)))
        {
            reject(2,33554432);
            return;
        }
        // Each particle owns all of these scratch rows. A failed update
        // prevents publication of the entire private generation.
        if(p.stage==3) return;
    }
    saveState(a,pos);
    saveState(4*n+a,velocity);
    saveState(d,delta);
    // Private rows are overwritten by the next solve before use.
    if(p.stage!=10)
    {
        contacts[d]=0; contacts[d+1]=0; contacts[d+2]=0; contacts[d+3]=0;
    }
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y;
    if(p.stage==11)
    {
        // A failed projection originally bypassed the accumulation pass.
        // Preserve that error priority, and leave imported errors intact.
        if(i==0)
        {
            uint error=fluid[2];
            if(error!=0)
            {
                if(fluid[0]==0)
                {
                    uint projection=error&~16777216u;
                    fluid[2]=projection;
                    if(projection!=0) error=projection;
                }
                fluid[0]=fluid[0]|error;
            }
        }
        return;
    }
    if(p.stage==8)
    {
        // Never read and atomically set the same status in one dispatch.
        // The update writes [2]; this one group propagates it to [0].
        if(i==0 && fluid[2]!=0) reject(0,fluid[2]);
        return;
    }
    if(p.stage==5)
    {
        if(i==0 && fluid[1]!=0) reject(0,fluid[1]);
        return;
    }
    uint n=p.n,live=metadata[0],span=n*p.limit;
    uint base=4+4*p.groups,tmp=base+8*n;
    if(p.stage>=3 && p.stage!=6 && p.stage!=9) { updateParticle(i,live); return; }
    if(p.stage==0 || p.stage==9)
    {
        if(fluid[0]!=0 || live>n)
        {
            if(i==0) reject(2,fluid[0]!=0?fluid[0]:65536);
            return;
        }
        if(i>=live) return;
        uint phase=phaseAt(i);
        // Density's existing dispatch barriers publish the phase reduction.
        // The external-table path must still read and check explicit impulses.
        if(p.implicitFluidForces!=0 && fluid[3]==0 && (phase&0x400000u)!=0)
            solve<1>(i,live,span,base,tmp,phase);
        else
            solve<0>(i,live,span,base,tmp,phase);
        return;
    }
    uint src=tmp+4*n+4*i;
    uint3 xyz;
    if(p.stage==1 || p.stage==6)
    {
        if(fluid[2]!=0) { if(i==0) reject(0,fluid[2]); return; }
        if(i>=live) return;
        float4 j=loadFluid(tmp+4*i);
        float scale=1.0f/max(j.w*p.relaxation,1.0f);
        float3 accumulated=fma(j.xyz,scale.xxx,loadState(12*n+4*i).xyz);
        if(!all(isfinite(accumulated))) { reject(0,16777216); return; }
        xyz=asuint(accumulated);
        if(p.stage==1)
        {
            fluid[src]=xyz.x; fluid[src+1]=xyz.y; fluid[src+2]=xyz.z;
            return;
        }
        // Stage 6 is private. Never read [0] here: another invocation
        // may concurrently report an invalid accumulator in that word.
    }
    else
    {
        if(fluid[0]!=0 || i>=live) return;
        xyz=uint3(fluid[src],fluid[src+1],fluid[src+2]);
    }
    uint dst=12*n+4*i;
#if defined(PX_PARTICLE_VECTOR_STATE)
    state[dst>>2]=uint4(xyz,0u);
#else
    state[dst]=xyz.x; state[dst+1]=xyz.y; state[dst+2]=xyz.z;
    state[dst+3]=0;
#endif
    uint count=contacts[3*span+i];
    uint first=fluid[src+3];
    for(uint k=first;k<count;++k)
    {
        uint slot=k*live+i;
        contacts[2*slot]=fluid[tmp+8*n+2*slot];
        contacts[2*slot+1]=fluid[tmp+8*n+2*slot+1];
    }
}
#endif
