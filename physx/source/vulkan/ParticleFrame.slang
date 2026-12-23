// SPDX-License-Identifier: Apache-2.0
// Step, velocity mixing and final scatter have independent commit points.
// Work holds the sticky status, per-stage error word and velocity corrections.
struct Push
{
    uint n,groups,materials,stride,flags,row,stage,locks;
    float dt,invTotalDt,velocityScale,maxVelocity,gx,gy,gz,epsilon;
    uint corrections;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> grid;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> work;

float dot3(float3 a)
{
    return fma(a.z,a.z,fma(a.x,a.x,a.y*a.y));
}
void fail(uint error)
{
    uint prior;
    InterlockedOr(work[1],error,prior);
}
float4 loadGrid(uint index)
{
    uint a=4*index;
    return asfloat(uint4(grid[a],grid[a+1],grid[a+2],grid[a+3]));
}
void saveGrid(uint index,float4 value)
{
    uint a=4*index;
    uint4 r=asuint(value);
    grid[a]=r.x; grid[a+1]=r.y; grid[a+2]=r.z; grid[a+3]=r.w;
}

void stepParticle(uint i,bool publish)
{
    uint n=p.n;
    bool first=(p.flags&1)!=0;
    float4 pos=loadGrid((first?2*n:0)+i);
    if(pos.w==0.0f) return;
    float4 v=loadGrid(n+i);
    bool forces=(p.flags&2)!=0;
    bool changed=forces;
    if(forces)
    {
        uint group=grid[16*n+i]&0xfffffu;
        if(group>=p.groups) { fail(2); return; }
        uint mi=metadata[1+n+group];
        if(mi>=p.materials) { fail(2); return; }
        uint material=1+n+p.groups+mi*p.stride;
        float rate=asfloat(metadata[material+1]);
        float scale=asfloat(metadata[material+3]);
        if(!isfinite(rate) || !isfinite(scale) || rate<0.0f) { fail(4); return; }
        float damping=1.0f-min(1.0f,rate*p.dt);
        float3 g=float3(p.gx,p.gy,p.gz)*scale;
        v.xyz=fma(g,p.dt.xxx,v.xyz)*damping;
    }
    float speed2=dot3(v.xyz);
    if(speed2>p.maxVelocity*p.maxVelocity)
    {
        precise float3 unit=v.xyz*rsqrt(speed2);
        precise float3 clamped=unit*p.maxVelocity;
        v.xyz=clamped;
        changed=true;
    }
    float3 previous=first?float3(0.0f):loadGrid(3*n+i).xyz;
    float3 delta=fma(v.xyz,p.dt.xxx,previous);
    pos.xyz=fma(v.xyz,p.dt.xxx,pos.xyz);
    if(!all(isfinite(pos)) || pos.w<0.0f || !all(isfinite(delta)) || !isfinite(speed2))
    { fail(8); return; }
    if(!publish) return;
    saveGrid(i,pos);
    if(changed) saveGrid(n+i,float4(v.xyz,pos.w));
    saveGrid(3*n+i,float4(delta,pos.w));
}
void mixVelocity(uint i,bool publish)
{
    float4 v=loadGrid(p.n+i);
    if(v.w==0.0f) return;
    float3 projected=loadGrid(3*p.n+i).xyz*p.invTotalDt;
    float old2=dot3(v.xyz),new2=dot3(projected);
    if(!isfinite(old2) || !isfinite(new2)) { fail(16); return; }
    if(old2<=new2) return;
    precise float3 remainder=projected*(1.0f-p.velocityScale);
    v.xyz=fma(v.xyz,p.velocityScale.xxx,remainder);
    if(!all(isfinite(v))) { fail(16); return; }
    if(publish) saveGrid(p.n+i,v);
}
void integrate(uint i,uint live,bool publish)
{
    uint n=p.n,src=grid[19*n+i];
    if(src>=live) { fail(32); return; }
    // Verify the inverse as well. A duplicate destination would race.
    if(grid[17*n+src]!=i) { fail(32); return; }
    float4 origin=loadGrid(2*n+i);
    float d2=dot3(loadGrid(3*n+i).xyz);
    bool locked=d2<=p.epsilon;
    float4 pos=locked?origin:loadGrid(i);
    if(!all(isfinite(pos)) || !isfinite(d2) || pos.w<0.0f) { fail(64); return; }
    if(pos.w==0.0f) return;
    uint offset=p.corrections+4*i;
    float4 j=asfloat(uint4(work[offset],work[offset+1],work[offset+2],work[offset+3]));
    float3 v=fma(j.xyz,(1.0f/max(j.w,1.0f)).xxx,loadGrid(n+i).xyz);
    float limit=locked?0.0f:p.maxVelocity;
    float speed2=dot3(v);
    if(!all(isfinite(j)) || !isfinite(speed2)) { fail(128); return; }
    if(speed2>limit*limit) v*=limit*rsqrt(speed2);
    for(uint k=0;k<3;++k)
    {
        if((p.locks&(1u<<k))==0) continue;
        pos[k]=origin[k];
        v[k]=0.0f;
    }
    if(!all(isfinite(pos)) || !all(isfinite(v))) { fail(128); return; }
    if(!publish) return;
    state[src]=pos;
    state[n+src]=float4(v,0.0f);
    for(uint jword=0;jword<4;++jword) work[offset+jword]=0;
}
[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+p.row*id.y,live=metadata[0];
    bool publish=(p.stage&1)!=0;
    if(publish)
    {
        if(work[1]!=0)
        {
            if(i==0) { uint old; InterlockedOr(work[0],work[1],old); }
            return;
        }
    }
    if(work[0]!=0) return;
    if(live>p.n) { if(i==0) fail(1); return; }
    if(i>=live) return;
    if(p.stage<2) stepParticle(i,publish);
    else if(p.stage<4) mixVelocity(i,publish);
    else integrate(i,live,publish);
}
