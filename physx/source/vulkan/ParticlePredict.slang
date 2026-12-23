// SPDX-License-Identifier: Apache-2.0
struct Push
{
    uint capacity,groups,materials,materialStride;
    uint x,y,z,flags;
    float gx,gy,gz,dt;
    float cell;
    uint row,stage,rest;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> work;

void reject(uint error)
{
    if(p.stage==0) { uint prior; InterlockedOr(work[0],error,prior); }
}

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i=tid.x+p.row*tid.y;
    uint n=p.capacity;
    if(i>=n) return;
    if(p.stage!=0) { if(work[0]!=0) return; }
    uint live=metadata[0];
    if(live>n) { if(i==0) reject(1); return; }
    bool diffuse=(p.flags&4)!=0;
    uint counts=4+(diffuse?0:24*n);
    if(i>=live)
    {
        if(diffuse && p.stage!=0)
        {
            work[counts+n+i]=0xffffffff;
            work[counts+2*n+i]=i;
        }
        return;
    }
    float4 pos=state[i],v=state[n+i];
    if(!all(isfinite(pos)) || !all(isfinite(v.xyz))) { reject(2); return; }
    float scale=1.0f,damping=1.0f;
    if(!diffuse)
    {
        uint phase=metadata[1+i];
        uint group=phase&0xfffff;
        if(p.rest!=0)
        {
            if(p.rest==0xffffffff)
            {
                if((phase&0x200000)!=0) { reject(128); return; }
            }
            else
            {
                uint r=p.rest+4*i;
                float3 rp=asfloat(uint3(metadata[r],metadata[r+1],metadata[r+2]));
                if(!all(isfinite(rp))) { reject(256); return; }
            }
        }
        if(group>=p.groups) { reject(4); return; }
        uint material=metadata[1+n+group];
        if(material>=p.materials) { reject(8); return; }
        uint offset=1+n+p.groups+material*p.materialStride;
        float rate=asfloat(metadata[offset+1]);
        scale=asfloat(metadata[offset+3]);
        if(!isfinite(rate) || !isfinite(scale) || rate<0) { reject(16); return; }
        damping=1.0f-min(1.0f,rate*p.dt);
    }
    float3 g=float3(p.gx,p.gy,p.gz)*scale;
    float3 velocity=0.0f;
    float3 next=pos.xyz;
    if(diffuse || pos.w!=0.0f)
    {
        velocity=fma(g,p.dt.xxx,v.xyz)*damping;
        if(diffuse) next=fma(velocity,p.dt.xxx,pos.xyz);
        else
        {
            // The regular path rounds displacement before projecting by
            // the solver's step fraction. Preserve the resulting grid cell.
            precise float3 displacement=velocity*p.dt;
            precise float3 projected=pos.xyz+displacement*((p.flags&1)!=0?0.5f:1.0f);
            next=projected;
        }
    }
    float3 grid=floor(next/p.cell);
    if(!all(isfinite(grid)) || any(grid < -2147483648.0f) || any(grid >= 2147483648.0f) ||
       !all(isfinite(velocity))) { reject(32); return; }
    if(p.stage==0) return;

    uint3 cell=uint3(int3(grid))&(uint3(p.x,p.y,p.z)-1);
    work[counts+n+i]=(cell.z*p.y+cell.y)*p.x+cell.x;
    work[counts+2*n+i]=i;
    state[2*n+i]=pos;
    state[i]=float4(next,pos.w);
    if(diffuse || (p.flags&2)==0) state[n+i]=float4(velocity,pos.w);
    if(!diffuse || (p.flags&8)!=0) work[counts+i]=0;
    if(!diffuse)
    {
        state[3*n+i]=0.0f;
        for(uint k=0;k<12;++k)
        {
            uint j=4+2*(k*live+i);
            work[j]=0;
            work[j+1]=0;
        }
    }
}
