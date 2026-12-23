// SPDX-License-Identifier: Apache-2.0
// Bind ordered primary particles and fluid scratch for classification and
// scatter. Rebind the first two arrays to user storage only for publication.
struct Push
{
    uint stage,width,n,d;
    uint x,y,z,potentials;
    uint activeCount,source,first,oldCount;
    uint outputBase,limit,index,scratch;
    float cell,radius,dt,rest;
    float gx,gy,gz,maxSpeed;
    float threshold,lifetime,air,bubble;
    float buoyancy,kinetic,pressure,divergence;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> grid;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> fluid;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> state;
// Prediction error, diffuse error, publication status, reserved. Then
// 1024 random values, one count per buffer, ranks, birth lifetimes, tiles.
[[vk::binding(3,0)]] RWStructuredBuffer<uint> work;
groupshared uint scan[128];

void fail()
{
    uint prior;
    InterlockedOr(work[1],0x20000000u,prior);
}
float3 load3(uint i)
{
    uint k=4*i;
    return asfloat(uint3(grid[k],grid[k+1],grid[k+2]));
}
float norm2(float3 v)
{
    precise float yy=v.y*v.y;
    return fma(v.z,v.z,fma(v.x,v.x,yy));
}
void makeRandom(uint i)
{
    // Jump ahead i+1 applications of Cm::BasicRandom by composing
    // affine maps modulo 2^32. The reference Release build cancels the two 0.5 shifts.
    uint value=42u,a=2147001325u,b=715136305u;
    for(uint steps=i+1;steps!=0;steps>>=1)
    {
        if((steps&1)!=0) value=a*value+b;
        b*=a+1;
        a*=a;
    }
    work[4+i]=asuint(float(value)*(1.0f/4294967296.0f));
}
float randomAt(uint i) { return asfloat(work[4+(i&1023)]); }

bool updateParticle(uint i)
{
    float4 predicted=state[i];
    float3 old=state[2*p.d+i].xyz;
    float life=max(0.0f,predicted.w-p.dt);
    if(life==0.0f) return false;
    float3 v=(predicted.xyz-old)*(1.0f/p.dt);
    uint3 dims=uint3(p.x,p.y,p.z);
    // One-way contacts may move the point beyond its prevalidated cell.
    float3 coord=floor(predicted.xyz/p.cell);
    if(!all(isfinite(coord)) || any(coord < -2147483648.0f) || any(coord >= 2147483648.0f))
    { fail(); return false; }
    uint3 cell=uint3(int3(coord));
    uint cells=p.x*p.y*p.z;
    uint neighbors=0;
    float3 sum=0.0f;
    float weights=0.0f;
    // 5.9.1 visits center, negative, positive offsets along x, y and z.
    uint slots=(p.stage&8)!=0?27u:1u;
    for(uint k=0;k<slots && neighbors<16;++k)
    {
        uint3 digit=uint3(k%3,(k/3)%3,k/9);
        uint3 delta=uint3(digit.x==1?0xffffffffu:digit.x/2,
                          digit.y==1?0xffffffffu:digit.y/2,digit.z==1?0xffffffffu:digit.z/2);
        uint3 q=(cell+delta)&(dims-1);
        uint hash=(q.z*p.y+q.y)*p.x+q.x;
        uint begin=grid[20*p.n+hash];
        if(begin==0xffffffffu) continue;
        uint end=grid[20*p.n+cells+hash];
        if(begin>end || end>p.n) { fail(); return false; }
        for(uint j=begin;j<end && neighbors<16;++j)
        {
            float d2=norm2(predicted.xyz-load3(j));
            if(d2>=p.radius*p.radius) continue;
            float w=fma(-sqrt(d2),1.0f/p.radius,1.0f);
            weights+=w;
            sum=fma(load3(p.n+j),w.xxx,sum);
            ++neighbors;
        }
    }
    float3 average=weights>0.0f?sum*(1.0f/weights):0.0f;
    float3 outV;
    if(neighbors<4) outV=v*fma(-p.air,p.dt,1.0f);
    else if(neighbors<8) outV=average;
    else
    {
        float3 gravity=float3(p.gx,p.gy,p.gz);
        float3 lifted=fma(-(1.0f+p.buoyancy)*gravity,p.dt.xxx,v);
        outV=fma(p.bubble.xxx,average-v,lifted);
    }
    float speed2=norm2(outV);
    if(speed2>0.0f)
    {
        // sm_86 computes length and normalization independently.
        precise float3 direction=outV*rsqrt(speed2);
        outV=min(sqrt(speed2),p.maxSpeed)*direction;
    }
    float3 pos=fma(outV-v,p.dt.xxx,predicted.xyz);
    if(!all(isfinite(pos)) || !all(isfinite(outV)) || !isfinite(speed2))
    { fail(); return false; }
    state[i]=float4(pos,life);
    state[p.d+i]=float4(outV,0.0f);
    return true;
}

bool emitParticle(uint j)
{
    uint sorted=grid[17*p.n+p.source+j];
    if(sorted>=p.n) { fail(); return false; }
    if((grid[16*p.n+sorted]&0x400000u)==0) return false;
    uint at=p.potentials+2*sorted;
    float2 potential=(p.stage&16)!=0?0.0f:asfloat(uint2(fluid[at],fluid[at+1]));
    float3 v=load3(p.n+sorted);
    float intensity=fma(p.kinetic,norm2(v),fma(-p.divergence,potential.x,p.pressure*potential.y));
    if(!isfinite(intensity)) { fail(); return false; }
    if(randomAt(sorted)*intensity<=p.threshold) return false;
    float scale=(p.threshold==0.0f?1.0f:min(intensity/p.threshold,1.0f))*randomAt(sorted+1);
    float life=fma(scale,p.lifetime-1.0f,1.0f);
    if(!isfinite(life)) { fail(); return false; }
    work[p.scratch+p.oldCount+p.activeCount+j]=asuint(life);
    return true;
}

uint tileBase() { return p.scratch+p.oldCount+2*p.activeCount; }
void classify(uint tile,uint lane,uint i)
{
    if(lane<4) scan[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    bool keep=false;
    if(work[0]==0 && fluid[0]==0 && p.limit!=0)
    {
        if(i<p.oldCount) keep=updateParticle(p.first+i);
        else if(i-p.oldCount<p.activeCount) keep=emitParticle(i-p.oldCount);
    }
    // These four words are shared memory, independent of hardware subgroup size.
    uint word=lane>>5,bit=1u<<(lane&31);
    if(keep) { uint prior; InterlockedOr(scan[word],bit,prior); }
    GroupMemoryBarrierWithGroupSync();
    if(i<p.oldCount+p.activeCount)
    {
        uint rank=countbits(scan[word]&(bit-1));
        for(uint j=0;j<word;++j) rank+=countbits(scan[j]);
        work[p.scratch+i]=keep?rank:0xffffffffu;
    }
    if(lane==0) work[tileBase()+tile]=countbits(scan[0])+countbits(scan[1])+countbits(scan[2])+countbits(scan[3]);
}

void offsets(uint lane)
{
    uint tiles=(p.oldCount+p.activeCount+127)/128;
    uint chunk=(tiles+127)/128;
    uint first=lane*chunk,end=min(first+chunk,tiles);
    uint total=0;
    for(uint j=first;j<end;++j) total+=work[tileBase()+j];
    scan[lane]=total;
    GroupMemoryBarrierWithGroupSync();
    for(uint step=1;step<128;step*=2)
    {
        uint add=lane>=step?scan[lane-step]:0;
        GroupMemoryBarrierWithGroupSync();
        scan[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==127) work[1028+p.index]=min(scan[lane],p.limit);
    uint prefix=scan[lane]-total;
    for(uint j=first;j<end;++j)
    {
        uint count=work[tileBase()+j];
        work[tileBase()+j]=prefix;
        prefix+=count;
    }
}

void scatter(uint tile,uint i)
{
    if(i>=p.oldCount+p.activeCount) return;
    uint rank=work[p.scratch+i];
    if(rank==0xffffffffu) return;
    uint dst=work[tileBase()+tile]+rank;
    if(dst>=p.limit) return;
    float4 pos,vel;
    if(i<p.oldCount)
    {
        pos=state[p.first+i];
        vel=state[p.d+p.first+i];
    }
    else
    {
        uint j=i-p.oldCount;
        uint s=grid[17*p.n+p.source+j];
        float3 r=float3(randomAt(s+1),randomAt(s+2),randomAt(s+3));
        float3 v=load3(p.n+s);
        float3 q=fma(-r.y*v,p.dt.xxx,load3(s));
        q=fma(r*p.rest,0.25f.xxx,q);
        if(!all(isfinite(q))) { fail(); return; }
        pos=float4(q,asfloat(work[p.scratch+p.oldCount+p.activeCount+j]));
        vel=float4(v,0.0f);
    }
    state[3*p.d+p.outputBase+dst]=pos;
    state[4*p.d+p.outputBase+dst]=vel;
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint tile=group.x+group.y*p.width;
    uint i=tile*128+lane;
    uint stage=p.stage&7;
    if(stage==0) { makeRandom(i); return; }
    if(stage==1)
    {
        if(tile<(p.oldCount+p.activeCount+127)/128) classify(tile,lane,i);
    }
    else if(stage==2) offsets(lane);
    else if(stage==3) scatter(tile,i);
    else if(stage==4)
    {
        if(i==0) { uint prior; InterlockedOr(fluid[0],work[0]|work[1],prior); }
    }
    else if(stage==5 && work[2]==0 && i<work[1028+p.index])
    {
        uint4 pos=asuint(state[3*p.d+p.outputBase+i]);
        uint4 vel=asuint(state[4*p.d+p.outputBase+i]);
        for(uint k=0;k<4;++k) { grid[4*i+k]=pos[k]; fluid[4*i+k]=vel[k]; }
    }
}
