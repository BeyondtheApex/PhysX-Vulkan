// SPDX-License-Identifier: Apache-2.0
struct Push
{
    uint bodies,n,tets,m,jacobi,stage,row,flags;
    float gx,gy,gz,dt,step,invDt,velocityScale,wakeReset;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> data;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> current;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> next;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> work;

uint report(uint b) { return 2*p.n+p.m+b; }
uint tag(uint i) { return 1+2*p.n+i; }
uint4 startOf(uint b) { if(b==0) return 0; return data[3*(b-1)]; }
uint4 tet(uint t) { return data[3*p.bodies+p.n+t]; }
uint jacobiIndex(uint j)
{
    return data[3*p.bodies+p.n+p.tets+2*p.m+j/4][j%4];
}
void fail(uint code) { InterlockedOr(work[0].x,code); }
float norm2(float3 v) { return fma(v.z,v.z,fma(v.x,v.x,v.y*v.y)); }
void save(uint dst,float4 value)
{
    if(!all(isfinite(value))) fail(16);
    next[dst]=asuint(value);
}

// Only descriptor endpoints are required. In the motion passes each body
// gets 127 virtual slots after it, so a 128-lane tile never spans two
// volumes. No storage is allocated for the virtual gaps.
uint locate(uint index,uint field,uint padding)
{
    uint lo=0,hi=p.bodies;
    while(lo<hi)
    {
        uint mid=(lo+hi)/2;
        if(data[3*mid][field]+padding*mid<=index) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

void header(uint b)
{
    uint4 end=data[3*b],start=startOf(b);
    uint4 totals=uint4(p.n,p.tets,p.m,p.jacobi);
    uint flags=data[3*b+1].x;
    float3 material=asfloat(data[3*b+1].yzw);
    float3 sleep=asfloat(data[3*b+2].xyz);
    float wake=asfloat(current[report(b)].x);
    if(any(end>totals) || any(end<start) || end.x-start.x<4 || end.y==start.y || end.z==start.z ||
       end.w-start.w>end.x-start.x || (b+1==p.bodies && any(end!=totals)) ||
       (flags&~31u)!=0 || !all(isfinite(material)) || any(material<0) ||
       !all(isfinite(sleep)) || any(sleep<0) || !isfinite(wake) || wake<0)
    { fail(1); return; }
    next[report(b)]=uint4(asuint(wake),0,0,0);
}
void topology(uint i)
{
    if(i<p.tets)
    {
        uint rotation=report(p.bodies)+i;
        if((p.flags&4)!=0) next[rotation]=current[rotation];
        uint b=locate(i,1,0);
        uint4 ids=tet(i);
        if(any(ids>=data[3*b].x-startOf(b).x) || any(ids.xxx==ids.yzw) ||
           ids.y==ids.z || ids.y==ids.w || ids.z==ids.w) fail(2);
    }
    if(i<p.jacobi)
    {
        uint b=locate(i,3,0);
        uint start=startOf(b).x;
        uint local=jacobiIndex(i);
        if(local>=data[3*b].x-start) { fail(4); return; }
        uint prior;
        InterlockedOr(work[tag(start+local)].y,1,prior);
        if(prior!=0) fail(4);
    }
}

float3 forces(float3 v,uint b,float dt)
{
    if((data[3*b+1].x&8)==0) v=fma(float3(p.gx,p.gy,p.gz),dt.xxx,v);
    float damping=asfloat(data[3*b+1].y);
    return v*(1.f-min(dt*damping,1.f));
}
float3 clampSpeed(float3 v,uint b)
{
    float limit=asfloat(data[3*b+1].z);
    float s=norm2(v);
    if(!isfinite(s)) fail(16);
    if(limit*limit<s) v*=limit/sqrt(s);
    return v;
}
uint predict(uint i,uint b)
{
    uint flags=data[3*b+1].x;
    float4 x=asfloat(current[i]),v=asfloat(current[p.n+i]);
    if(!all(isfinite(x)) || !all(isfinite(v)) || x.w<0) { fail(8); return 0; }
    float4 goal=asfloat(data[3*p.bodies+i]);
    bool targets=(flags&4)!=0;
    float4 d=float4(0,0,0,x.w);
    if((flags&1)!=0)
    {
        // Without a target the upstream kinematic pass leaves the
        // freshly reset displacement buffer untouched, including w.
        if(!targets) d=0;
        else
        {
            d.xyz=goal.xyz-x.xyz;
            x=goal;
            v=float4(fma(d.xyz,p.invDt.xxx,v.xyz),0);
        }
    }
    else
    {
        float3 speed=0;
        if((flags&2)!=0 && targets && goal.w==0)
        {
            speed=(goal.xyz-x.xyz)*p.invDt;
            x.w=0;
        }
        else if(x.w!=0)
        {
            speed=v.xyz;
            if((p.flags&2)==0) speed=forces(speed,b,p.dt);
        }
        speed=clampSpeed(speed,b);
        v=float4(speed,x.w);
        d.w=x.w;
        if((p.flags&1)==0)
        {
            d.xyz=speed*p.dt;
            x.xyz=fma(speed,p.dt.xxx,x.xyz);
        }
    }
    if(targets && (flags&3)!=0 && !isfinite(goal.w)) fail(8);
    if(!all(isfinite(d)) || x.w<0) fail(16);
    work[1+i]=asuint(d);
    work[tag(i)].x=b;
    save(i,x);
    save(p.n+i,v);
    if((flags&16)==0 || (flags&5)==1) return 0;
    float s=norm2(v.xyz);
    if(!isfinite(s)) fail(16);
    return asuint(s);
}
void stepVertex(uint i)
{
    uint b=work[tag(i)].x;
    float4 x=asfloat(next[i]),v=asfloat(next[p.n+i]);
    float4 d=asfloat(work[1+i]);
    if((p.flags&2)!=0)
    {
        if(x.w!=0) v.xyz=forces(v.xyz,b,p.step);
        v.xyz=clampSpeed(v.xyz,b);
        save(p.n+i,v);
    }
    save(i,float4(fma(v.xyz,p.step.xxx,x.xyz),x.w));
    d=float4(fma(v.xyz,p.step.xxx,d.xyz),x.w);
    if(!all(isfinite(d))) fail(16);
    work[1+i]=asuint(d);
}
void correct(uint index,bool deformation)
{
    uint i=index;
    float scale=1;
    if(deformation)
    {
        uint b=locate(index,3,0);
        i=startOf(b).x+jacobiIndex(index);
        scale=asfloat(data[3*b+1].w);
    }
    uint src=1+p.n+i;
    float4 correction=asfloat(work[src]);
    if(!all(isfinite(correction)) || correction.w<0) { fail(32); return; }
    if(!deformation) scale=1.f/max(1.f,correction.w);
    precise float3 dx=correction.xyz*scale;
    float4 x=asfloat(next[i]),v=asfloat(next[p.n+i]),d=asfloat(work[1+i]);
    save(i,float4(x.xyz+dx,x.w));
    save(p.n+i,float4(fma(dx,(1.f/p.step).xxx,v.xyz),v.w));
    d.xyz+=dx;
    if(!all(isfinite(d))) fail(16);
    work[1+i]=asuint(d);
    work[src]=0;
}
void embed(uint i)
{
    uint b=locate(i,2,0);
    uint4 start=startOf(b);
    uint at=3*p.bodies+p.n+p.tets+i;
    uint local=data[at].x;
    float4 w=asfloat(data[at+p.m]);
    if(local>=data[3*b].y-start.y || !all(isfinite(w))) { fail(64); return; }
    uint4 ids=tet(start.y+local)+start.x;
    float4 pos=asfloat(next[ids.y])*w.y;
    pos=fma(asfloat(next[ids.x]),w.xxxx,pos);
    pos=fma(asfloat(next[ids.z]),w.zzzz,pos);
    save(2*p.n+i,fma(asfloat(next[ids.w]),w.wwww,pos));
}
uint settle(uint i,uint b)
{
    float4 pos=asfloat(next[i]);
    float4 v=asfloat(next[p.n+i]);
    float3 d=asfloat(work[1+i].xyz);
    if(!all(isfinite(pos)) || !all(isfinite(v)) || !all(isfinite(d)) || pos.w<0) fail(16);
    if(pos.w==0) return 0;
    float3 params=asfloat(data[3*b+2].xyz);
    float2 threshold=params.xy*p.dt;
    float q=norm2(d);
    float3 avg=d*p.invDt;
    if(!isfinite(q) || !all(isfinite(avg))) fail(16);
    bool slow=q<threshold.x*threshold.x;
    float damp=slow?1.f-min(1.f,params.z*p.dt):1.f;
    if((p.flags&3)==1 && norm2(avg)<norm2(v.xyz))
    {
        precise float3 scaledVelocity=v.xyz*p.velocityScale;
        v.xyz=fma(avg,(1.f-p.velocityScale).xxx,scaledVelocity);
    }
    save(p.n+i,float4(damp*v.xyz,v.w));
    return uint(!slow || q>=threshold.y*threshold.y);
}
void sleepBody(uint b)
{
    uint at=report(b);
    uint4 info=next[at];
    float prior=asfloat(info.x);
    float wake=info.z!=0?p.wakeReset:max(0.f,prior-p.dt);
    info.x=asuint(wake);
    info.w=uint((prior>0)!=(wake>0));
    if(info.w!=0) InterlockedOr(work[1+3*p.n+2*p.tets+b/128][(b/32)%4],1u<<(b%32));
    next[at]=info;
}

// Optional scene scratch has two extra uint4 rows beyond the solver.
// Bounds refer to the predicted mesh at broad phase, before projection.
uint boundStart()
{
    uint count,stride;
    work.GetDimensions(count,stride);
    return count-2;
}
// Order finite IEEE floats as unsigned integer keys.
uint boundKey(float x)
{
    uint u=asuint(x);
    return u^((u&0x80000000u)!=0?0xffffffffu:0x80000000u);
}
uint boundValue(uint u)
{
    return u^((u&0x80000000u)!=0?0x80000000u:0xffffffffu);
}
groupshared uint lower[3],upper[3];
void boundsGroup(uint i,uint lane)
{
    if(lane<3) { lower[lane]=0xffffffffu; upper[lane]=0; }
    GroupMemoryBarrierWithGroupSync();
    if(i<p.m)
    {
        float3 x=asfloat(next[2*p.n+i].xyz);
        if(!all(isfinite(x))) fail(16);
        [unroll] for(uint k=0;k<3;++k)
        {
            uint v=boundKey(x[k]);
            InterlockedMin(lower[k],v);
            InterlockedMax(upper[k],v);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if(lane<3)
    {
        InterlockedMin(work[boundStart()][lane],lower[lane]);
        InterlockedMax(work[boundStart()+1][lane],upper[lane]);
    }
}
void summary()
{
    uint at=boundStart();
    uint4 lo=work[at],hi=work[at+1];
    work[at]=uint4(boundValue(lo.x),boundValue(lo.y),boundValue(lo.z),0);
    work[at+1]=uint4(boundValue(hi.x),boundValue(hi.y),boundValue(hi.z),0);
}

groupshared uint owner,maximum,status;
[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint base=group.y*p.row+128*group.x;
    uint i=base+lane;
    if(p.stage==10) { boundsGroup(i,lane); return; }
    if(p.stage==11) { if(i==0) summary(); return; }
    if(p.stage==2 || p.stage==7)
    {
        if(lane==0)
        {
            uint error;
            InterlockedOr(work[0].x,0,error);
            owner=error==0?locate(base,0,127):p.bodies;
            maximum=0;
        }
        GroupMemoryBarrierWithGroupSync();
        uint b=owner;
        if(b>=p.bodies) return;
        uint j=i-127*b;
        if(j>=startOf(b).x && j<data[3*b].x)
        {
            uint value;
            if(p.stage==2) value=predict(j,b);
            else value=settle(j,b);
            if(value!=0) InterlockedMax(maximum,value);
        }
        GroupMemoryBarrierWithGroupSync();
        if(lane==0 && maximum!=0)
        {
            if(p.stage==2)
            {
                float offset=sqrt(asfloat(maximum))*p.dt;
                if(!isfinite(offset)) fail(16);
                else InterlockedMax(next[report(b)].y,asuint(offset));
            }
            else InterlockedOr(next[report(b)].z,1u);
        }
        return;
    }
    if(lane==0)
    {
        uint error;
        InterlockedOr(work[0].x,0,error);
        status=error;
    }
    GroupMemoryBarrierWithGroupSync();
    if(status!=0) return;
    if(p.stage==0 && i<p.bodies) header(i);
    if(p.stage==1) topology(i);
    if(p.stage==3 && i<p.n) stepVertex(i);
    if(p.stage==4 && i<p.n) correct(i,false);
    if(p.stage==5 && i<p.jacobi) correct(i,true);
    if(p.stage==6 && i<p.m) embed(i);
    if(p.stage==8 && i<p.bodies) sleepBody(i);
    if(p.stage==9 && i<report(p.bodies)+((p.flags&4)!=0?p.tets:0)) current[i]=next[i];
}
