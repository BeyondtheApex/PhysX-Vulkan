// SPDX-License-Identifier: Apache-2.0
// Group impulses by the pair of island nodes. Do not subtract large
// unrelated prefix sums, or use floating point atomics with unstable order.
struct Params {
    uint slots,bodies,entries,managers;
    uint jobs,firstForce,forceCount,width;
    uint stage,src,dst,run;
    float dt;
    uint manifoldBase;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> scene;
[[vk::binding(1,0)]] StructuredBuffer<uint4> source;
[[vk::binding(2,0)]] StructuredBuffer<float> forces;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> work;
static const uint none=0xffffffffu;
groupshared uint4 tile[128];

uint4 reject(uint code,uint id)
{
    InterlockedOr(work[0].x,code);
    return uint4(none,none,id,0);
}
uint4 gather(uint id)
{
    uint slot=1+2*p.jobs+id;
    uint4 job=work[slot];
    // 128 patches with six contacts and one optional average each can
    // regenerate a distinct patch for every point.
    if(job.x>=p.entries || job.y==0 || job.y>896 || job.y>p.entries-job.x ||
       job.z>=p.managers || job.w>1) return reject(1,id);
    uint first=p.manifoldBase+7*job.x;
    uint2 ids=source[first].xy;
    if(any(ids>=p.bodies) || ids.x==ids.y) return reject(2,id);
    uint4 a=scene[p.slots+ids.x*2],b=scene[p.slots+ids.y*2];
    if(a.x==b.x || (a.x==none)!=(ids.x==0) || (b.x==none)!=(ids.y==0) ||
       !isfinite(asfloat(a.z)) || !isfinite(asfloat(b.z)) ||
       asfloat(a.z)<0 || asfloat(b.z)<0) return reject(2,id);
    float limit=min(asfloat(a.z),asfloat(b.z));
    precise float impulse=0;
    for(uint j=0;j<job.y;j++) {
        uint m=first+7*j;
        uint start=source[m+6].z,count=source[m+1].w;
        if(any(source[m].xy!=ids) || (source[m].w&1)==0 || count==0 || count>7 ||
           start>=p.forceCount || count>p.forceCount-start) return reject(4,id);
        precise float patchSum=0;
        for(uint k=0;k<count;k++) {
            float f=forces[p.firstForce+start+k];
            if(f<0 || !isfinite(f)) return reject(8,id);
            patchSum+=f;
        }
        impulse+=patchSum;
    }
    if(!isfinite(impulse)) return reject(8,id);
    work[slot]=uint4(job.z,job.w,asuint(limit),0);
    return uint4(min(a.x,b.x),max(a.x,b.x),id,asuint(impulse));
}

bool before(uint4 a,uint4 b)
{
    return a.x!=b.x ? a.x<b.x : a.y!=b.y ? a.y<b.y : a.z<b.z;
}
void sortTile(uint id,uint lane)
{
    uint4 key=uint4(none);
    if(id<p.jobs) key=gather(id);
    for(uint span=2;span<=128;span*=2) {
        for(uint step=span/2;step>0;step/=2) {
            tile[lane]=key;
            GroupMemoryBarrierWithGroupSync();
            uint4 peer=tile[lane^step];
            GroupMemoryBarrierWithGroupSync();
            bool takeMin=((lane&span)==0)==((lane&step)==0);
            if(takeMin ? before(peer,key) : before(key,peer)) key=peer;
        }
    }
    if(id<p.jobs) work[p.dst+id]=key;
}
// Each item owns a unique position in the merged run. Its original job
// index breaks equal-key ties across workgroups and dispatch boundaries.
void mergeRuns(uint id)
{
    uint4 key=work[p.src+id];
    uint base=id&~(2*p.run-1);
    uint peer=base+((id&p.run)==0 ? p.run : 0);
    uint lo=peer,hi=min(p.jobs,peer+p.run);
    while(lo<hi) {
        uint mid=lo+(hi-lo)/2;
        if(before(work[p.src+mid],key)) lo=mid+1;
        else hi=mid;
    }
    work[p.dst+base+(id&(p.run-1))+(lo-peer)]=key;
}

void publish(uint id)
{
    uint4 key=work[p.src+id];
    if(key.x==none) return;
    if(id>0 && all(work[p.src+id-1].xy==key.xy)) return;
    // One owner per distinct node pair. A mesh's multiple contact patches
    // contribute to the total but the SDK sees a single shape interaction.
    precise float total=0;
    uint end=id;
    while(end<p.jobs) {
        uint4 item=work[p.src+end];
        if(any(item.xy!=key.xy)) break;
        total+=asfloat(item.w);
        end++;
    }
    if(!isfinite(total)) { InterlockedOr(work[0].x,8u); return; }
    for(uint j=id;j<end;j++) {
        uint4 item=work[p.src+j];
        uint4 job=work[1+2*p.jobs+item.z];
        float limit=asfloat(job.z);
        precise float bound=limit*p.dt;
        bool above=asfloat(item.w)!=0 && job.z!=0x7f7fffffu && total>bound;
        if(!above && job.y==0) continue;
        uint rank;
        InterlockedAdd(work[0].y,1u,rank);
        work[1+2*rank]=uint4(job.x,key.xy,uint(above));
        work[2+2*rank]=uint4(item.w,job.z,above ? asuint(total) : 0u,0);
    }
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint id=tid.x+tid.y*p.width;
    if(p.stage==0) sortTile(id,lane);
    else if(id<p.jobs) {
        if(p.stage==1) mergeRuns(id);
        else publish(id);
    }
}
