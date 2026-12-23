// SPDX-License-Identifier: Apache-2.0
// All offsets in reports/cache are uint32 words. Contact and patch
// indices in the location table are relative to their respective arrays.
struct Params
{
    uint first,count,pointStart,managers,manifoldBase,entries,frameStatus,rowSize,stage;
    uint forceBase,patches,points,patchBase,pointBase,forceOffset,cacheBase;
    uint claimBase,primitiveFirst,primitiveCount,linkStride,origins;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> reports;
[[vk::binding(1,0)]] RWStructuredBuffer<uint4> source;
[[vk::binding(2,0)]] StructuredBuffer<uint> cache;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

uint4 read4(uint k)
{
    return uint4(reports[k],reports[k+1],reports[k+2],reports[k+3]);
}
void fail() { InterlockedOr(status[0],65536u); }

void validate(uint i,uint m)
{
    if(p.linkStride==0 && i-p.primitiveFirst<p.primitiveCount) return;
    if(p.linkStride==0 && i-p.first>=p.count)
    {
        if((source[m].w&0x80000000u)!=0) return;
        uint first=source[m+2].x,n=source[m+1].w;
        if(n!=0 && first<p.pointStart+6*p.count && (first>=p.pointStart || n>p.pointStart-first)) fail();
        return;
    }
    uint4 route=source[m+1];
    uint3 expected=uint3(route.w,source[m+2].x,source[m+6].z);
    if(p.linkStride!=0)
    {
        expected=source[p.origins+i].yzw;
        if((source[m].w&~29u)!=0) { fail(); return; }
        InterlockedAdd(status[p.frameStatus],1);
    }
    uint slot=source[m+6].w,patch=route.z;
    if(any(read4(0)!=uint4(0,p.managers,p.patches,p.points)) ||
       slot>=p.managers || patch>=p.patches || (source[m].w&0x80000002u)!=0)
    {
        fail();
        return;
    }
    uint4 span=read4(4+8*slot),state=read4(8+8*slot);
    if(state.w!=route.y || ((state.x>>8)&255)!=span.z || (state.x&0x30000u)!=0x20000u ||
       any(uint3(span.z,span.w,span.y)!=expected) ||
       span.x>p.patches || span.z>p.patches-span.x || patch-span.x>=span.z ||
       span.y>p.points || span.w>p.points-span.y || span.z>128 || span.w>6*span.z)
    {
        fail();
        return;
    }
    uint base=p.patchBase+16*patch;
    uint packed=reports[base+11],start=packed&65535,n=(packed>>16)&255;
    if(n==0 || n>6 || start>span.w || n>span.w-start || (reports[base+12]&65535)!=0 ||
       (patch==span.x && start!=0) || (patch+1==span.x+span.z && start+n!=span.w))
    {
        fail();
        return;
    }
    if(patch!=span.x)
    {
        uint prev=reports[base-5];
        if((prev&65535)+((prev>>16)&255)!=start) { fail(); return; }
    }
    uint bit=1u<<(patch%32),old;
    InterlockedOr(status[p.claimBase+patch/32],bit,old);
    if((old&bit)!=0) fail();
}

// An entire manager can be absent (disabled response, no island edge
// or callback-owned data). A missing patch within a selected pair is a
// stale partition. At most five words cover a manager's 128 patch bits.
void checkSpan(uint m)
{
    uint slot=source[m+6].w;
    if(slot>=p.managers || any(read4(0)!=uint4(0,p.managers,p.patches,p.points))) return;
    uint4 span=read4(4+8*slot);
    if(span.x>p.patches || span.z>p.patches-span.x || span.z>128) return;
    uint end=span.x+span.z;
    for(uint i=span.x;i<end;)
    {
        uint n=min(end-i,32-i%32);
        uint mask=(0xffffffffu>>(32-n))<<(i%32);
        if((status[p.claimBase+i/32]&mask)!=mask) { fail(); return; }
        i+=n;
    }
}

void gather(uint id,uint m)
{
    uint patch=p.patchBase+16*source[m+1].z;
    uint4 material=read4(patch+8);
    uint flags=material.w>>24,n=(material.w>>16)&255;
    uint first=(p.linkStride!=0?source[p.origins+id].w:source[m+6].z)+(material.w&65535);
    uint start=p.pointStart+(p.linkStride!=0?p.linkStride:6)*id;
    uint dst=p.manifoldBase+p.entries*7+2*start;
    source[m].w=(source[m].w&5u)|((flags&1)!=0 ? 8u : 0u)|(flags&16u);
    source[m+1].w=n;
    source[m+2].x=start;
    source[m+3]=read4(patch+4);
    source[m+4].yzw=material.yxz;
    source[m+6].z=p.forceBase+first;
    for(uint j=0;j<n;++j)
    {
        source[dst+2*j]=read4(p.pointBase+4*(first+j));
        source[dst+2*j+1]=uint4(0,0,0,0x7f7fffffu);
    }
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+tid.y*p.rowSize;
    if(p.linkStride!=0)
    {
        if(id>=p.entries) return;
        if(p.stage==3 && id==0 && status[p.frameStatus]!=p.count) fail();
        uint kind=source[p.origins+id].x;
        if(kind!=2)
        {
            if(p.stage==0 && kind!=0 && (kind!=1 || p.primitiveCount==0)) fail();
            return;
        }
    }
    if(p.stage==0)
    {
        if(id<p.entries) validate(id,p.manifoldBase+id*7);
        return;
    }
    if(p.linkStride==0 && id>=p.count) return;
    uint m=p.manifoldBase+(p.first+id)*7;
    if(p.stage==3) { checkSpan(m); return; }
    if(p.linkStride==0 && p.stage==1 && id==0) status[p.frameStatus]=status[0];
    if(status[0]!=0) return;
    if(p.stage==1) gather(id,m);
    else
    {
        // TgsPrep has checked exclusive force ownership across all buckets.
        uint first=source[m+6].z;
        for(uint j=0;j<source[m+1].w;++j)
            reports[p.forceOffset+(first-p.forceBase)+j]=cache[p.cacheBase+first+j];
    }
}
