// SPDX-License-Identifier: Apache-2.0
// Stable LSD sort. A tile uses four explicit 32-bit masks per digit.
// Mask words are data, independent of the native subgroup width.
struct Push { uint n,hash,cells,tiles,width,stage,pass,diffuse,splitScan; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<float4> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> metadata;
[[vk::binding(2,0)]] StructuredBuffer<uint> work;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> dst;
groupshared uint sharedWords[128];

uint keyAt(uint i,uint live)
{
    if(p.pass==0) return i<live?work[p.hash+i]:0xffffffff;
    return dst[((p.pass&1)!=0?0:18*p.n)+i];
}

void scan(uint lane,uint digit)
{
    // Small jobs scan the entire digit-major table. Large jobs scan each
    // digit independently, then add its global base during scatter.
    uint length=p.splitScan!=0?p.tiles:16*p.tiles;
    uint span=(length+127)/128;
    uint first=lane*span,last=min(first+span,length);
    uint sum=0;
    uint base=2*p.n+digit*p.tiles;
    for(uint i=first;i<last;++i) sum+=dst[base+i];
    sharedWords[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    for(uint d=1;d<128;d*=2)
    {
        uint add=0;
        if(lane>=d) add=sharedWords[lane-d];
        GroupMemoryBarrierWithGroupSync();
        sharedWords[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    if(p.splitScan!=0 && lane==127)
        dst[2*p.n+16*p.tiles+digit]=sharedWords[lane];
    uint cursor=sharedWords[lane]-sum;
    for(uint j=first;j<last;++j)
    {
        uint advance=dst[base+j];
        dst[base+j]=cursor;
        cursor+=advance;
    }
}

void putVector(uint i,float4 v)
{
    uint4 u=asuint(v);
    dst[i]=u.x; dst[i+1]=u.y; dst[i+2]=u.z; dst[i+3]=u.w;
}

[numthreads(128,1,1)]
void main(uint3 group : SV_GroupID,uint lane : SV_GroupIndex)
{
    if(work[0]!=0) return;
    uint tile=group.y*p.width+group.x;
    uint i=tile*128+lane;
    uint n=p.n,live=metadata[0];
    if(p.stage==1) { scan(lane,tile); return; }
    if(p.stage==3)
    {
        if(i<p.cells)
        {
            dst[20*n+i]=0xffffffff;
            dst[20*n+p.cells+i]=0xffffffff;
        }
        if(i<n)
        {
            uint first=i>=live?0:(p.diffuse!=0?12:16);
            for(uint k=first;k<16;k+=4)
                for(uint j=0;j<4;++j) dst[k*n+4*i+j]=0xffffffff;
            if(i>=live || p.diffuse!=0) dst[16*n+i]=0xffffffff;
            if(i>=live) dst[17*n+i]=0xffffffff;
        }
        return;
    }
    if(p.stage==4)
    {
        if(i>=live) return;
        uint key=dst[18*n+i],src=dst[19*n+i];
        if(i==0) dst[20*n+key]=i;
        else if(dst[18*n+i-1]!=key) dst[20*n+key]=i;
        if(i+1==live) dst[20*n+p.cells+key]=i+1;
        else if(dst[18*n+i+1]!=key) dst[20*n+p.cells+key]=i+1;
        dst[17*n+src]=i;
        float4 pos=state[src],origin=state[2*n+src];
        putVector(4*i,pos);
        putVector(4*(n+i),state[n+src]);
        putVector(4*(2*n+i),origin);
        if(p.diffuse==0)
        {
            putVector(4*(3*n+i),float4(pos.xyz-origin.xyz,pos.w));
            dst[16*n+i]=metadata[1+src];
        }
        return;
    }
    if(tile>=p.tiles) return;
    uint key=0,digit=0;
    if(i<n)
    {
        key=keyAt(i,live);
        digit=(key>>(4*p.pass))&15;
    }
    if(lane<64) sharedWords[lane]=0;
    if(p.stage==2 && p.splitScan!=0 && lane<16)
    {
        // The scan-to-scatter barrier published all 16 totals. The mask
        // occupies only words [0,64), so reuse the remaining shared area.
        uint prefix=0;
        for(uint d=0;d<lane;++d) prefix+=dst[2*n+16*p.tiles+d];
        sharedWords[64+lane]=prefix;
    }
    GroupMemoryBarrierWithGroupSync();
    uint bit=1u<<(lane&31);
    uint word=lane>>5;
    if(i<n)
    {
        uint old;
        InterlockedOr(sharedWords[4*digit+word],bit,old);
    }
    GroupMemoryBarrierWithGroupSync();
    if(p.stage==0)
    {
        if(lane<16)
        {
            uint total=0;
            for(uint m=0;m<4;++m) total+=countbits(sharedWords[4*lane+m]);
            dst[2*n+lane*p.tiles+tile]=total;
        }
    }
    else if(i<n)
    {
        uint rank=dst[2*n+digit*p.tiles+tile]+countbits(sharedWords[4*digit+word]&(bit-1));
        if(p.splitScan!=0) rank+=sharedWords[64+digit];
        for(uint m=0;m<word;++m) rank+=countbits(sharedWords[4*digit+m]);
        uint outBase=(p.pass&1)!=0?18*n:0;
        uint src=i;
        if(p.pass!=0) src=dst[((p.pass&1)!=0?0:18*n)+n+i];
        dst[outBase+rank]=key;
        dst[outBase+n+rank]=src;
    }
}
