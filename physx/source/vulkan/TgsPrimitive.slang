// SPDX-License-Identifier: Apache-2.0
// A contiguous subset of compact manifolds is assigned exclusive point slots per
// entry. Manager IDs can be arbitrarily permuted without scattering writes.
struct Params {
    uint first,count,pointStart,pairs;
    uint bodies,entries,frameStatus,rowSize;
    uint stage,compactForces,forceBase,forceCount,pointLimit;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> contacts;
[[vk::binding(1,0)]] StructuredBuffer<uint> upstream;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> source;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+p.rowSize*tid.y;
    if(id>=p.entries) return;
    uint m=p.bodies*8+id*7;
    if(id<p.first || id-p.first>=p.count) {
        if(p.stage==0) {
            // Other buckets may share this source, but may not reference
            // point slots about to be filled by the primitive producer.
            uint start=source[m+2].x,n=source[m+1].w;
            if(n!=0 && start<p.pointStart+p.pointLimit*p.count &&
               (start>=p.pointStart || n>p.pointStart-start)) InterlockedOr(status[0],65536u);
        }
        return;
    }
    id-=p.first;
    uint manager=source[m+6].w;
    if(p.stage==0) {
        if(upstream[0]!=0 || manager>=p.pairs) {
            InterlockedOr(status[0],65536u);
            return;
        }
        uint n=contacts[manager*6+4].w;
        if(p.compactForces!=0) {
            uint loc=8+6*p.pairs+4*manager;
            uint patch=upstream[loc],start=upstream[loc+1];
            if(upstream[1]!=p.pairs || upstream[4]>p.pairs || patch>=upstream[4] ||
               upstream[loc+2]!=contacts[manager*6+5].x || upstream[loc+3]!=n ||
               upstream[5]>p.forceCount-p.forceBase || start>upstream[5] || n>upstream[5]-start)
                InterlockedOr(status[0],65536u);
            else if(upstream[8+4*p.pairs+2*patch]!=manager || upstream[9+4*p.pairs+2*patch]!=start)
                InterlockedOr(status[0],65536u);
        }
        uint mask=1u<<(manager%32),old;
        InterlockedOr(status[p.frameStatus-1-manager/32],mask,old);
        // Only touching managers belong in the active partition plan.
        if((old&mask)!=0 || n==0 || n>p.pointLimit || (source[m].w&2)!=0) InterlockedOr(status[0],65536u);
        return;
    }
    if(id==0) status[p.frameStatus]=status[0];
    if(status[0]!=0) return;
    uint k=manager*6;
    uint4 meta=contacts[k+4];
    uint start=p.pointStart+p.pointLimit*id;
    uint pt=p.bodies*8+p.entries*7+2*start;
    // Keep work-unit force-threshold and strong-friction flags, rest
    // distance, dominance scales, torsion, history and writeback offsets.
    uint flags=source[m].w&5u;
    if((meta.z&1)!=0) flags|=8u;
    source[m].w=flags|(meta.z&16u);
    source[m+1].w=meta.w;
    source[m+2].x=start;
    source[m+3]=contacts[k+2];
    source[m+4].yzw=contacts[k+3].xyz;
    if(p.compactForces!=0) source[m+6].z=p.forceBase+upstream[9+6*p.pairs+4*manager];
    for(uint j=0;j<meta.w;++j) {
        source[pt+2*j]=contacts[j<2 ? k+j : 6*p.pairs+4*manager+j-2];
        source[pt+2*j+1]=uint4(0,0,0,0x7f7fffffu);
    }
}
