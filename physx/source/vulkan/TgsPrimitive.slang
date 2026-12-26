// SPDX-License-Identifier: Apache-2.0
// A contiguous subset of compact manifolds is assigned exclusive point slots per
// entry. Manager IDs can be arbitrarily permuted without scattering writes.
struct Params {
    uint first,count,pointStart,pairs;
    uint manifoldBase,entries,frameStatus,rowSize;
    uint stage,compactForces,forceBase,forceCount,pointLimit,meshPairs,reportStride;
    uint sdfFirst,sdfCount,linkStride,origins,packedRoutes;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint4> contacts;
[[vk::binding(1,0)]] StructuredBuffer<uint> upstream;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> source;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;
// Read the SDK streams directly. A mesh has up to four patches sharing
// one force array. Its patch starts are local to that manager.
void gatherReports(uint m,uint manager,uint id)
{
    uint primitives=p.pairs-4*p.meshPairs;
    uint patch,point,force,count;
    if(manager<primitives) {
        uint loc=8+6*primitives+4*manager;
        uint active=upstream[loc],first=upstream[loc+1];
        count=upstream[loc+3];
        if(upstream[1]!=primitives || upstream[4]>primitives || active>=upstream[4] ||
           upstream[5]>6*primitives || first>=upstream[5] || count>upstream[5]-first) {
            InterlockedOr(status[0],65536u);
            return;
        }
        if(upstream[8+4*primitives+2*active]!=manager || upstream[9+4*primitives+2*active]!=first ||
           ((upstream[loc+2]>>8)&255)!=1) {
            InterlockedOr(status[0],65536u);
            return;
        }
        patch=4*active;
        point=4*primitives+first;
        force=first;
    } else {
        uint slot=(manager-primitives)/4,local=(manager-primitives)%4;
        uint base=10*primitives+p.reportStride*slot;
        uint2 expected=p.linkStride!=0?source[p.origins+id].yz:uint2(source[m+1].w,source[m+2].x);
        bool plane=(expected.y&0x80000000u)!=0;
        uint patches=expected.x,points=expected.y&0x7fffffffu;
        if(patches>(plane?1u:4u) || local>=patches || points>24) {
            InterlockedOr(status[0],65536u);
            return;
        }
        uint offset=0;
        for(uint i=0;i<patches;i++) {
            uint h=contacts[base+4*i+2].w;
            uint n=(h>>16)&255;
            if((h&65535)!=offset || n==0 || n>6 || (contacts[base+4*i+3].x&65535)!=uint(!plane)) {
                InterlockedOr(status[0],65536u);
                return;
            }
            offset+=n;
        }
        if(offset!=points) {
            InterlockedOr(status[0],65536u);
            return;
        }
        patch=base+4*local;
        uint h=contacts[patch+2].w;
        count=(h>>16)&255;
        point=base+16+(h&65535);
        force=6*primitives+24*slot+(h&65535);
    }
    uint4 material=contacts[patch+2];
    if(p.stage==0) {
        uint mask=1u<<(manager%32),old;
        InterlockedOr(status[p.frameStatus-1-manager/32],mask,old);
        if((old&mask)!=0 || count==0 || count>6 || (source[m].w&2)!=0 ||
           ((material.w>>16)&255)!=count ||
           (manager<primitives && ((material.w&65535)!=0 || (contacts[patch+3].x&65535)!=0)))
            InterlockedOr(status[0],65536u);
        return;
    }
    uint start=p.pointStart+(p.linkStride!=0?p.linkStride:6)*id;
    uint pt=p.manifoldBase+p.entries*7+2*start;
    uint flags=material.w>>24;
    source[m].w=(source[m].w&5u)|((flags&1)!=0 ? 8u : 0u)|(flags&16u);
    source[m+1].w=count;
    source[m+2].x=start;
    source[m+3]=contacts[patch+1];
    source[m+4].yzw=material.yxz;
    source[m+6].z=p.forceBase+force;
    for(uint j=0;j<count;j++) {
        source[pt+2*j]=contacts[point+j];
        source[pt+2*j+1]=uint4(0,0,0,0x7f7fffffu);
    }
}
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint id=tid.x+p.rowSize*tid.y;
    if(id>=p.entries) return;
    uint m=p.manifoldBase+id*7;
    // Stage zero is read-only on the point array. Its existing barrier
    // retires all compact route reads before stage one fills any point.
    if(p.packedRoutes!=0 && p.stage==0)
    {
        // Absolute uint4 offset. A retained table does not alias the
        // stage-one point output, so no host upload is needed on a hit.
        uint addr=p.packedRoutes+id*3;
        uint4 a=source[addr],b=source[addr+1],c=source[addr+2];
        source[m]=a;
        source[m+1]=uint4(b.x,0,0xffffffffu,0);
        source[m+2]=uint4(0,b.yzw);
        source[m+3]=uint4(0);
        source[m+4]=uint4(c.x,0,0,0);
        uint da=asuint(float(c.w&1u));
        uint db=asuint(float((c.w>>1)&1u));
        source[m+5]=uint4(da,da,db,db);
        source[m+6]=uint4(c.yz,0xffffffffu,b.w);
    }
    if(p.linkStride!=0)
    {
        uint4 origin=source[p.origins+id];
        if(p.stage==2)
        {
            if(id==0 && status[p.frameStatus]!=p.count) InterlockedOr(status[0],65536u);
            // A chosen mesh manager must contribute every patch. A
            // manager may also be entirely absent from this island.
            uint manager=source[m+6].w,primitives=p.pairs-4*p.meshPairs;
            if(origin.x==1 && manager>=primitives && manager<p.pairs && origin.y<=4)
            {
                uint base=manager-(manager-primitives)%4;
                for(uint j=0;j<origin.y;j++)
                {
                    uint k=base+j;
                    if((status[p.frameStatus-1-k/32]&(1u<<(k%32)))==0)
                        InterlockedOr(status[0],65536u);
                }
            }
            return;
        }
        if(origin.x!=1)
        {
            if(p.stage==0 && origin.x!=0 && (origin.x!=2 || p.sdfCount==0)) InterlockedOr(status[0],65536u);
            return;
        }
        if(p.stage==0)
        {
            if((source[m].w&~29u)!=0) { InterlockedOr(status[0],65536u); return; }
            InterlockedAdd(status[p.frameStatus],1);
        }
    }
    else if(id-p.sdfFirst<p.sdfCount) return;
    if((source[m].w&0x80000000u)!=0) {
        if(p.stage==0 && id>=p.first && id-p.first<p.count) InterlockedOr(status[0],65536u);
        return;
    }
    if(p.linkStride==0 && (id<p.first || id-p.first>=p.count)) {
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
    if(p.meshPairs!=0) {
        if(p.stage==0) {
            if(upstream[0]!=0 || manager>=p.pairs) {
                InterlockedOr(status[0],65536u);
                return;
            }
        } else {
            if(p.linkStride==0 && id==0) status[p.frameStatus]=status[0];
            if(status[0]!=0) return;
        }
        gatherReports(m,manager,id);
        return;
    }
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
    if(p.linkStride==0 && id==0) status[p.frameStatus]=status[0];
    if(status[0]!=0) return;
    uint k=manager*6;
    uint4 meta=contacts[k+4];
    uint start=p.pointStart+(p.linkStride!=0?p.linkStride:p.pointLimit)*id;
    uint pt=p.manifoldBase+p.entries*7+2*start;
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
