// SPDX-License-Identifier: Apache-2.0
// Both versions are resident so testing a transition never needs a CPU pair cache.
struct Box { uint4 lo; uint4 hi; }; // lo.w = filter group, hi.w = aggregate membership in bits 2..31 and inactive/unchanged/changed in bits 0..1
struct History { Box previous; Box current; uint4 environments; };
struct Delta { uint id; uint group; float distance; uint environment; uint ownerKey; float lx, ly, lz, hx, hy, hz; };
struct Params { uint pass, capacity, shifts, pairLimit, width, src, count, stride, envBits, fromShapes, hostCount, denseFirst; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> updates;
[[vk::binding(1,0)]] RWStructuredBuffer<History> state;
// A complete binary tree. Internal nodes double as temporary merge buffers before refit.
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> tree;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> outputData;

uint encode(float value, uint axis, uint environment, bool upper)
{
    uint bits = asuint(value);
    uint shift = (p.shifts >> (axis*8)) & 31;
    uint envShift = (p.envBits >> (axis*8)) & 31;
    uint result = ((bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u) >> shift;
    if (envShift != 0) {
        if (environment == 0xffffffffu) return upper ? 0xfe7fffffu : 0x01800000u;
        result |= environment << (32-envShift);
    }
    return result;
}

Box decode(Delta d)
{
    Box b;
    b.lo = uint4(encode(d.lx-d.distance,0,d.environment,false), encode(d.ly-d.distance,1,d.environment,false),
                 encode(d.lz-d.distance,2,d.environment,false), d.group);
    b.hi = uint4(encode(d.hx+d.distance,0,d.environment,true), encode(d.hy+d.distance,1,d.environment,true),
                 encode(d.hz+d.distance,2,d.environment,true), d.group == 0xffffffffu ? 0u : ((d.ownerKey<<2)|2u));
    b.lo.xyz &= ~1u;
    b.hi.xyz |= 1u;
    return b;
}

Box envelope(uint id)
{
    History h = state[id];
    Box b;
    b.lo = uint4(h.current.lo.xyz, id);
    b.hi = h.current.hi;
    if (h.current.hi.w == 0) {
        b.lo.xyz = 0xffffffffu;
        b.hi.xyz = 0;
    } else if (h.previous.hi.w != 0) {
        b.lo.xyz = min(b.lo.xyz, h.previous.lo.xyz);
        b.hi.xyz = max(b.hi.xyz, h.previous.hi.xyz);
    }
    return b;
}

bool touches(Box a, Box b)
{
    return all(a.lo.xyz <= b.hi.xyz) && all(b.lo.xyz <= a.hi.xyz);
}

bool collides(Box a, Box b, uint envA, uint envB)
{
    return a.hi.w != 0 && b.hi.w != 0 && a.lo.w != b.lo.w &&
        ((a.hi.w&0x80000000u)==0 || (a.hi.w>>2)!=(b.hi.w>>2)) &&
        (envA == envB || envA == 0xffffffffu || envB == 0xffffffffu) && touches(a,b);
}

// Rank an item against its sibling run. The ID makes keys unique even for coincident bounds.
void mergeRuns(uint i)
{
    uint4 key = tree[p.src+i];
    uint sibling = (i ^ p.width) & ~(p.width-1);
    uint left = sibling, right = sibling + p.width;
    while (left < right) {
        uint mid = (left+right)/2;
        uint4 other = tree[p.src+mid];
        if (other.x < key.x || (other.x == key.x && other.y < key.y)) left = mid+1;
        else right = mid;
    }
    uint base = i & ~(2*p.width-1);
    tree[p.capacity-p.src + base + (i & (p.width-1)) + (left-sibling)] = key;
}

void report(bool created, uint a, uint b)
{
    uint which = created ? 0u : 1u;
    uint rank;
    InterlockedAdd(outputData[which], 1u, rank);
    if (rank >= p.pairLimit) {
        uint ignored;
        InterlockedOr(outputData[2], 1u, ignored);
        return;
    }
    uint pos = 4 + 2*(which*p.pairLimit + rank);
    outputData[pos] = min(a,b);
    outputData[pos+1] = max(a,b);
}

// Each aggregate reserves its own bounds index. Gather each active
// member once, including the old extent for lost-contact events.
// Binding zero is scratch for passes 9, 10, 11 and grouped tree building.
uint owner(uint tag) { return (tag>>2)&0x1fffffffu; }

void resetMembers(uint i)
{
    uint base=8*i;
    for(uint k=0;k<3;++k)
    {
        updates[base+k]=0xffffffffu;
        updates[base+k+3]=0u;
    }
    updates[base+6]=0xffffffffu;
    updates[base+7]=0xffffffffu;
}

void gatherMember(uint i)
{
    uint key=owner(state[i].current.hi.w);
    if(key==0) return;
    uint base=8*(key-1u);
    Box b=envelope(i);
    for(uint k=0;k<3;++k)
    {
        InterlockedMin(updates[base+k],b.lo[k]);
        InterlockedMax(updates[base+k+3],b.hi[k]);
    }
    uint next;
    InterlockedExchange(updates[base+6],i,next);
    updates[i*8+7]=next;
}

Box leaf(uint i)
{
    Box b=envelope(i);
    if(p.width!=0)
    {
        uint base=8*i;
        if(updates[base+6]!=0xffffffffu)
        {
            for(uint k=0;k<3;++k)
            {
                b.lo[k]=updates[base+k];
                b.hi[k]=updates[base+k+3];
            }
        }
        else if(owner(b.hi.w)!=0)
        {
            // A member is reached through its owner, never as a second leaf.
            b.lo.xyz=0xffffffffu;
            b.hi.xyz=0;
        }
    }
    return b;
}

void transition(uint id,History a,uint j)
{
    History b=state[j];
    // Two changed leaves share one writer, independently of list order.
    if((b.current.hi.w&3u)==1 || id<j)
    {
        bool was=collides(a.previous,b.previous,a.environments.x,b.environments.x);
        bool now=collides(a.current,b.current,a.environments.y,b.environments.y);
        if(was!=now) report(now,id,j);
    }
}

void query(uint id)
{
    History a = state[id];
    if (a.current.hi.w == 0) return; // PhysX does not emit lost events for removed objects.
    Box bounds = envelope(id);
    uint node = 1;
    while (node != 0) {
        Box other;
        other.lo = tree[node*2];
        other.hi = tree[node*2+1];
        if (touches(bounds,other)) {
            if (node < p.capacity) {
                node *= 2;
                continue;
            }
            uint j = other.lo.w;
            uint member=0xffffffffu;
            if(p.pass==11) member=updates[8*j+6];
            if(member!=0xffffffffu)
            {
                while(member!=0xffffffffu)
                {
                    transition(id,a,member);
                    member=updates[8*member+7];
                }
            }
            else transition(id,a,j);
        }
        // Advance to the first unvisited right sibling, or exit above the root.
        while ((node & 1u) != 0) node >>= 1;
        if (node != 0) node++;
    }
}

// Ordinary scene packets grow from both ends. Eleven-word entries at the
// front include host bounds. Six-word entries at the back reference
// the dense shape output, bound in place of the tree only in pass 0.
uint deltaOffset(uint i)
{
    return i<p.hostCount ? i*11 : p.capacity*11-(i-p.hostCount+1)*6;
}

// Direct GPU shape updates use the registered leaf's filter metadata.
Delta loadDelta(uint i)
{
    uint k=deltaOffset(i);
    Delta d;
    if(p.denseFirst!=0xffffffffu)
    {
        // Pass zero sees the scene shape buffer in place of the tree.
        // Its live ID array follows the array of 64-byte results.
        d.id=tree[4*p.count+i/4][i%4];
        uint row=d.id-p.denseFirst;
        d.distance=asfloat(updates[row]);
        d.environment=updates[p.count+row];
        d.group=state[d.id].previous.lo.w;
        d.ownerKey=0;
        float4 a=asfloat(tree[4*i+2]);
        float2 b=asfloat(tree[4*i+3].xy);
        d.lx=a.x; d.ly=a.y; d.lz=a.z;
        d.hx=a.w; d.hy=b.x; d.hz=b.y;
        return d;
    }
    if(p.fromShapes!=0)
    {
        d.id=i;
        d.group=state[i].previous.lo.w;
        d.environment=state[i].environments.x;
        d.ownerKey=state[i].previous.hi.w>>2;
        d.distance=asfloat(state[i].environments.z);
        k=i*16+8;
    }
    else
    {
        d.id=updates[k];
        d.group=updates[k+1];
        d.distance=asfloat(updates[k+2]);
        d.environment=updates[k+3];
        d.ownerKey=updates[k+4];
        if(i>=p.hostCount)
        {
            uint base=updates[k+5]*4;
            float4 a=asfloat(tree[base+2]);
            float2 b=asfloat(tree[base+3].xy);
            d.lx=a.x; d.ly=a.y; d.lz=a.z;
            d.hx=a.w; d.hy=b.x; d.hz=b.y;
            return d;
        }
        k+=5;
    }
    d.lx=asfloat(updates[k]); d.ly=asfloat(updates[k+1]); d.lz=asfloat(updates[k+2]);
    d.hx=asfloat(updates[k+3]); d.hy=asfloat(updates[k+4]); d.hz=asfloat(updates[k+5]);
    return d;
}

[numthreads(128,1,1)]
void main(uint id : SV_DispatchThreadID)
{
    if(p.pass==8)
    {
        // Validate the entire resident stream before touching any leaf.
        // A cache can outlive the dispatch that originally populated it.
        for(uint i=id;i<p.count;i+=p.stride)
        {
            if(updates[i*16+15]==0 || state[i].previous.hi.w==0) continue;
            Delta d=loadDelta(i);
            float3 lo=float3(d.lx,d.ly,d.lz),hi=float3(d.hx,d.hy,d.hz);
            if(!all(isfinite(lo-d.distance)) || !all(isfinite(hi+d.distance)) || any(lo>hi))
                InterlockedOr(outputData[3],1u<<27);
        }
        return;
    }
    if(p.pass==7)
    {
        if(id==0 && outputData[2]!=0) outputData[3]|=1u<<28;
        return;
    }
    // Deferred scene transactions can fail after query. In that case
    // pass 6 restores every pending leaf from the previous snapshot.
    if(p.fromShapes!=0 && outputData[3]!=0 && p.pass!=6) return;
    bool commit=true;
    if(p.pass==6) commit=outputData[2]==0 && outputData[3]==0;
    for (uint i = id; i < p.count; i += p.stride) {
        if(p.fromShapes!=0 && (p.pass==0 || p.pass==5 || p.pass==6))
        {
            if(updates[i*16+15]==0) continue;
            // Cache-only shapes do not have a broadphase leaf.
            if(p.pass==6 && commit) updates[i*16+15]=0;
            if(state[i].previous.hi.w==0) continue;
        }
        switch (p.pass) {
        case 9: resetMembers(i); break;
        case 10: gatherMember(i); break;
        case 11:
            if((state[i].current.hi.w&3u)==2) query(i);
            break;
        case 0: {
            Delta d = loadDelta(i);
            state[d.id].current = decode(d);
            state[d.id].environments.y = d.environment;
            state[d.id].environments.w = asuint(d.distance);
            break;
        }
        case 1:
            tree[i] = uint4(leaf(i).lo.x,i,0,0);
            break;
        case 2:
            mergeRuns(i);
            break;
        case 3: {
            // Same-invocation leaf read. Merge buffers never alias leaves.
            uint handle;
            if(p.src==2*p.capacity) handle=tree[2*(p.capacity+i)].w;
            else handle=tree[p.src+i].y;
            Box b = leaf(handle);
            tree[2*(p.capacity+i)] = b.lo;
            tree[2*(p.capacity+i)+1] = b.hi;
            break;
        }
        case 4: {
            uint node = i + p.width;
            tree[node*2] = min(tree[node*4],tree[node*4+2]);
            tree[node*2+1] = max(tree[node*4+1],tree[node*4+3]);
            break;
        }
        case 5:
            query(p.denseFirst!=0xffffffffu ? p.denseFirst+i : p.fromShapes!=0 ? i : updates[deltaOffset(i)]);
            break;
        case 6: {
            // Overflow rolls back every changed leaf. No partial frame becomes visible.
            uint handle = p.denseFirst!=0xffffffffu ? p.denseFirst+i : p.fromShapes!=0 ? i : updates[deltaOffset(i)];
            Box next = state[handle].previous;
            if (commit) next = state[handle].current;
            if (next.hi.w!=0) next.hi.w=(next.hi.w & ~3u)|1u;
            state[handle].previous = next;
            state[handle].current = next;
            uint env = commit ? state[handle].environments.y : state[handle].environments.x;
            uint distance = commit ? state[handle].environments.w : state[handle].environments.z;
            state[handle].environments = uint4(env,env,distance,distance);
            break;
        }
        }
    }
}
