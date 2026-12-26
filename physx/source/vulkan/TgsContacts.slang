// SPDX-License-Identifier: Apache-2.0
// Rigid-rigid TGS and PGS patches. Batch width is a data layout convention,
// independent of the number of lanes executed together by the GPU.
struct Params {
    uint start, total, stride, slabs;
    uint batchCount, rows, first, end;
    uint stage, rowSize;
    float elapsed, minPen;
    uint staticCount, staticWidth, staticBase, patches;
    uint jobs,jointBase,routeBase,firstJoint,reportJoints,wholeIsland,pgs,skipFriction,inPlace,fieldPitch;
};
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] RWStructuredBuffer<float4> velocities;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> active;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> stream;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> status;

#include "TgsLaneRows.slangh"

struct State {
    float3 linear, angular, dp, da;
};
State readState(uint base, uint stride)
{
    float4 x = velocities[base], y = velocities[base+stride], z = velocities[base+2*stride];
    State state;
    state.linear = x.xyz;
    state.angular = float3(x.w,y.xy);
    state.dp = float3(y.zw,z.x);
    state.da = z.yzw;
    return state;
}
void writeState(uint base, State state)
{
    velocities[base] = float4(state.linear,state.angular.x);
    velocities[base+32] = float4(state.angular.yz,state.dp.xy);
    velocities[base+64] = float4(state.dp.z,state.da);
}

uint slot(uint id, uint slab) { return (id-p.start)*p.slabs+slab; }
uint owner(uint dst) { return 1+(dst/96)*32+dst%32; }
void claim(uint dst, uint key)
{
    // Final slots may be rotated within a body. CheckOutputs independently
    // verifies the exact predecessor using the completed scatter table.
    uint base = p.batchCount*192;
    uint finalKey = ((dst-base)/96)*32+dst%32;
    bool valid = dst>=base ? finalKey/p.slabs==key/p.slabs : dst>=p.end*192;
    if (!valid || dst%96>=32) {
        InterlockedOr(status[0],4u);
        return;
    }
    uint old;
    InterlockedCompareExchange(status[owner(dst)],0u,key+1,old);
    if (old != 0) InterlockedOr(status[0],8u);
}
void validate(uint4 ids, uint4 routing, uint4 meta)
{
    uint frictionCount=meta.x;
    if((ids.w&0x80000000u)!=0) {
#ifdef TGS_JOINTS
        if(meta.x!=0 || meta.y>20 || meta.w>3 || routing.w!=2+(3*meta.y+1)/2)
#endif
        {
            InterlockedOr(status[0],131072u);
            // Still validate velocity ownership, without claiming bad rows.
            frictionCount=0;
            routing.w=0;
        }
    }
    if(p.stage==4 && (ids.x<p.start || ids.x>=p.total || ids.y>=p.start || ids.z!=0xffffffffu)) {
        InterlockedOr(status[0],8192u);
        return;
    }
    bool joint=(ids.w&0x80000000u)!=0;
    bool invalidFixed=(ids.x<p.start && ids.y<p.start) || (!joint && (ids.x<p.start || ids.y<p.start));
    if ((p.stage!=4 && (invalidFixed || ids.x >= p.total || ids.y >= p.total ||
        ids.x == ids.y || ids.z >= p.slabs)) || routing.z > p.rows ||
        routing.w > p.rows-routing.z || frictionCount > p.rows-routing.z-routing.w) {
        InterlockedOr(status[0],4u);
        return;
    }
    if(p.fieldPitch!=1 && (routing.w>6 || frictionCount>4))
        InterlockedOr(status[0],4u);
    if(p.stage!=4) {
        if(ids.x>=p.start) claim(routing.x,slot(ids.x,ids.z));
        if(ids.y>=p.start) claim(routing.y,slot(ids.y,ids.z));
    }
    uint base = 1+p.batchCount*64+(p.total-p.start)*p.slabs;
    for (uint i=routing.z;i<routing.z+routing.w+frictionCount;++i) {
        uint old;
        uint bit = 1u << (i%32);
        InterlockedOr(status[base+i/32],bit,old);
        if ((old & bit) != 0) InterlockedOr(status[0],16u);
    }
}
float countSlabs(uint id)
{
    uint count = 0;
    for (uint w=0;w<(p.slabs+31)/32;++w)
        count += countbits(active[id+w*p.stride]);
    return float(max(1u,count));
}

struct Row {
    float4 ra, rb;
    float4 response; // A, B, applied impulse, separation
    float2 limitBias;
};
Row loadRow(uint idx)
{
    Row r;
    r.ra = asfloat(stream[idx]);
    r.rb = asfloat(stream[idx+1*p.fieldPitch]);
    r.response = asfloat(stream[idx+2*p.fieldPitch]);
    r.limitBias = asfloat(stream[idx+3*p.fieldPitch].xy);
    return r;
}
// Keep the same FP32 evaluation tree as the SDK's PxVec3 dot product.
float inner(float3 a, float3 b)
{
    return mad(a.z,b.z,mad(a.x,b.x,a.y*b.y));
}
float response(Row r, float2 refs)
{
    return mad(r.response.x,refs.x,r.response.y*refs.y);
}
float normalImpulse(Row r, State a, State b, float relative, float motion,
                    float2 refs, float4 bias, uint flags)
{
    float unit = response(r,refs);
    float inv = unit>0.0 ? 1.0/unit : 0.0;
    float multiplier = inv;
    float coefficient = r.limitBias.y;
    if (bias.y < 0.0) {
        bool acceleration = (flags & 16u) != 0;
        float scale = acceleration ? 1.0 : unit;
        float x = 1.0/mad(r.ra.w,scale,1.0);
        multiplier = x*r.ra.w*(acceleration ? inv : 1.0);
        coefficient = bias.y*x*scale;
    }
    float speed = relative+(inner(a.angular,r.ra.xyz)-inner(b.angular,r.rb.xyz));
    float sep = max(p.minPen,r.response.w+motion+inner(a.da,r.ra.xyz)-inner(b.da,r.rb.xyz));
    float err = min(-bias.x,coefficient*mad(-r.rb.w,p.elapsed,sep));
    precise float velocityTerm = (speed-r.rb.w)*multiplier;
    float change = mad(inv,err,-velocityTerm);
    return min(r.response.z+max(change,-r.response.z),r.limitBias.x);
}
float frictionImpulse(Row r, State a, State b, float3 tangent, float2 refs, float4 bias, bool twist)
{
    float unit = response(r,refs);
    precise float scale = unit>0.0 ? bias.z*(1.0/unit) : 0.0;
    float va = inner(a.angular,r.ra.xyz);
    float vb = inner(b.angular,r.rb.xyz);
    float target = r.rb.w;
    if (!twist) {
        va += inner(a.linear,tangent);
        vb += inner(b.linear,tangent);
        precise float error = mad(-target,p.elapsed,r.ra.w)+inner(r.ra.xyz,a.da)-inner(r.rb.xyz,b.da)+inner(a.dp-b.dp,tangent);
        target = mad(-error,bias.w,target);
    }
    return mad(vb-va,scale,mad(target,scale,r.response.z));
}
void applyAngular(inout State a, inout State b, Row r, float delta, float4 mass)
{
    a.angular = mad(r.ra.xyz,float3(delta*mass.z),a.angular);
    b.angular = mad(r.rb.xyz,float3(-delta*mass.w),b.angular);
}
void applyLinear(inout State a, inout State b, float3 axis, float delta, float4 mass)
{
    a.linear = mad(axis*mass.x,float3(delta),a.linear);
    b.linear = mad(axis*mass.y,float3(-delta),b.linear);
}

// A Vulkan implementation may lower sqrt(x) to x*rsqrt(x). Recover the
// rounding residual for cone projection and the joint break threshold.
float frictionLength(float squared)
{
    precise float estimate = sqrt(squared);
    if (estimate == 0.0 || !isfinite(estimate)) return estimate;
    float residual = mad(-estimate,estimate,squared);
    return mad(residual,0.5/estimate,estimate);
}

#ifdef TGS_JOINTS
#include "TgsJoint.slangh"
#endif

#include "PgsContacts.slangh"

void solvePatch(uint h,inout State a,inout State b,float2 refs,bool marking)
{
    uint4 ids=stream[h],routing=stream[h+1];
#ifdef TGS_JOINTS
    if((ids.w&0x80000000u)!=0) {
        if(marking) {
            uint word=(ids.z/32)*p.stride,bit=1u<<(ids.z%32);
            if(ids.x>=p.start) InterlockedOr(active[word+ids.x],bit);
            if(ids.y>=p.start) InterlockedOr(active[word+ids.y],bit);
        } else solveJoint(h,a,b,refs);
        return;
    }
#endif
    if(p.pgs!=0) {
        solvePgsPatch(h,a,b,refs,marking);
        return;
    }
    uint frictionCount=stream[h+2].x;
    float4 axis = asfloat(stream[h+4]);
    float4 bias = asfloat(stream[h+7]);
    float relative = inner(a.linear-b.linear,axis.xyz);
    float motion = inner(axis.xyz,a.dp-b.dp);
    float4 mass = asfloat(stream[h+3])*refs.xyxy;
    uint row = firstNormal(h,routing.z);
    float sum = 0, deltaSum = 0;
    for (uint n=0;n<routing.w;++n,row+=4*p.fieldPitch) {
        Row r = loadRow(row);
        float impulse = normalImpulse(r,a,b,relative,motion,refs,bias,ids.w);
        float delta = impulse-r.response.z;
        if (marking) {
            // Activation tests all points against the same unmodified state.
            if (abs(delta)>1.0e-8) {
                uint offset = (ids.z/32)*p.stride;
                uint bit = 1u << (ids.z%32);
                InterlockedOr(active[offset+ids.x],bit);
                InterlockedOr(active[offset+ids.y],bit);
                return;
            }
        } else {
            deltaSum += delta;
            relative = mad(mass.x+mass.y,delta,relative);
            applyAngular(a,b,r,delta,mass);
            stream[row+2*p.fieldPitch].z = asuint(impulse);
            sum += impulse;
        }
    }
    if (marking) return;
    if (routing.w != 0) applyLinear(a,b,axis.xyz,deltaSum,mass);
    row=firstTangent(h,routing);
    uint paired = frictionCount & ~1u;
    if (routing.w != 0 && paired != 0) {
        float4 t0 = asfloat(stream[h+5]);
        float4 t1 = asfloat(stream[h+6]);
        float staticLimit = axis.w*sum, dynamicLimit = t0.w*sum;
        uint broken = 0;
        for (uint j=0;j<paired;j+=2,row+=8*p.fieldPitch) {
            Row x = loadRow(row), y = loadRow(row+4*p.fieldPitch);
            // Both axes use the same incoming velocities before cone projection.
            float ix = frictionImpulse(x,a,b,t0.xyz,refs,bias,false);
            float iy = frictionImpulse(y,a,b,t1.xyz,refs,bias,false);
            precise float squared = mad(ix,ix,iy*iy);
#ifdef TGS_JOINTS
            // Mixed graphs forward contact velocities into joint rows. Split
            // velocities scale with the slab count, amplifying a one-ulp
            // length error before reduction. Correct the root on this path.
            precise float magnitude = frictionLength(squared);
#else
            // Pure contacts use the link solver's native square root and
            // a separate reciprocal, as in the ordinary CUDA projection.
            precise float magnitude = sqrt(squared);
#endif
            if (magnitude > staticLimit) {
                precise float ratio = min(dynamicLimit,magnitude)*(1.0/max(magnitude,1.17549435e-38));
                ix *= ratio;
                iy *= ratio;
                broken = 1;
            }
            float dx = ix-x.response.z, dy = iy-y.response.z;
            applyLinear(a,b,t0.xyz,dx,mass);
            applyAngular(a,b,x,dx,mass);
            applyLinear(a,b,t1.xyz,dy,mass);
            applyAngular(a,b,y,dy,mass);
            stream[row+2*p.fieldPitch].z = asuint(ix);
            stream[row+6*p.fieldPitch].z = asuint(iy);
        }
        if (paired < frictionCount) {
            Row twist = loadRow(row);
            float f = frictionImpulse(twist,a,b,float3(0),refs,bias,true);
            if (abs(f)>staticLimit*t1.w) {
                float bound = dynamicLimit*t1.w;
                f = clamp(f,-bound,bound);
                broken = 1;
            }
            applyAngular(a,b,twist,f-twist.response.z,mass);
            stream[row+2*p.fieldPitch].z = asuint(f);
        }
        stream[h+2].y = broken;
    }
}

// One owner at each multiple of staticWidth covers a slice of both lists.
// Constraints within a slice are solved in SDK order from one snapshot of A.
// The B velocity is zero: kinematic motion is already in the prepared targets.
uint firstStatic(uint body)
{
    if(body==0) return 0;
    return status[p.staticBase+body-1];
}
uint staticJoints(uint body)
{
#ifdef TGS_JOINTS
    return status[p.staticBase+(p.total-p.start)+body];
#else
    return 0;
#endif
}
uint jobBase() { return p.staticBase+(p.total-p.start)*(p.jointBase!=0 ? 2u : 1u); }
uint scratch(uint job) { return jobBase()+p.jobs+job*8; }
void solveStatic(uint job,uint outputBase)
{
    uint i=job;
    if(p.jobs!=0) {
        uint entry=status[jobBase()+job];
        if(entry==0) return;
        i=entry-1;
    }
    uint lane=p.batchCount*32+i;
    uint body=stream[lane*8].x-p.start;
    uint first=firstStatic(body);
    uint joints=staticJoints(body);
    uint contacts=status[p.staticBase+body]-first-joints;
    uint ordinal=i-first;
    if(ordinal>=joints) {
        ordinal-=joints;
        if(ordinal<joints) return;
    }
    if(ordinal%p.staticWidth!=0) return;
    uint base=p.batchCount*32+first+ordinal;
    State a=readState(outputBase+p.start+body,p.total);
    State b=(State)0;
#ifdef TGS_JOINTS
    // CUDA uses the full static width for EACH list and a common velocity
    // snapshot. Never let a partial joint slab shift the contact ordinals.
    for(uint j=0;j<min(p.staticWidth,joints-min(joints,ordinal));++j)
        solveJoint((base+j)*8,a,b,float2(1,1));
#endif
    for(uint j=0;j<min(p.staticWidth,contacts-min(contacts,ordinal));++j)
        solvePatch((base+joints+j)*8,a,b,float2(1,1),false);
    uint dst=scratch(p.jobs!=0 ? job : first+ordinal);
    uint4 v0=asuint(float4(a.linear,a.angular.x));
    uint4 v1=asuint(float4(a.angular.yz,a.dp.xy));
    for(uint k=0;k<4;++k) {
        status[dst+k]=v0[k];
        status[dst+4+k]=v1[k];
    }
}

void mergeStatic(uint body,uint outputBase)
{
    uint first=firstStatic(body),count=status[p.staticBase+body]-first;
    if(count==0) return;
    uint joints=staticJoints(body);
    count=max(joints,count-joints);
    // CUDA adds absolute velocities in ascending slab order. This includes
    // the two displacement components packed into the second vector.
    precise float4 v0=0,v1=0;
    float scale=0;
    for(uint i=0;i<count;i+=min(p.staticWidth,count-i)) {
        uint job=p.jobs!=0 ? body+first/p.staticWidth+i/p.staticWidth : first+i;
        uint src=scratch(job);
        for(uint k=0;k<4;++k) {
            v0[k]+=asfloat(status[src+k]);
            v1[k]+=asfloat(status[src+4+k]);
        }
        scale+=1.0;
    }
    scale=1.0/scale;
    velocities[outputBase+p.start+body]=v0*scale;
    velocities[outputBase+p.start+body+p.total]=v1*scale;
}

[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint outputBase=p.batchCount*192+96*(((p.total-p.start)*p.slabs+31)/32);
    uint i=tid.x+tid.y*p.rowSize;
    if(p.stage>=4) {
        if(i>=p.end) return;
#ifdef TGS_JOINTS
        if(p.stage>=7) {
            uint4 tag=stream[8*i];
            if(status[0]==0 && tag.x!=0xffffffffu && (tag.w&0x80000000u)!=0)
                finishJoint(8*i,p.stage==7);
            return;
        }
#endif
        if(p.stage==4) {
            uint base=(p.batchCount*32+i)*8;
            validate(stream[base],stream[base+1],stream[base+2]);
        } else if(status[0]==0) {
            if(p.stage==5) solveStatic(i,outputBase);
            else mergeStatic(i,outputBase);
        }
        return;
    }
    i+=p.first*32;
    if (i >= p.end*32) return;
    uint h = i*8;
    uint4 ids = stream[h];
    uint src = (i/32)*192+i%32;
    if (p.stage == 1) {
        uint expectedA = ids.x==0xffffffffu || ids.x<p.start ? 0u : slot(ids.x,ids.z)+1;
        uint expectedB = ids.x==0xffffffffu || ids.y<p.start ? 0u : slot(ids.y,ids.z)+1;
        if(ids.x!=0xffffffffu && ((ids.x<p.start && stream[h+1].x!=src) ||
                                  (ids.y<p.start && stream[h+1].y!=src+96)))
            InterlockedOr(status[0],32u);
        if (status[owner(src)]!=expectedA || status[owner(src+96)]!=expectedB)
            InterlockedOr(status[0],32u);
        return;
    }
    if (ids.x == 0xffffffffu) return;
    uint4 routing = stream[h+1];
    if (p.stage == 0) {
        validate(ids,routing,stream[h+2]);
        return;
    }
    if (status[0]!=0) return;
    bool marking = p.stage==2;
    uint stride = marking ? p.total : 32;
    uint2 inputLanes=uint2(src,src+96);
    if(!marking && p.inPlace!=0)
    {
        uint base=1+p.batchCount*64;
        if(ids.x>=p.start) inputLanes.x=status[base+slot(ids.x,ids.z)];
        if(ids.y>=p.start) inputLanes.y=status[base+slot(ids.y,ids.z)];
        routing.xy=inputLanes;
    }
    State a=(State)0,b=(State)0;
    if(ids.x>=p.start) a=readState(marking ? outputBase+ids.x : inputLanes.x,stride);
    if(ids.y>=p.start) b=readState(marking ? outputBase+ids.y : inputLanes.y,stride);
#ifdef TGS_JOINTS
    // solveWholeIslandTGS reads both endpoints from the integrated state.
    // The partition kernel instead has zeroed lanes for infinite mass.
    if(!marking && p.wholeIsland!=0 && p.minPen<0) {
        if(ids.x!=0 && ids.x<p.start) a=readState(outputBase+ids.x,p.total);
        if(ids.y!=0 && ids.y<p.start) b=readState(outputBase+ids.y,p.total);
    }
#endif
    float2 refs=float2(1,1);
    if(!marking) {
        if(ids.x>=p.start) refs.x=countSlabs(ids.x);
        if(ids.y>=p.start) refs.y=countSlabs(ids.y);
    }
    solvePatch(h,a,b,refs,marking);
    if(marking) return;
    if(ids.x>=p.start) writeState(routing.x,a);
    if(ids.y>=p.start) writeState(routing.y,b);
}
