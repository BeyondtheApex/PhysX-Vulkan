// SPDX-License-Identifier: Apache-2.0
struct Push
{
    uint stage,width,n,live,limit,base,nodes,slots,links,groups,materials,stride,tgs,velocity;
    float dt,coefficient,rest;
    uint tiles,pass,applyVelocity,capturePGS;
    float staticCoefficient;
    uint hasSurfaces;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> state;
[[vk::binding(1,0)]] StructuredBuffer<uint> data;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> table;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> rows;
// Matches ParticleConstraints::mode. Lower values operate on a private table.
static const uint accumulateShared=2,finishShared=3;
static const uint invalid=0x04000000u;
static const uint none=0xffffffffu;
static const uint surfaceTag=0xfffffffeu;
void fail()
{
    uint old;
    InterlockedOr(rows[1],invalid,old);
}
float4 particle(uint a)
{
    return asfloat(uint4(state[a],state[a+1],state[a+2],state[a+3]));
}
float4 body(uint a)
{
    return asfloat(uint4(table[a],table[a+1],table[a+2],table[a+3]));
}
float4 loadRow(uint a)
{
    return asfloat(uint4(rows[a],rows[a+1],rows[a+2],rows[a+3]));
}
void save(uint a,float4 v)
{
    if(!all(isfinite(v))) { fail(); return; }
    uint4 u=asuint(v);
    rows[a]=u.x; rows[a+1]=u.y; rows[a+2]=u.z; rows[a+3]=u.w;
}
float3 cp(float3 a,float3 b)
{
    precise float3 neg=a.zxy*b.yzx;
    precise float3 v=fma(a.yzx,b.zxy,-neg);
    // The first tangent has a zero Y component. Retain the sign of
    // both zero products even when the compiler folds x*0 away.
    if(b.x==0.f && b.y==0.f)
    {
        uint plus=asuint(a.x)^asuint(b.y), minus=asuint(a.y)^asuint(b.x);
        v.z=asfloat(plus&(~minus)&0x80000000u);
    }
    return v;
}
float dp(float3 a,float3 b)
{
    precise float y=a.y*b.y;
    return fma(a.z,b.z,fma(a.x,b.x,y));
}
// 5.9.1 projects the same normal response onto both tangents for links.
// Evaluate it once. Columns are (linear, angular), output is (angular, linear).
struct Response { float3 angular,linear; };
Response spatial(uint link,float3 along,float3 moment)
{
    uint base=4*p.nodes+32*p.slots+36*link;
    float values[6];
    [unroll] for(uint k=0;k<6;++k)
    {
        precise float x=asfloat(table[base+k])*along.x;
        x=fma(asfloat(table[base+k+6]),along.y,x);
        x=fma(asfloat(table[base+k+12]),along.z,x);
        x=fma(asfloat(table[base+k+18]),moment.x,x);
        x=fma(asfloat(table[base+k+24]),moment.y,x);
        values[k]=fma(asfloat(table[base+k+30]),moment.z,x);
    }
    Response v;
    v.angular=float3(values[0],values[1],values[2]);
    v.linear=float3(values[3],values[4],values[5]);
    return v;
}
float4 response(uint j,uint link,float3 arm,float3 axis,Response v,float mass)
{
    float3 torque=cp(arm,axis);
    float rigid;
    if(link!=none)
        rigid=dp(v.angular,torque)+dp(v.linear,axis);
    else
    {
        rigid=body(j).w;
        bool kine=rigid==0 && j!=4*p.nodes;
        float3 m0=kine?float3(1,0,0):body(j+4).xyz;
        float3 m1=kine?float3(0,1,0):body(j+8).xyz;
        float3 m2=kine?float3(0,0,1):body(j+12).xyz;
        precise float3 y=m1*torque.y;
        torque=fma(m2,torque.zzz,fma(m0,torque.xxx,y));
        if(!kine) rigid+=dp(torque,torque);
    }
    float value=rigid+mass;
    if(!isfinite(value)) fail();
    return float4(torque,value>0?1.f/value:0.f);
}
void prepare(uint i)
{
    uint a=p.base+8*i;
    uint id=data[a+4],node=data[a+6],tag=data[a+7],slot=0,link=none;
    if(id>=p.live) { fail(); return; }
    if(i<data[4+id] || i>=data[5+id]) { fail(); return; }
    if(node!=none)
    {
        if(node>=p.nodes) { fail(); return; }
        slot=table[4*node];
        uint count=table[4*node+1],index=tag>>1;
        link=table[4*node+2];
        if(slot==0 || slot>=p.slots || count>p.slots-slot || index>=count ||
           ((tag&1)!=0)!=(link!=none)) { fail(); return; }
        if(link!=none)
        {
            if(link>=p.links || count>p.links-link) { fail(); return; }
            link+=index;
        }
        else if(tag!=0 || count!=1) { fail(); return; }
        slot+=index;
    }
    else if(tag!=0 && (p.hasSurfaces==0 || tag!=surfaceTag)) { fail(); return; }
    uint j=4*p.nodes+32*slot;
    float4 pivot=body(j),point=particle(4*id);
    float4 hit=asfloat(uint4(data[a],data[a+1],data[a+2],data[a+3]));
    if(!all(isfinite(pivot)) || !all(isfinite(point)) || !all(isfinite(hit)) ||
       pivot.w<0 || point.w<0 || (slot==0 && pivot.w!=0)) { fail(); return; }
    float3 arm=point.xyz-pivot.xyz,n=-hit.xyz;
    if(!all(isfinite(arm))) { fail(); return; }
    float3 t,b;
    if(abs(n.y)<=.9999f)
    {
        float3 r=float3(n.z,0,-n.x);
        t=r*(1.f/max(sqrt(dp(r,r)),1.192092896e-7f));
        b=float3(n.y*t.z,fma(n.z,t.x,-n.x*t.z),-n.y*t.x);
    }
    else
    {
        t=float3(1,0,0);
        float3 r=float3(0,n.z,-n.y);
        b=r*(1.f/max(sqrt(dp(r,r)),1.192092896e-7f));
    }
    Response v;
    v.angular=v.linear=0;
    if(link!=none) v=spatial(link,n,cp(arm,n));
    uint r=4+40*i;
    save(r,float4(n,hit.w));
    save(r+4,response(j,link,arm,n,v,point.w));
    save(r+8,float4(t,link!=none?1.f:pivot.w));
    save(r+12,response(j,link,arm,t,v,point.w));
    save(r+16,response(j,link,arm,b,v,point.w));
    rows[r+20]=id; rows[r+21]=slot; rows[r+22]=node; rows[r+23]=tag;
    [unroll] for(uint k=24;k<40;++k) rows[r+k]=0;
}

float3 project(float3 lin,float3 ang,float3 n,float3 t,float3 b,float3 rn,float3 rt,float3 rb)
{
    return float3(dp(lin,n)+dp(ang,rn),dp(lin,t)+dp(ang,rt),dp(lin,b)+dp(ang,rb));
}

float3 impulse(float2 history,float error,float2 slip,float3 mult,float friction,float adhesion,
               float radiusScale,float projected,inout float2 updated)
{
    float lower=-history.x;
    if(radiusScale>0 && adhesion>0 && error<radiusScale && error>0)
    {
        float radius=p.rest*radiusScale-p.rest;
        float x=1.f-error/radius;
        lower=min(lower,-max(0.f,adhesion*(x*x*x*x)*error*mult.x));
    }
    float change=max(lower,-projected*mult.x);
    updated.x=max(0.f,change+history.x);
    precise float2 required=slip*mult.yz;
    precise float squared=fma(required.x,required.x,required.y*required.y);
    // Keep the rounded length used for the friction clamp when normalizing.
    // Replacing the two operations with rsqrt changes the tangential impulse.
    precise float magnitude=sqrt(squared);
    precise float invLength=magnitude>=1.e-16f?1.f/max(magnitude,1.e-16f):0.f;
    precise float2 ratio=required*invLength;
    float df=min(magnitude+history.y,updated.x*friction)-history.y;
    updated.y=history.y+df;
    if(!isfinite(magnitude) || !isfinite(change)) fail();
    precise float2 tangent=df*ratio;
    return float3(change,tangent);
}
void solve(uint i)
{
    uint r=4+40*i,id=rows[r+20],j=4*p.nodes+32*rows[r+21];
    uint group=state[16*p.n+id]&0xfffffu;
    if(group>=p.groups) { fail(); return; }
    uint mi=data[1+p.n+group];
    if(mi>=p.materials) { fail(); return; }
    uint mat=1+p.n+p.groups+mi*p.stride;
    float friction=asfloat(data[mat]),adhesion=asfloat(data[mat+2]),scale=asfloat(data[mat+4]);
    float4 d=particle(12*p.n+4*id);
    if(!all(isfinite(d)) || d.w<0 || !all(isfinite(float3(friction,adhesion,scale)))) { fail(); return; }
    float4 normal=loadRow(r),rn=loadRow(r+4),tangent=loadRow(r+8),rt=loadRow(r+12),rb=loadRow(r+16);
    float3 n=normal.xyz,t=tangent.xyz,b=cp(n,t);
    bool oneWay=rows[r+22]==none && rows[r+23]==surfaceTag;
    // Static terrain contacts use both PxComputeBasisVectors outputs
    // directly. Ordinary rows instead reconstruct b from the cross product.
    if(oneWay && abs(n.y)>.9999f)
        b*=1.f/max(sqrt(dp(b,b)),1.192092896e-7f);
    precise float3 vel=project(body(j+16).xyz,body(j+20).xyz,n,t,b,rn.xyz,rt.xyz,rb.xyz);
    float3 motion=0;
    if(p.tgs!=0) motion=project(body(j+24).xyz,body(j+28).xyz,n,t,b,rn.xyz,rt.xyz,rb.xyz);
    float dt=p.tgs!=0 && p.velocity!=0?0.f:p.dt;
    float error=normal.w-dp(n,d.xyz)+motion.x;
    float projected=fma(vel.x,dt,error);
    float2 slip=fma(vel.yz,dt.xx,motion.yz-float2(dp(t,d.xyz),dp(b,d.xyz)));
    if(!isfinite(projected) || !all(isfinite(slip))) { fail(); return; }
    float3 mult=float3(rn.w,rt.w,rb.w);
    float4 last=loadRow(r+24);
    float2 left=0,right=0;
    float4 particleDelta=0,linear=0,angular=0;
    if(d.w>0)
    {
        precise float3 f=impulse(last.xy,p.tgs!=0?projected:error,slip,mult,friction,adhesion,scale,projected,left);
        precise float3 delta=fma(b,f.zzz,fma(t,f.yyy,-n*f.x));
        precise float3 correction=delta*d.w*(oneWay?p.staticCoefficient:p.coefficient);
        particleDelta=float4(correction,f.x!=0?1.f:0.f);
    }
    if(tangent.w>0)
    {
        precise float3 f=impulse(last.zw,p.tgs!=0?projected:error,slip,mult,friction,adhesion,scale,projected,right);
        if(any(f!=0))
        {
            float relax=p.coefficient/p.dt;
            precise float3 lin=fma(-b,f.zzz,fma(n,f.xxx,-t*f.y));
            precise float3 ang=fma(-rb.xyz,f.zzz,fma(rn.xyz,f.xxx,-rt.xyz*f.y));
            precise float3 dv=lin*tangent.w*relax,dw=ang*relax;
            linear=float4(dv,max(tangent.w/max(tangent.w,d.w),.01f));
            angular=float4(dw,0.f);
        }
    }
    save(r+24,float4(left,right));
    save(r+28,particleDelta);
    save(r+32,linear);
    save(r+36,angular);
}
void accumulate(uint i)
{
    uint start=data[4+i],end=data[5+i];
    if(start>end || end>rows[2] || (i==0 && start!=0) || (i+1==p.live && end!=rows[2])) { fail(); return; }
    if(start==end) return;
    // CUDA averages the static mesh contributions independently, then
    // adds them to the existing primitive accumulator.
    float4 sum=0,oneWay=0;
    for(uint k=start;k<end;++k)
    {
        uint r=4+40*k;
        float4 v=loadRow(r+28);
        if(p.hasSurfaces!=0 && rows[r+22]==none && rows[r+23]==surfaceTag) oneWay+=v;
        else sum+=v;
    }
    uint a=12*p.n+4*i;
    float3 v=fma(sum.xyz,(1.f/max(1.f,sum.w)).xxx,particle(a).xyz);
    if(oneWay.w!=0.f) v=fma(oneWay.xyz,(1.f/oneWay.w).xxx,v);
    if(!all(isfinite(v))) { fail(); return; }
    state[a]=asuint(v.x); state[a+1]=asuint(v.y); state[a+2]=asuint(v.z);
}
// Stable contact-to-slot permutation. Only indices move. Four mask
// words per digit are independent of the device's subgroup width.
groupshared uint bins[128];
uint permutation(uint pass) { return 4+40*p.limit+(pass&1)*p.limit; }
uint histogram() { return 4+42*p.limit; }
uint responses() { return histogram()+16*p.tiles; }
uint slotAt(uint index) { return rows[4+40*index+21]; }

void prefix(uint lane)
{
    uint span=(16*p.tiles+127)/128;
    uint first=lane*span,last=min(first+span,16*p.tiles);
    uint sum=0;
    for(uint i=first;i<last;++i) sum+=rows[histogram()+i];
    bins[lane]=sum;
    GroupMemoryBarrierWithGroupSync();
    for(uint d=1;d<128;d*=2)
    {
        uint add=0;
        if(lane>=d) add=bins[lane-d];
        GroupMemoryBarrierWithGroupSync();
        bins[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint base=bins[lane]-sum;
    for(uint k=first;k<last;++k)
    {
        uint next=rows[histogram()+k];
        rows[histogram()+k]=base;
        base+=next;
    }
}
void order(uint i,uint lane)
{
    uint tile=i>>7;
    if(tile>=p.tiles) return;
    uint src=i,digit=0;
    if(i<rows[2])
    {
        if(p.pass!=0) src=rows[permutation(p.pass-1)+i];
        digit=(slotAt(src)>>(4*p.pass))&15;
    }
    if(lane<64) bins[lane]=0;
    GroupMemoryBarrierWithGroupSync();
    uint bit=1u<<(lane&31),word=lane>>5;
    if(i<rows[2])
    {
        uint old;
        InterlockedOr(bins[4*digit+word],bit,old);
    }
    GroupMemoryBarrierWithGroupSync();
    if(p.stage==6)
    {
        if(lane<16)
        {
            uint count=0;
            for(uint k=0;k<4;++k) count+=countbits(bins[4*lane+k]);
            rows[histogram()+lane*p.tiles+tile]=count;
        }
    }
    else if(i<rows[2])
    {
        uint rank=rows[histogram()+digit*p.tiles+tile]+countbits(bins[4*digit+word]&(bit-1));
        for(uint k=0;k<word;++k) rank+=countbits(bins[4*digit+k]);
        rows[permutation(p.pass)+rank]=src;
    }
}
// Binary searches avoid any per-iteration clearing and also cover empty
// slots. Cache the intervals for the remaining iterations of the step.
uint lowerBound(uint slot)
{
    if(p.slots==1) return slot==0?0:rows[2];
    uint lo=0,hi=rows[2];
    while(lo<hi)
    {
        uint mid=(hi+lo)>>1;
        if(slotAt(rows[permutation(p.pass-1)+mid])<slot) lo=mid+1;
        else hi=mid;
    }
    return lo;
}
// A range of at least 128 rows contains exactly one tile boundary
// within its first 128 rows. Let that tile own the entire reduction.
// This avoids launching one workgroup per inactive body or using
// subgroup-width-dependent operations. Short ranges stay scalar.
groupshared float4 partialLinear[128];
groupshared float3 partialAngular[128];
// Accumulate velocity contributions with a local FP32 rounding correction.
// Preserve the original count/weight path independently from the vector sum.
void addResponse(inout float4 linear,inout float3 angular,inout float3 dl,inout float3 da,
                 float4 linValue,float3 angValue)
{
    precise float3 x=linValue.xyz-dl,l=linear.xyz+x;
    precise float3 y=angValue-da,w=angular+y;
    precise float3 errorL=(l-linear.xyz)-x,errorA=(w-angular)-y;
    dl=errorL;
    da=errorA;
    linear=float4(l,linear.w+linValue.w);
    angular=w;
}

void reduceLongRange(uint tileStart,uint lane)
{
    if(tileStart>=rows[2]) return;
    uint permutationBase=permutation(p.pass-1);
    uint slot=slotAt(rows[permutationBase+tileStart]);
    if(slot==0) return;
    uint a=responses()+10*slot,begin=rows[a],end=rows[a+1];
    if(end-begin<128 || tileStart-begin>=128) return;
    uint first=4+40*rows[permutationBase+begin];
    uint node=rows[first+22],tag=rows[first+23];
    precise float4 lin=0;
    precise float3 ang=0;
    precise float3 dl=0;
    precise float3 da=0;
    for(uint k=begin+lane;k<end;k+=128)
    {
        uint r=4+40*rows[permutationBase+k];
        if(node!=rows[r+22] || tag!=rows[r+23]) fail();
        addResponse(lin,ang,dl,da,loadRow(r+32),loadRow(r+36).xyz);
    }
    partialLinear[lane]=lin;
    partialAngular[lane]=ang;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=64;stride>0;stride>>=1)
    {
        if(lane<stride)
        {
            addResponse(lin,ang,dl,da,partialLinear[lane+stride],partialAngular[lane+stride]);
            partialLinear[lane]=lin;
            partialAngular[lane]=ang;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if(lane==0)
    {
        if(!all(isfinite(lin)) || !all(isfinite(ang))) { fail(); lin=0; ang=0; }
        save(a+2,lin);
        save(a+6,float4(ang,0));
    }
}
void reduceBody(uint slot)
{
    uint a=responses()+10*slot;
    uint begin=rows[a],end=rows[a+1];
    precise float4 lin=0;
    precise float3 ang=0;
    uint node=none,tag=0;
    if(p.applyVelocity!=0 && p.applyVelocity!=accumulateShared && p.links!=0) { fail(); return; }
    // Shared solver tables see all systems at the same velocity.
    // Carry the raw sum (including its weight) in submission order.
    uint offset=8*slot;
    if(p.applyVelocity>=accumulateShared)
    {
        lin=particle(offset);
        ang=particle(offset+4).xyz;
        node=~state[offset+7];
        if(node!=none && slot>=p.slots-p.links)
        {
            // The shared sum stores the node only. Recover its local link
            // index from the immutable contiguous slot range.
            if(node>=p.nodes || slot<table[4*node]) { fail(); return; }
            tag=((slot-table[4*node])<<1)|1u;
        }
    }
    if(slot!=0 && end-begin>=128)
    {
        uint r=4+40*rows[permutation(p.pass-1)+begin];
        if(node!=none && (node!=rows[r+22] || tag!=rows[r+23])) { fail(); return; }
        node=rows[r+22];
        tag=rows[r+23];
        lin+=loadRow(a+2);
        ang+=loadRow(a+6).xyz;
    }
    else if(slot!=0)
    {
        // rigidDeltaAccum.cu computes each segment's inclusive prefix
        // with offsets 1, 2, 4, 8, 16. Read back from its final lane
        // to reproduce that tree without a device subgroup assumption.
        uint base=permutation(p.pass-1);
        for(uint block=begin;block<end;)
        {
            uint blockEnd=min(end,(block|511u)+1),stop=blockEnd;
            precise float4 tail=0,prior=0,pair=0;
            precise float3 spin=0,priorSpin=0,pairSpin=0;
            uint group=0;
            while(stop>block)
            {
                uint start=max(block,(stop-1)&~31u);
                float4 sums[5];
                float3 torques[5];
                precise float4 l=0;
                precise float3 w=0;
                for(uint k=stop;k>start;--k)
                {
                    uint r=4+40*rows[base+k-1];
                    if(node!=none && (node!=rows[r+22] || tag!=rows[r+23])) { fail(); return; }
                    node=rows[r+22];
                    tag=rows[r+23];
                    l=loadRow(r+32);
                    w=loadRow(r+36).xyz;
                    uint used=stop-k;
                    if(used==0 && k==start+1) break;
                    [unroll] for(uint bit=0;bit<5;++bit)
                    {
                        if((used&(1u<<bit))!=0)
                        {
                            l+=sums[bit];
                            w+=torques[bit];
                        }
                        else if(k>start+1)
                        {
                            sums[bit]=l;
                            torques[bit]=w;
                            break;
                        }
                    }
                }
                // Up to four earlier 32-row groups precede the last
                // group in a short interval. Sum the two pairs first.
                if(group==0) { tail=l; spin=w; }
                else
                {
                    pair+=l;
                    pairSpin+=w;
                    if((group&1)==0 || start==block)
                    {
                        prior+=pair;
                        priorSpin+=pairSpin;
                        pair=0;
                        pairSpin=0;
                    }
                }
                ++group;
                stop=start;
            }
            lin+=tail+prior;
            ang+=spin+priorSpin;
            block=blockEnd;
        }
    }
    if(!all(isfinite(lin)) || !all(isfinite(ang))) { fail(); return; }
    if(p.applyVelocity==accumulateShared)
    {
        for(uint m=0;m<3;++m)
        {
            state[offset+m]=asuint(lin[m]);
            state[offset+4+m]=asuint(ang[m]);
        }
        state[offset+3]=asuint(lin.w);
        state[offset+7]=~node;
        return;
    }
    // Link impulses have the opposite sign to rigid velocity changes.
    // Feed the same vector to propagation and joint force accounting.
    float scale=((tag&1)!=0?-1.f:1.f)/max(1.f,lin.w);
    precise float3 dv=lin.xyz*scale,dw=ang*scale;
    save(a+2,float4(dv,lin.w));
    save(a+6,float4(dw,0));
    if(p.applyVelocity!=0 && slot!=0 && node!=none)
    {
        uint j=4*p.nodes+32*slot+16;
        float3 v=fma(lin.xyz,scale.xxx,body(j).xyz);
        float3 w=fma(ang,scale.xxx,body(j+4).xyz);
        if(!all(isfinite(v)) || !all(isfinite(w))) { fail(); return; }
        for(uint m=0;m<3;++m)
        {
            table[j+m]=asuint(v[m]);
            table[j+4+m]=asuint(w[m]);
        }
    }
    // Advance exactly once per group, even if its last system has no
    // contacts. The next TGS velocity iteration uses accumulated motion
    // but a projection time of zero. PGS snapshots before velocity solves.
    if(p.applyVelocity==finishShared && slot!=0 &&
       ((p.tgs!=0 && p.velocity==0) || p.capturePGS!=0))
    {
        uint base=4*p.nodes+32*slot,j=base+16;
        uint locks=table[base+7];
        float3 v=body(j).xyz,w=body(j+4).xyz;
        for(uint axis=0;axis<3;++axis)
            if((locks&(1u<<axis))!=0) v[axis]=0;
        // Match TgsBodies: angular displacement uses solver-space velocity.
        precise float3 motion=v*p.dt;
        if(p.tgs!=0) motion+=body(j+8).xyz;
        float3 spin=fma(w,p.dt.xxx,p.tgs!=0?body(j+12).xyz:float3(0));
        if(!all(isfinite(motion)) || !all(isfinite(spin))) { fail(); return; }
        for(uint m=0;m<3;++m)
        {
            table[j+8+m]=asuint(motion[m]);
            table[j+12+m]=asuint(spin[m]);
        }
    }
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint i=128*(group.x+p.width*group.y)+lane;
    if(p.stage==11)
    {
        // Publish velocities and motion together. Leave metadata,
        // inertia, the input pose and vector padding untouched.
        if(i==0 || i>=p.slots || data[0]!=0) return;
        uint a=4*p.nodes+32*i+16;
        for(uint m=0;m<3;++m)
        {
            state[a+m]=table[a+m];
            state[a+4+m]=table[a+4+m];
            state[a+8+m]=table[a+8+m];
            state[a+12+m]=table[a+12+m];
        }
        return;
    }
    if(p.stage==0)
    {
        if(i!=0) return;
        uint error=table[0]|data[0],count=data[1];
        if(error==0 && (count>p.limit || (p.live==0 && count!=0))) error=invalid;
        if(error==0 && (data[4]!=0 || data[4+p.live]!=count)) error=invalid;
        rows[0]=error; rows[1]=0; rows[2]=error!=0?0:count; rows[3]=0;
        return;
    }
    if(p.stage==2 || p.stage==3)
    {
        if(i!=0) return;
        uint error=rows[0]|rows[1]|table[0];
        if(p.stage==3) error|=table[1]|table[2];
        rows[0]=error;
        table[0]=error;
        return;
    }
    if(rows[0]!=0) return;
    if(p.stage==6 || p.stage==8) { order(i,lane); return; }
    if(p.stage==7) { prefix(lane); return; }
    if(p.stage==9)
    {
        if(i>=p.slots) return;
        rows[responses()+10*i]=lowerBound(i);
        rows[responses()+10*i+1]=lowerBound(i+1);
        return;
    }
    if(p.stage==12) { reduceLongRange(i-lane,lane); return; }
    if(p.stage==10) { if(i<p.slots) reduceBody(i); return; }
    if(p.stage==5) { if(i<p.live) accumulate(i); return; }
    if(i>=rows[2]) return;
    if(p.stage==1) prepare(i);
    else solve(i);
}
