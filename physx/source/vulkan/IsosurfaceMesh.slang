// SPDX-License-Identifier: Apache-2.0
// A linked incidence list holds exactly one entry for each triangle
// corner. Sort by corner then triangle index to preserve the CUDA kernel's
// outer loop over corners, then gather in deterministic order.
// No floating-point atomics, subgroup-width assumptions or valence limit.
struct Push { uint stage,width,capacity; float blend; };
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> work;
[[vk::binding(1,0)]] StructuredBuffer<uint> indices;
[[vk::binding(2,0)]] StructuredBuffer<float4> source;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> result;

uint link(uint corner) { return 4+p.capacity+corner; }
uint orderKey(uint corner)
{
    // The storage range bound limits the triangle index to < 2^30.
    return corner==0xffffffff?corner:((corner%3)<<30)|(corner/3);
}

void sortCorners(uint v)
{
    uint cursor=work[4+v],head=0xffffffff;
    while(cursor!=0xffffffff)
    {
        uint next=work[link(cursor)];
        if(orderKey(cursor)<orderKey(head))
        {
            work[link(cursor)]=head;
            head=cursor;
        }
        else
        {
            uint pos=head;
            while(orderKey(work[link(pos)])<orderKey(cursor)) pos=work[link(pos)];
            work[link(cursor)]=work[link(pos)];
            work[link(pos)]=cursor;
        }
        cursor=next;
    }
    work[4+v]=head;
}

float inner(float3 a,float3 b)
{
    return fma(a.z,b.z,fma(a.x,b.x,a.y*b.y));
}
float3 unit(float3 x,float floorValue)
{
    float d=max(floorValue,sqrt(inner(x,x)));
    return d>0.f?x*(1.f/d):x;
}
float inverseRoot(float x)
{
    // __frsqrt_rn in the source angle weight needs the residual of
    // y*y, not just a reciprocal square root estimate. Normalize the
    // exponent in pairs of bits to avoid overflow in that residual.
    uint bits=asuint(x);
    if(x<1.17549435e-38f || !isfinite(x)) return rsqrt(x);
    uint scaled=(bits&0xffffffu)|0x3f000000u;
    float a=asfloat(scaled);
    float y=rsqrt(a);
    precise float square=y*y;
    float residual=fma(-a,fma(y,y,-square),fma(-a,square,1.0f));
    float refined=fma(fma(0.375f,residual,0.5f),y*residual,y);
    return asfloat(asuint(refined)+asuint((int(scaled)-int(bits))>>1));
}
float weight(float3 x,float3 y)
{
    float d2=inner(x,x)*inner(y,y);
    if(d2==0.f) return 0.f;
    float c=inner(x,y)*inverseRoot(d2);
    return max(0.f,fma(fma(-0.69813170079773212f*c,c,-0.87266462599716477f),c,1.5707963267948966f));
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if(work[0]!=0) return;
    uint i=id.x+id.y*p.width;
    if(p.stage==0)
    {
        if(i>=3*work[2]) return;
        uint old;
        InterlockedExchange(work[4+indices[i]],i,old);
        work[link(i)]=old;
        return;
    }
    if(i>=work[1]) return;
    if(p.stage==6) { work[4+i]=0xffffffff; return; }
    if(p.stage==1) { sortCorners(i); return; }
    if(p.stage==5) { result[i]=source[i]; return; }
    float3 sum=float3(0.f);
    float total=0.f;
    // Compensate both reductions, including at high-valence vertices.
    precise float3 error=0;
    precise float remainder=0;
    uint cursor=work[4+i];
    while(cursor!=0xffffffff)
    {
        uint base=3*(cursor/3);
        float3 x=source[indices[base]].xyz;
        float3 y=source[indices[base+1]].xyz;
        float3 z=source[indices[base+2]].xyz;
        if(p.stage==2)
        {
            float3 a=cursor==base?y:(cursor==base+1?z:x);
            float3 b=cursor==base?z:(cursor==base+1?x:y);
            float3 v=source[i].xyz;
            // Accumulate midpoint displacements. Adding the world
            // origin at every corner magnifies translation roundoff.
            float3 da=a-v,db=b-v;
            float w=weight(da,db);
            precise float3 contribution=w*(0.5f*(da+db));
            precise float3 corrected=contribution-error;
            precise float3 updated=sum+corrected;
            error=(updated-sum)-corrected;
            sum=updated;
            precise float correctedWeight=w-remainder;
            precise float updatedWeight=total+correctedWeight;
            remainder=(updatedWeight-total)-correctedWeight;
            total=updatedWeight;
        }
        else if(p.stage==3)
        {
            float3 a=y-x,b=z-x;
            sum+=fma(a.yzx,b.zxy,-a.zxy*b.yzx);
        }
        else sum+=unit(x+y+z,0.f);
        cursor=work[link(cursor)];
    }
    if(p.stage==2)
    {
        float3 v=source[i].xyz;
        if(total>0.f)
        {
            float inv=1.f/total;
            float3 average=fma(sum,inv.xxx,v);
            // When an axis is stationary, blending two copies of its
            // coordinate can still move it by an ulp. Apply the local
            // displacement in one operation to preserve planar symmetry.
            if(any(average==v)) v=fma(p.blend.xxx,sum*inv,v);
            else
            {
                // Match the original blend's per-component FMA order.
                float retained=1.f-p.blend;
                v.x=fma(retained,v.x,p.blend*average.x);
                v.yz=fma(p.blend.xx,average.yz,retained*v.yz);
            }
        }
        result[i]=float4(v,0.f);
    }
    else result[i]=float4(unit(sum,1e-6f),0.f);
}
