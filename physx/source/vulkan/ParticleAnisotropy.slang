// SPDX-License-Identifier: Apache-2.0
// CUDA matrixDecomposition.cuh rotates the largest off-diagonal element
// four times. Ties and signs affect the returned axes even for spheres.
struct AxisPush
{
    uint length,width;
    float scale,minRadius,maxRadius;
};
[[vk::push_constant]] ConstantBuffer<AxisPush> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> covariance;
[[vk::binding(1,0)]] RWStructuredBuffer<float4> q1;
[[vk::binding(2,0)]] RWStructuredBuffer<float4> q2;
[[vk::binding(3,0)]] RWStructuredBuffer<float4> q3;

float3 columnAt(uint i)
{
    return asfloat(uint3(covariance[i],covariance[i+1],covariance[i+2]));
}

void rotateAxes(inout float3 a,inout float3 b,inout float3 other,
                inout float3 u,inout float3 v,uint i,uint j,uint k)
{
    float pivot=b[i];
    float d=(a[i]-b[j])*rcp(2.0f*pivot);
    float t=rcp(abs(d)+sqrt(fma(d,d,1.0f)));
    t=asfloat(asuint(t)|(asuint(d)&0x80000000u));
    float c=rsqrt(fma(t,t,1.0f)),s=t*c;
    a[i]=fma(t,pivot,a[i]);
    b[j]=fma(-t,pivot,b[j]);
    b[i]=0.0f; a[j]=0.0f;
    float x=a[k],y=b[k];
    // Round the sine products before the fused cosine terms on BOTH
    // columns. Reversing the FMA on the second column rotates nearly
    // degenerate eigenspaces even when both radii clamp to the same value.
    a[k]=fma(c,x,s*y);
    b[k]=fma(c,y,-s*x);
    other[i]=a[k]; other[j]=b[k];
    float3 old=u;
    u=fma(c.xxx,old,s*v);
    v=fma(c.xxx,v,-s*old);
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint lane=id.x+id.y*p.width;
    if(lane>=p.length) return;
    uint offset=10*lane;
    uint dst=covariance[offset];
    if(dst==0xffffffff) return;
    float3 a=columnAt(offset+1),b=columnAt(offset+4),c=columnAt(offset+7);
    float3 x=float3(1,0,0),y=float3(0,1,0),z=float3(0,0,1);
    for(uint step=0;step<4;++step)
    {
        float3 crossTerms=abs(float3(b.x,c.x,c.y));
        float largest=max(crossTerms.x,max(crossTerms.y,crossTerms.z));
        if(largest<1e-15f) break;
        if(crossTerms.x==largest) rotateAxes(a,b,c,x,y,0,1,2);
        else if(crossTerms.y==largest) rotateAxes(a,c,b,x,z,0,2,1);
        else rotateAxes(b,c,a,y,z,1,2,0);
    }
    float3 radii=clamp(p.scale*sqrt(max(float3(a.x,b.y,c.z),0.0f)),p.minRadius,p.maxRadius);
    q1[dst]=float4(x,radii.x);
    q2[dst]=float4(y,radii.y);
    q3[dst]=float4(z,radii.z);
}
