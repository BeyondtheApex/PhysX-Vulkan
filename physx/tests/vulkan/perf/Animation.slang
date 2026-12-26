// SPDX-License-Identifier: Apache-2.0
// Direct reads pack quaternion xyzw and translation xyz, with no padding.
// Each frame contains n row-major affine matrices and one status word.
struct Params { uint count, src, dst; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> poses;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> matrices;
[numthreads(128,1,1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i=tid.x;
    if(i>=p.count) return;
    uint status=poses[p.src+7*p.count];
    if(i==0) matrices[p.dst+12*p.count]=status;
    if(status!=0) return;
    uint s=p.src+7*i,d=p.dst+12*i;
    float x=asfloat(poses[s]),y=asfloat(poses[s+1]),z=asfloat(poses[s+2]),w=asfloat(poses[s+3]);
    matrices[d]=asuint(1-2*(y*y+z*z));
    matrices[d+1]=asuint(2*(x*y-z*w));
    matrices[d+2]=asuint(2*(x*z+y*w));
    matrices[d+3]=poses[s+4];
    matrices[d+4]=asuint(2*(x*y+z*w));
    matrices[d+5]=asuint(1-2*(x*x+z*z));
    matrices[d+6]=asuint(2*(y*z-x*w));
    matrices[d+7]=poses[s+5];
    matrices[d+8]=asuint(2*(x*z-y*w));
    matrices[d+9]=asuint(2*(y*z+x*w));
    matrices[d+10]=asuint(1-2*(x*x+y*y));
    matrices[d+11]=poses[s+6];
}
