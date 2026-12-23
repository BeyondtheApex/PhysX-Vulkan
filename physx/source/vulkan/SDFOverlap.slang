// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "SDFGjk.slangh"
#include "SDFMeshScan.slangh"
struct Params { uint count,width,directions,limit,managers; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] StructuredBuffer<uint4> packet;
[[vk::binding(1,0)]] StructuredBuffer<float4> poses;
[[vk::binding(2,0)]] StructuredBuffer<uint4> meshes;
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> descriptors;

bool box(uint shape,float4 q,float3 t,bool transformToB,out BoxCorners result)
{
    result=(BoxCorners)0;
    uint base=packet[shape+2].x;
    if(base>=pc.limit || pc.limit-base<2) return false;
    uint4 h=meshes[base],root=meshes[base+1];
    if(h.x==0 || root.x>=pc.limit-base || root.y==0 || root.y>32 ||
       root.y>(pc.limit-base-root.x)/2) return false;
    uint start=base+root.x;
    float3 low=asfloat(meshes[start].xyz),high=asfloat(meshes[start+1].xyz);
    [loop] for(uint i=1;i<root.y;++i)
    {
        low=min(low,asfloat(meshes[start+2*i].xyz));
        high=max(high,asfloat(meshes[start+2*i+1].xyz));
    }
    float3 scale=asfloat(packet[shape].xyz);
    float4 r=asfloat(packet[shape+1]);
    bool valid=all(low<=high);
    [unroll] for(uint j=0;j<8;++j)
    {
        float3 p=float3((j&1)!=0 ? low.x : high.x,(j&2)!=0 ? low.y : high.y,(j&4)!=0 ? low.z : high.z);
        float3 v=rotateInv(r,rotate(r,p)*scale);
        if(transformToB) v=rotate(q,v)+t;
        valid=valid && all(isfinite(v));
        result.v[j]=v;
    }
    return valid;
}

uint3 overlap(uint a,uint b)
{
    uint ia=2*packet[a].w,ib=2*packet[b].w;
    float4 qa=poses[ia],pa=poses[ia+1],qb=poses[ib],pb=poses[ib+1];
    float4 q=product(float4(-qb.xyz,qb.w),qa);
    float3 t=rotateInv(qb,pa.xyz-pb.xyz);
    BoxCorners x,y;
    bool validA=box(a,q,t,true,x);
    bool validB=box(b,q,t,false,y);
    if(!validA || !validB || !isfinite(pa.w+pb.w)) return uint3(4,0,0);
    return classify(x,y,t,pa.w+pb.w);
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID,uint lane:SV_GroupIndex)
{
    uint i=tid.x+tid.y*pc.width;
    if((i&~127u)>=pc.count) return;
    uint3 result=0;
    uint n=0;
    if(i<pc.count)
    {
        uint start=9*i;
        result=overlap(start,start+4);
        uint4 x=packet[start+2],y=packet[start+6];
        if(result.x>0 && result.x<4)
            n=(y.y!=0xffffffffu ? x.w : 0)+(x.y!=0xffffffffu ? y.w : 0);
    }
    uint total;
    uint offset=rankRoots(lane,n,total);
    uint base=7*pc.directions+4*pc.count;
    if(i<pc.count) descriptors[base+i]=uint4(result,offset);
    if(lane==0) descriptors[base+pc.count+1+i/128]=uint4(total,0,0,0);
}
