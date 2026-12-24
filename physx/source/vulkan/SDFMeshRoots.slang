// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"
#include "SDFEditBasis.slangh"
struct Params { uint count,width,directions,limit,managers; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> atlas;
[[vk::binding(0,0)]] StructuredBuffer<uint4> meshes;
[[vk::binding(1,0)]] StructuredBuffer<uint4> descriptors;
[[vk::binding(2,0)]] RWStructuredBuffer<uint4> roots;

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint4 dispatch=descriptors[7*pc.directions+5*pc.managers];
    uint i=tid.x+tid.y*dispatch.x*128;
    if(i>=dispatch.w) return;
    if(i>=pc.count) { InterlockedOr(atlas[0],128u); return; }
    // Sorted ranges avoid an uploaded job record for every triangle.
    uint lo=0,hi=pc.directions;
    while(lo+1<hi)
    {
        uint mid=(lo+hi)/2;
        if(descriptors[5*mid+4].z<=i) lo=mid;
        else hi=mid;
    }
    uint4 range=descriptors[5*lo+4];
    uint local=i-range.z;
    uint src=5*pc.directions+2*lo;
    uint4 s=descriptors[src];
    if(local>=range.w || s.w>=pc.limit) { InterlockedOr(atlas[0],128u); return; }
    uint4 h=meshes[s.w];
    if(h.w>pc.limit-s.w || h.z!=range.w) { InterlockedOr(atlas[0],128u); return; }
    uint pos=s.w+h.w;
    if(h.y>pc.limit-pos || h.z>(pc.limit-pos-h.y)/3) { InterlockedOr(atlas[0],128u); return; }
    uint4 ids=meshes[pos+h.y+3*local];
    if(any(ids.xyz>=h.y) || ids.w>=h.z) { InterlockedOr(atlas[0],128u); return; }
    float4 r=asfloat(descriptors[src+1]),q=asfloat(descriptors[5*lo+2]);
    float3 t=asfloat(descriptors[5*lo+3].xyz);
    if((range.x&4)!=0)
    {
        uint rank=meshes[pos+h.y+3*local+2].z;
        if(rank>=range.w || range.y>=pc.managers) { InterlockedOr(atlas[0],128u); return; }
        // Keep BV32 storage order for the streaming reduction. Only the
        // compact reducer consumes this key. Mesh pairs have no face stream.
        uint frame=7*pc.directions+4*range.y;
        float4 relative=asfloat(descriptors[frame]);
        float3 offset=asfloat(descriptors[frame+1].xyz);
        EditBasis inv=editScale(asfloat(descriptors[5*lo+1]),editInverseScale(asfloat(descriptors[5*lo].xyz)));
        EditBasis sourceScale=editScale(r,asfloat(s.xyz));
        if((range.x&3)==3)
        {
            // The reverse pair targets the other field. Transform the
            // difference of the two world positions in that field's frame.
            uint first=descriptors[frame+3].x;
            if(first>=lo || lo-first!=1) { InterlockedOr(atlas[0],128u); return; }
            relative.xyz=-relative.xyz;
            offset=editOffset(q,asfloat(descriptors[5*first+3].xyz)-t);
        }
        // GuContactMeshMesh composes the two scales and the padded
        // relative rotation before transforming the source vertices.
        EditBasis fused=inv.compose(editPose(relative)).compose(sourceScale);
        float3 translation=inv.apply(offset);
        uint3 keys=uint3(rank,0,lo);
        [unroll] for(uint j=0;j<3;j++)
        {
            float3 point=fused.transform(asfloat(meshes[pos+ids[j]].xyz),translation);
            if(!all(isfinite(point))) InterlockedOr(atlas[0],128u);
            roots[3*i+j]=uint4(asuint(point),keys[j]);
        }
        return;
    }
    uint3 tags=uint3(ids.w,0,lo);
    [unroll] for(uint k=0;k<3;k++)
    {
        float3 p=asfloat(meshes[pos+ids[k]].xyz);
        float3 v=rotateInv(r,rotate(r,p)*asfloat(s.xyz));
        float3 point=(range.x&3)==3 ? v : rotate(q,v)+t;
        if(!all(isfinite(point))) InterlockedOr(atlas[0],128u);
        roots[3*i+k]=uint4(asuint(point),tags[k]);
    }
}
