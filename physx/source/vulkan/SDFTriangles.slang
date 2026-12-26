// SPDX-License-Identifier: Apache-2.0
// One team owns a regular candidate and its refinement decision. No subgroup
// allocation or global append order affects the contact reduction stream.
#include "RigidMath.slangh"
struct Params { uint count,pairs,slots,width,level,keys; };
struct Triangle { float3 a; uint face; float3 b; uint sub; float3 c; uint pair; };
struct Pair
{
    float3 scale; float distance;
    float4 rotation,toB;
    float3 offset; uint slot;
    uint mode,manager; uint2 roots;
};
struct Candidate { float3 point; float separation; float3 normal; uint flags; };
[[vk::push_constant]] ConstantBuffer<Params> pc;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> atlas;
[[vk::binding(1,0)]] StructuredBuffer<Triangle> jobs;
[[vk::binding(2,0)]] StructuredBuffer<Pair> pairs;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> results;
#include "SDF.slangh"

float sq(float3 x) { return inner(x,x); }
float3 unitOrZero(float3 x)
{
    float n=sq(x);
    return n>0.0 ? x*rsqrt(n) : float3(0);
}
float3 vertex(float3 x,Pair p) { return rotateInv(p.rotation,rotate(p.rotation,x)/p.scale); }
float3 shape(float3 x,Pair p) { return rotateInv(p.rotation,rotate(p.rotation,x)*p.scale); }

#include "SDFTriangleSearch.slangh"

void subdivide(inout float3 a,inout float3 b,inout float3 c,uint sub,uint depth)
{
    [loop] for(uint j=depth;j>0;j--)
    {
        uint child=(sub>>(2*(j-1)))&3;
        float3 ab=(a+b)*0.5,bc=(b+c)*0.5,ca=(c+a)*0.5;
        if(child==0) { b=ab; c=ca; }
        else if(child==1) { a=ab; c=bc; }
        else if(child==2) { a=ca; b=bc; }
        else { a=ab; b=bc; c=ca; }
    }
}

#ifdef PX_SDF_EDIT
#include "SDFEdit.slangh"
#else
Candidate collide(SdfField s,Triangle t,Pair p,uint lane)
{
    Candidate r=(Candidate)0;
    float3 a=t.a,b=t.b,c=t.c;
    // The reverse centroid test uses getInverse().transform(v). The
    // closest-point search instead uses transformInv(v), which rounds
    // differently when the offset nearly cancels a vertex coordinate.
    if(p.mode==3)
    {
        float3 offset=rotateInv(p.toB,-p.offset);
        a=rotateInv(p.toB,a)+offset;
        b=rotateInv(p.toB,b)+offset;
        c=rotateInv(p.toB,c)+offset;
    }
    uint depth=t.sub>>26;
    subdivide(a,b,c,t.sub,depth);
    // Radii transform by the largest singular value of the inverse
    // scale. Keep the signs in vertex(), shape() and normal transforms.
    float3 extent=abs(p.scale);
    float scale=min(extent.x,min(extent.y,extent.z));
    float tolerance=p.distance/scale;
    float3 center=(a+b+c)*(1.0/3.0);
    float radius=sqrt(max(sq(a-center),max(sq(b-center),sq(c-center))))/scale;
    bool reject=sdfDistance(s,vertex(center,p))>=radius+tolerance;
#ifdef PX_SDF_TEAM
    reject=teamDecision(lane,0,reject);
#endif
    if(reject) return r;
    r.flags=1;
    if(p.mode==3)
    {
        a=rotateInv(p.toB,t.a-p.offset);
        b=rotateInv(p.toB,t.b-p.offset);
        c=rotateInv(p.toB,t.c-p.offset);
    }
    a=vertex(a,p);
    b=vertex(b,p);
    c=vertex(c,p);
    if(p.mode==1 && depth<8 && 256.0*max(sq(b-a),max(sq(c-b),sq(a-c)))>sq(s.upper-s.lower))
        r.flags|=4;
#ifdef PX_SDF_TEAM
    float3 point=search(s,a,b,c,lane);
#else
    float3 point=search(s,a,b,c);
#endif
    float3 boundary=clamp(point,s.lower,s.upper);
    float3 diff=point-boundary;
    float sep=sdfSample(s,(boundary-s.lower)*s.invDx);
#ifdef PX_SDF_TEAM
    if(teamDecision(lane,18,sep>=tolerance)) return r;
    float3 grad=unitOrZero(teamGradient(s,point,lane));
    if(lane!=0) return r;
#else
    if(sep>=tolerance) return r;
    float3 grad=unitOrZero(sdfRaw(s,point,false).xyz);
#endif
    float3 dir=unitOrZero(mad(grad,abs(sep),diff));
    // Exactly on the zero isosurface the displacement vanishes even
    // when the SDF has a well-defined normal. Use its limiting direction
    // before transforming to shape space and grouping contact patches.
    if(sep==0 && sq(diff)==0) dir=grad;
    sep+=inner(dir,diff);
    if(sep>=tolerance) return r;
    dir=vertex(dir,p);
    float n2=sq(dir);
    if(p.mode==1)
    {
        // Single-SDF mesh against a floor. Change the direction but preserve
        // the inverse-transpose length used to scale the separation.
        float3 n=orderedCross(b-a,c-a);
        float side=inner((s.upper+s.lower)*0.5-a,n);
        float3 d=vertex(n,p)*(side<0 ? 1.0 : -1.0);
        if(sq(d)>1.e-8) dir=unitOrZero(d)*sqrt(n2);
    }
    if(n2>0) { float inv=rsqrt(n2); sep*=inv; dir*=inv; }
    if(sep>=p.distance) return r;
    r.flags|=2;
    r.point=shape(point,p);
    if(p.mode>=2) r.point=rotate(p.toB,r.point)+p.offset;
    r.normal=p.mode>=2 ? rotate(p.toB,dir) : -dir;
    r.separation=sep;
    return r;
}
#endif

#ifndef PX_SDF_TEAM
[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
#else
[numthreads(6,1,1)]
void main(uint3 tid:SV_GroupID,uint lane:SV_GroupIndex)
#endif
{
    bool queued=pc.level!=0;
    uint width=pc.width,count=pc.count;
    if(queued)
    {
#ifdef PX_SDF_TEAM
        width=results[pc.level+8];
#else
#ifndef PX_SDF_EDIT
        // A nonempty team dispatch owns all regular candidates at this
        // depth, including the initial flag clear for mixed edit batches.
        if(results[pc.level+8]!=0) return;
#endif
        width=128*results[pc.level];
#endif
        count=results[pc.level+3];
    }
    uint i=tid.x+tid.y*width;
    if(i>=count) return;
    uint root=i,dst=i*8;
    if(queued)
    {
        dst=112+12*i+4;
#ifdef PX_SDF_EDIT
        if((pc.width&1)==0) results[dst+7]=0;
#else
#ifdef PX_SDF_TEAM
        if(lane==0)
#endif
            results[dst+7]=0;
#endif
        if(pc.level!=4) root=results[pc.keys+2*i];
        if(root>=pc.count) { InterlockedOr(atlas[0],1); return; }
    }
    Triangle t=jobs[root];
    if(queued && pc.level!=4) t.sub=results[pc.keys+2*i+1];
    uint depth=t.sub>>26;
    if(t.pair>=pc.pairs || depth>8 || (t.sub&0x3ffffffu)>=(1u<<(2*min(depth,8u))) ||
       !all(isfinite(t.a)) || !all(isfinite(t.b)) || !all(isfinite(t.c)))
    { InterlockedOr(atlas[0],1); return; }
    Pair p=pairs[t.pair];
    if(queued)
    {
        uint kernel=(p.mode&4)==0 ? 1u : 2u;
        if((pc.width&kernel)==0) { InterlockedOr(atlas[0],2); return; }
#ifdef PX_SDF_EDIT
        if(kernel!=2) return;
#else
        if(kernel!=1) return;
#endif
        p.mode&=~4u;
    }
    uint address=0;
    if(p.slot<pc.slots) address=atlas[1+p.slot];
    if(address==0 || p.mode>3 || (p.mode!=1 && depth!=0) || any(p.scale==0) ||
       !all(isfinite(p.scale)) || !isfinite(p.distance) || !all(isfinite(p.rotation)) ||
       !all(isfinite(p.toB)) || !all(isfinite(p.offset)))
    { InterlockedOr(atlas[0],2); return; }
    SdfField field=sdfLoad(address);
#ifdef PX_SDF_EDIT
    // The callback path measures grid positions from the cooked origin,
    // applying the dense half-cell shift only when sampling.
    field.lower=asfloat(uint3(atlas[address],atlas[address+1],atlas[address+2]));
    precise float3 upper=field.lower+field.dx*float3(field.dims-uint(field.block==0));
    field.upper=upper;
    Candidate r=collide(field,t,p);
#elif defined(PX_SDF_TEAM)
    Candidate r=collide(field,t,p,lane);
    if(lane!=0) return;
#else
    Candidate r=collide(field,t,p,0);
#endif
    if(!all(isfinite(r.point)) || !all(isfinite(r.normal)) || !isfinite(r.separation))
    { InterlockedOr(atlas[0],4); return; }
    if(queued)
    {
        results[dst-4]=root;
        results[dst-3]=t.sub;
        results[dst-2]=t.face;
        results[dst-1]=t.pair;
    }
    for(uint axis=0;axis<3;axis++)
    {
        results[dst+axis]=asuint(r.point[axis]);
        results[dst+4+axis]=asuint(r.normal[axis]);
    }
    results[dst+3]=asuint(r.separation);
    results[dst+7]=r.flags;
}
