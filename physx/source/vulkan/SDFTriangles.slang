// SPDX-License-Identifier: Apache-2.0
// One invocation owns a candidate and its refinement decision. No subgroup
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

float3 projectBary(float3 x)
{
    // Orthogonal projection onto u+v+w=1, followed by edge/vertex clamping.
#ifdef PX_SDF_EDIT
    precise float3 projected=x-(1.0/3.0)*(x.x+x.y+x.z-1.0);
    x=projected;
#else
    x=mad(-(1.0/3.0),x.x+x.y+x.z-1.0,x);
#endif
    if(x.y<0 && x.z<0) return float3(1,0,0);
    if(x.x<0 && x.z<0) return float3(0,1,0);
    if(x.x<0 && x.y<0) return float3(0,0,1);
    if(any(x<0))
    {
        uint i=x.x<0 ? 0 : (x.y<0 ? 1 : 2);
        x=mad(0.5,x[i],x);
        x[i]=0;
        if(x.x>1) return float3(1,0,0);
        if(x.y>1) return float3(0,1,0);
        if(x.z>1) return float3(0,0,1);
    }
    return x;
}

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
float3 search(SdfField s,float3 a,float3 b,float3 c)
{
    const float third=1.0/3.0;
    float3 center=(a+b+c)*third;
    float4 dist;
    [loop] for(uint i=0;i<4;i++)
        dist[i]=sdfDistance(s,i==0 ? a : (i==1 ? b : (i==2 ? c : center)));
    float3 p=center,uvw=third;
    if(dist.x<min(dist.y,min(dist.z,dist.w))) { p=a; uvw=float3(1,0,0); }
    else if(dist.y<min(dist.z,dist.w)) { p=b; uvw=float3(0,1,0); }
    else if(dist.z<dist.w) { p=c; uvw=float3(0,0,1); }
    float r2=max(sq(a-p),max(sq(b-p),sq(c-p)));
    if(r2==0) return p;
    // Preserve the rounded length before taking its reciprocal, as in
    // PxVec3::normalize. Direct rsqrt can move the next sample across a
    // texture rounding boundary and change the search direction.
    precise float diameter=2.0*sqrt(r2);
    float stepSize=1.0/max(diameter,1.17549435e-38);
    [loop] for(uint iter=0;iter<16;iter++)
    {
        float3 grad=sdfRaw(s,p,false).xyz;
        float g2=sq(grad);
        precise float magnitude=sqrt(g2);
        grad=magnitude>0 ? grad*(1.0/max(magnitude,1.17549435e-38)) : float3(0.571846586,0.705545099,0.418566116);
        float3 deriv=float3(inner(grad,a-p),inner(grad,b-p),inner(grad,c-p));
        float3 updated=projectBary(mad(-stepSize,deriv,uvw));
        p=mad(c,updated.z,mad(a,updated.x,b*updated.y));
        if(sq(uvw-updated)<1.e-3*1.e-3) break;
        uvw=updated;
        stepSize*=0.8;
    }
    return p;
}

Candidate collide(SdfField s,Triangle t,Pair p)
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
    if(sdfDistance(s,vertex(center,p))>=radius+tolerance) return r;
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
    float3 point=search(s,a,b,c);
    float3 boundary=clamp(point,s.lower,s.upper);
    float3 diff=point-boundary;
    float sep=sdfSample(s,(boundary-s.lower)*s.invDx);
    if(sep>=tolerance) return r;
    float3 grad=unitOrZero(sdfRaw(s,point,false).xyz);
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

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    bool queued=pc.level!=0;
    uint width=pc.width,count=pc.count;
    if(queued) { width=128*results[pc.level]; count=results[pc.level+3]; }
    uint i=tid.x+tid.y*width;
    if(i>=count) return;
    uint root=i,dst=i*8;
    if(queued)
    {
        dst=112+12*i+4;
#ifdef PX_SDF_EDIT
        if((pc.width&1)==0) results[dst+7]=0;
#else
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
#endif
    Candidate r=collide(field,t,p);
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
