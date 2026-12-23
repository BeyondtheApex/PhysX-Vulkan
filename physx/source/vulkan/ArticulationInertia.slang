// SPDX-License-Identifier: Apache-2.0
#include "RigidMath.slangh"

struct Params
{
    float4 gravityDt;
    uint trees,links,dofs,substeps;
    uint phase,rowSize,local;
};
struct Tree { uint first,count,dof,dofs; };
struct Link
{
    uint tree,parent,dof,dofs;
    uint4 flags;
    float4 position,rotation,inverseInertiaMass,angular,linear,rw;
    float4 dampingLimits,externalLinear,externalAngular;
};
struct Dof { float4 angularSpeed,linear; };
[[vk::push_constant]] ConstantBuffer<Params> p;
[[vk::binding(0,0)]] StructuredBuffer<Tree> trees;
[[vk::binding(1,0)]] StructuredBuffer<Link> links;
[[vk::binding(2,0)]] StructuredBuffer<Dof> motion;
// One status vector, one COM/inverse mass per tree, then 15 vectors per link.
[[vk::binding(3,0)]] RWStructuredBuffer<uint4> scratch;
void fail(uint mask)
{
    InterlockedOr(scratch[0].x,mask);
    // Only read a phase's flag after the corresponding dispatch barrier.
    if(p.phase==0) InterlockedOr(scratch[0].y,mask);
    if(p.phase==1) InterlockedOr(scratch[0].z,mask);
    if(p.phase==2) InterlockedOr(scratch[0].w,mask);
}
uint base(uint i) { return 1+p.trees+15*i; }
void put(uint dst,float4 v)
{
    if(!all(isfinite(v))) fail(8);
    scratch[dst]=asuint(v);
}
void spatial(uint dst,float3 a,float3 b)
{
    put(dst,float4(a,0));
    put(dst+1,float4(b,0));
}
bool valid(Tree t)
{
    return t.count!=0 && t.first<p.links && t.count<=p.links-t.first &&
           t.dof<=p.dofs && t.dofs<=p.dofs-t.dof;
}

// Prefix ranges are validated across the entire batch before writing indexed
// motion data. A corrupt tree must never cause cross-tree write races.
bool validRange(uint a,Tree t)
{
    if(!valid(t) || (a==0 && (t.first!=0 || t.dof!=0)) ||
       (a+1==p.trees && (t.first+t.count!=p.links || t.dof+t.dofs!=p.dofs))) return false;
    if(a!=0)
    {
        Tree prev=trees[a-1];
        if(prev.first+prev.count!=t.first || prev.dof+prev.dofs!=t.dof) return false;
    }
    return true;
}

uint velocityBase(uint i) { return base(p.links)+3*i; }
uint worldBase(uint j) { return velocityBase(p.links)+2*j; }

void propagate(uint a)
{
    Tree t=trees[a];
    // The tightest nonzero joint speed constraint scales *all* axes of a tree.
    float ratio=1;
    for(uint j=t.dof;j<t.dof+t.dofs;++j)
    {
        Dof d=motion[j];
        float speed=abs(d.angularSpeed.w);
        if(!all(isfinite(d.angularSpeed)) || !all(isfinite(d.linear)) || d.linear.w<0)
        { fail(8); return; }
        if(speed>0) ratio=min(ratio,d.linear.w/speed);
    }
    uint cursor=t.dof;
    for(uint i=t.first;i<t.first+t.count;++i)
    {
        Link l=links[i];
        bool root=i==t.first;
        if(l.tree!=a || (root && (l.parent!=i || l.dofs!=0)) ||
           (!root && (l.parent<t.first || l.parent>=i))) { fail(2); return; }
        if(l.dof!=cursor || l.dofs>t.dof+t.dofs-cursor) { fail(4); return; }
        float3 w=l.angular.xyz,v=l.linear.xyz,rw=0;
        if(!root)
        {
            rw=l.position.xyz-links[l.parent].position.xyz;
            uint parent=velocityBase(l.parent);
            w=asfloat(scratch[parent].xyz);
            // PhysX translates by -rw. Form omega x rw so the negative
            // product rounds before the fused multiply-add.
            v=asfloat(scratch[parent+1].xyz)+orderedCross(w,rw);
            for(uint k=0;k<l.dofs;++k)
            {
                Dof d=motion[cursor];
                precise float speed=d.angularSpeed.w*ratio;
                float3 aw=rotate(l.rotation,d.angularSpeed.xyz);
                float3 vw=rotate(l.rotation,d.linear.xyz);
                w=mad(aw,speed.xxx,w);
                v=mad(vw,speed.xxx,v);
                put(worldBase(cursor),float4(aw,speed));
                put(worldBase(cursor)+1,float4(vw,0));
                ++cursor;
            }
        }
        spatial(velocityBase(i),w,v);
        put(velocityBase(i)+2,float4(rw,0));
    }
    if(cursor!=t.dof+t.dofs) fail(4);
}

void computeLink(uint i)
{
    Link l=links[i];
    if(l.tree>=p.trees) { fail(1); return; }
    Tree t=trees[l.tree];
    if(!valid(t) || i<t.first || i-t.first>=t.count) { fail(1); return; }
    bool root=i==t.first;
    if((root && (l.parent!=i || l.dofs!=0)) || (!root && (l.parent<t.first || l.parent>=i)) ||
       (l.flags.x&~7u)!=0) { fail(2); return; }
    if(l.dof<t.dof || l.dof>t.dof+t.dofs || l.dofs>t.dof+t.dofs-l.dof ||
       (root && l.dof!=t.dof) || (i+1==t.first+t.count && l.dof+l.dofs!=t.dof+t.dofs))
    { fail(4); return; }
    if(!root)
    {
        if(links[i-1].dof+links[i-1].dofs!=l.dof) { fail(4); return; }
    }
    if(p.local!=0)
    {
        l.angular=asfloat(scratch[velocityBase(i)]);
        l.linear=asfloat(scratch[velocityBase(i)+1]);
        l.rw=asfloat(scratch[velocityBase(i)+2]);
    }
    float4 inv=l.inverseInertiaMass;
    float4 limits=l.dampingLimits;
    bool hasAccel=(l.flags.x&2)!=0;
    float q2=inner(l.rotation.xyz,l.rotation.xyz)+l.rotation.w*l.rotation.w;
    if(!all(isfinite(inv)) || any(inv<0) || !all(isfinite(limits)) || any(limits<0) ||
       !isfinite(q2) || abs(q2-1)>1.e-2 || !all(isfinite(l.position.xyz)) ||
       !all(isfinite(l.angular.xyz)) || !all(isfinite(l.linear.xyz)) ||
       (!root && !all(isfinite(l.rw.xyz))) ||
       (hasAccel && (!all(isfinite(l.externalLinear.xyz)) || !all(isfinite(l.externalAngular.xyz)))))
    { fail(8); return; }

    float4 diag=select(inv==0,float4(0),1.0/select(inv==0,float4(1),inv));
    float m=diag.w;
    float3 x,y,z;
    rotationRows(l.rotation,x,y,z);
    precise float3 ax=x*diag.xyz,ay=y*diag.xyz,az=z*diag.xyz;
    float3 c0=float3(inner(ax,x),inner(ax,y),inner(ax,z));
    float3 c1=float3(c0.y,inner(ay,y),inner(ay,z));
    float3 c2=float3(c0.z,c1.z,inner(az,z));
    uint dst=base(i);
    put(dst,float4(c0,m));
    put(dst+1,float4(c1,0));
    put(dst+2,float4(c2,0));

    float3 ca=0,cl=0;
    if(!root)
    {
        float3 w=links[l.parent].angular.xyz;
        if(p.local!=0) w=asfloat(scratch[velocityBase(l.parent)].xyz);
        cl=orderedCross(w,orderedCross(w,l.rw.xyz));
        if(l.dofs!=0)
        {
            float3 a=0,v=0;
            for(uint j=0;j<l.dofs;++j)
            {
                Dof d;
                if(p.local!=0)
                {
                    d.angularSpeed=asfloat(scratch[worldBase(l.dof+j)]);
                    d.linear=asfloat(scratch[worldBase(l.dof+j)+1]);
                }
                else d=motion[l.dof+j];
                if(!all(isfinite(d.angularSpeed)) || !all(isfinite(d.linear.xyz))) { fail(8); return; }
                a=mad(d.angularSpeed.xyz,d.angularSpeed.www,a);
                v=mad(d.linear.xyz,d.angularSpeed.www,v);
            }
            ca=orderedCross(w,a);
            cl+=2.0*orderedCross(w,v)+orderedCross(a,v);
        }
    }
    spatial(dst+3,ca,cl);

    float dt=p.gravityDt.w,invDt=1.0/dt;
    float3 w=l.angular.xyz,v=l.linear.xyz;
    float wa=inner(w,w),vl=inner(v,v);
    // Preserve the rounded sqrt before taking the reciprocal. Folding this
    // pair to rsqrt perturbs gyroscopic torques and the velocity limits.
    precise float mag=sqrt(wa);
    precise float3 normalized=mag>0?w*(1.0/max(mag,1.17549435e-38)):w;
    precise float3 va=normalized*min(mag,invDt);
    float3 gyro=orderedCross(va,transform(c0,c1,c2,va));
    precise float3 force=(l.flags.x&1)!=0?float3(0):-p.gravityDt.xyz*m;
    float3 torque=0;
    if(hasAccel)
    {
        force=mad(-l.externalLinear.xyz,m.xxx,force);
        torque=transform(c0,c1,c2,-l.externalAngular.xyz);
    }
    float3 df=0,da=0;
    if(any(limits.xy>0))
    {
        float2 damp=min(limits.xy,invDt);
        precise float3 damped=v*damp.x;
        precise float3 correction=force*damp.x*dt;
        df=mad(damped,m.xxx,-correction);
        da=mad(-torque*damp.y,dt.xxx,transform(c0,c1,c2,w*damp.y));
    }
    if(wa>limits.w)
    {
        float s=mad(-sqrt(limits.w),1.0/max(mag,1.17549435e-38),1.0);
        da=mad(transform(c0,c1,c2,w)*s,invDt.xxx,da);
    }
    if(vl>limits.z)
    {
        float s=mad(-sqrt(limits.z),1.0/max(sqrt(vl),1.17549435e-38),1.0);
        df=mad(v*m*s,invDt.xxx,df);
    }
    if(p.substeps==0) { df+=force; da+=torque; }
    spatial(dst+5,df,da);
    spatial(dst+7,float3(0),gyro);
    spatial(dst+9,df,da+gyro);
    spatial(dst+11,p.substeps!=0?force:float3(0),p.substeps!=0?torque:float3(0));
    bool retain=hasAccel && (l.flags.x&4)!=0;
    spatial(dst+13,retain?l.externalLinear.xyz:float3(0),retain?l.externalAngular.xyz:float3(0));
}

void center(uint a)
{
    Tree t=trees[a];
    if(!validRange(a,t)) { fail(1); return; }
    // Keep the CUDA link order even for trees spanning multiple workgroups.
    float3 com=0;
    precise float total=0;
    for(uint j=t.first;j<t.first+t.count;++j)
    {
        float m=asfloat(scratch[base(j)].w);
        com=mad(links[j].position.xyz,m.xxx,com);
        total+=m;
    }
    if(!(total>0) || !isfinite(total)) { fail(16); return; }
    float im=1.0/total;
    put(1+a,float4(com*im,im));
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint i=tid.x+p.rowSize*tid.y;
    if(p.phase==0)
    {
        if(i<p.trees) { if(!validRange(i,trees[i])) fail(1); }
        return;
    }
    if(scratch[0].y!=0) return;
    if(p.phase==1) { if(i<p.trees) propagate(i); return; }
    if(scratch[0].z!=0) return;
    if(p.phase==2) { if(i<p.links) computeLink(i); }
    else if(i<p.trees && scratch[0].w==0) center(i);
}
