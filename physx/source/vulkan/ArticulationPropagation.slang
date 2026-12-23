// SPDX-License-Identifier: Apache-2.0
#include "Articulation.slangh"

// Explicit columns keep PxMat33 storage independent of shader matrix layout.
// A spatial matrix stores [a b; c transpose(a)] in PhysX force/motion order.
struct Mat { float3 x,y,z; };
struct Matrix { Mat a,b,c; };
struct Pair { float3 top,bottom; };
Mat columns(float3 x,float3 y,float3 z)
{
    Mat m={x,y,z};
    return m;
}
Mat trans(Mat m)
{
    return columns(float3(m.x.x,m.y.x,m.z.x),float3(m.x.y,m.y.y,m.z.y),float3(m.x.z,m.y.z,m.z.z));
}
Mat plus(Mat a,Mat b) { return columns(a.x+b.x,a.y+b.y,a.z+b.z); }
Mat minus(Mat a,Mat b) { return columns(a.x-b.x,a.y-b.y,a.z-b.z); }
Mat scale(Mat a,float s) { return columns(a.x*s,a.y*s,a.z*s); }
float3 apply(Mat a,float3 v) { return transform(a.x,a.y,a.z,v); }
Mat product3(Mat a,Mat b) { return columns(apply(a,b.x),apply(a,b.y),apply(a,b.z)); }
Mat symmetric(Mat a) { return scale(plus(a,trans(a)),0.5); }
Mat identity3() { return columns(float3(1,0,0),float3(0,1,0),float3(0,0,1)); }
Mat inverseSym(Mat m)
{
    float3 a=orderedCross(m.y,m.z),b=orderedCross(m.z,m.x),c=orderedCross(m.x,m.y);
    float det=inner(a,m.x);
    if(det==0) return identity3();
    return scale(columns(a,float3(a.y,b.y,b.z),float3(a.z,b.z,c.z)),1.0/det);
}
// PxMat33::getInverse computes the full adjugate, including for a spherical
// joint with a locked axis. Preserve the SDK's singular identity branch.
Mat inverseJoint(Mat m)
{
    float3 x=m.x,y=m.y,z=m.z;
    float3 a=orderedCross(y,z);
    // The determinant and transposed adjugate share the signed xz
    // minor. Round both products before subtraction in this component.
    precise float minor=y.z*z.x-y.x*z.z;
    a.y=minor;
    float det=inner(x,a);
    if(det==0) return identity3();
    precise float3 xz=x.zzy*z.yxx,xy=x.zzy*y.yxx;
    float3 b=mad(x.yxx,z.zzy,-xz)*float3(-1,1,-1);
    float3 c=mad(x.yxx,y.zzy,-xy)*float3(1,-1,1);
    return trans(scale(columns(a,b,c),1.0/det));
}
Matrix inverseRoot(Matrix m)
{
    Mat aa=inverseSym(symmetric(m.c));
    Mat z=product3(scale(m.a,-1),aa);
    Mat ll=inverseSym(plus(symmetric(m.b),product3(z,trans(m.a))));
    Mat la=product3(ll,z);
    Matrix result={trans(la),plus(aa,product3(trans(z),la)),ll};
    return result;
}
Pair pairOf(float3 top,float3 bottom)
{
    Pair v={top,bottom};
    return v;
}
Pair addPair(Pair a,Pair b) { return pairOf(a.top+b.top,a.bottom+b.bottom); }
Pair accumulate(Pair a,Pair b,float s)
{
    return pairOf(mad(b.top,s.xxx,a.top),mad(b.bottom,s.xxx,a.bottom));
}
Pair multiplySpatial(Matrix m,Pair v)
{
    return pairOf(apply(m.a,v.top)+apply(m.b,v.bottom),
                  apply(m.c,v.top)+apply(trans(m.a),v.bottom));
}
float project(Pair a,Pair b) { return inner(a.bottom,b.top)+inner(a.top,b.bottom); }
Mat readMat(uint i) { return columns(read3(i),read3(i+1),read3(i+2)); }
Matrix readMatrix(uint i)
{
    Matrix m={readMat(i),readMat(i+3),readMat(i+6)};
    return m;
}
void writeMat(uint i,Mat m)
{
    put(i,float4(m.x,0)); put(i+1,float4(m.y,0)); put(i+2,float4(m.z,0));
}
void writeMatrix(uint i,Matrix m)
{
    writeMat(i,m.a); writeMat(i+3,m.b); writeMat(i+6,m.c);
}
Pair readPair(uint i) { return pairOf(read3(i),read3(i+1)); }
Pair axis(uint j)
{
    if(p.local!=0) return readPair(worldBase(j));
    return pairOf(motion[j].angularSpeed.xyz,motion[j].linear.xyz);
}

Mat outerAdd(Mat m,float3 a,float3 b)
{
    return columns(mad(a,b.xxx,m.x),mad(a,b.yyy,m.y),mad(a,b.zzz,m.z));
}
void projectJoint(Link l,inout Matrix inertia,inout Pair ext,inout Pair bias)
{
    if(l.dofs==0) return;
    Pair isCol[3];
    Pair s[3];
    float3 qe=0,qi=0;
    [unroll] for(uint j=0;j<3;++j)
    {
        if(j<l.dofs)
        {
            s[j]=axis(l.dof+j);
            isCol[j]=multiplySpatial(inertia,s[j]);
            float3 params=motion[l.dof+j].armatureEffort.xyz;
            if(!all(isfinite(params)) || params.x<0) { fail(32); return; }
            qe[j]=-project(s[j],ext);
            qi[j]=(p.substeps!=0?0:params.y)-project(s[j],bias);
        }
    }

    Mat inv;
    bool ball=l.flags.y==4;
    if(!ball)
    {
        float d=project(s[0],isCol[0])+motion[l.dof].armatureEffort.x;
        inv=columns(float3(d>0?1.0/d:0,0,0),float3(0),float3(0));
    }
    else
    {
        float3 col[3];
        [unroll] for(uint j=0;j<3;++j)
        {
            col[j]=float3(0);
            col[j][j]=1;
            if(j<l.dofs)
            {
                [unroll] for(uint k=0;k<3;++k)
                    if(k<l.dofs) col[j][k]=project(s[k],isCol[j]);
                col[j][j]+=motion[l.dof+j].armatureEffort.x;
            }
        }
        inv=inverseJoint(columns(col[0],col[1],col[2]));
    }

    Matrix correction=(Matrix)0;
    [unroll] for(uint j=0;j<3;++j)
    {
        if(j<l.dofs)
        {
            float3 col=j==0?inv.x:j==1?inv.y:inv.z;
            Pair u=(Pair)0;
            [unroll] for(uint k=0;k<3;++k)
                if(k<l.dofs) u=accumulate(u,isCol[k],col[k]);
            uint dst=projectionBase(l.dof+j);
            spatial(dst,isCol[j].top,isCol[j].bottom);
            spatial(dst+2,u.top,u.bottom);
            put(dst+4,float4(inv.x[j],inv.y[j],inv.z[j],0));
            float effort=ball?motion[l.dof+j].armatureEffort.z:motion[l.dof+j].armatureEffort.y;
            put(dst+5,float4(qe[j],qi[j],effort,0));
            correction.a=outerAdd(correction.a,u.top,isCol[j].bottom);
            correction.b=outerAdd(correction.b,u.top,isCol[j].top);
            correction.c=outerAdd(correction.c,u.bottom,isCol[j].bottom);
            ext=accumulate(ext,u,qe[j]);
            bias=accumulate(bias,u,qi[j]);
        }
    }
    inertia.a=minus(inertia.a,correction.a);
    inertia.b=minus(inertia.b,correction.b);
    inertia.c=minus(inertia.c,correction.c);
}

float3 skewColumn(float3 r,float3 v,bool reverseZ)
{
    precise float3 t=float3(-r.z*v.y,r.z*v.x,r.x*v.y);
    precise float other=-r.y*v.x;
    return float3(mad(r.y,v.z,t.x),mad(-r.x,v.z,t.y),
                  reverseZ?mad(r.x,v.y,other):mad(-r.y,v.x,t.z));
}
Mat skewLeft(float3 r,Mat m,bool angular)
{
    return columns(skewColumn(r,m.x,true),skewColumn(r,m.y,angular),skewColumn(r,m.z,angular));
}
Mat skewRight(float3 r,Mat m,bool angular)
{
    precise float3 a=-r.z*m.y,b=r.z*m.x,c=r.x*m.y,d=-r.y*m.x;
    precise float yy=b.y-r.x*m.z.y;
    float3 x=mad(r.yyy,m.z,a);
    float3 y=mad(-r.xxx,m.z,b);
    float3 z=mad(r.xxx,m.y,d);
    if(!angular)
    {
        y.y=yy;
        z.xy=mad(-r.yy,m.x.xy,c.xy);
    }
    return columns(x,y,z);
}

void mergeLink(uint i)
{
    Link l=links[i];
    uint child=subtreeBase(i),parent=subtreeBase(l.parent);
    Matrix m=readMatrix(child);
    Pair ext=readPair(child+9);
    Pair bias=addPair(readPair(child+11),multiplySpatial(m,readPair(base(i)+3)));
    projectJoint(l,m,ext,bias);
    float3 r=l.rw.xyz;
    if(p.local!=0) r=read3(velocityBase(i)+2);
    ext.bottom+=orderedCross(r,ext.top);
    bias.bottom+=orderedCross(r,bias.top);
    ext=addPair(readPair(parent+9),ext);
    bias=addPair(readPair(parent+11),bias);
    spatial(parent+9,ext.top,ext.bottom);
    spatial(parent+11,bias.top,bias.bottom);

    // Expand the nonzero terms of [r]x * A and B * transpose([r]x).
    // The rounded products reused by the CUDA translation matter on deep trees.
    Mat bl=plus(skewLeft(r,m.a,true),m.c);
    Mat br=plus(skewLeft(r,m.b,false),trans(m.a));
    m.a=plus(m.a,skewRight(r,m.b,false));
    m.c=symmetric(plus(bl,skewRight(r,br,true)));
    m.c.x.x=max(0.0,m.c.x.x);
    m.c.y.y=max(0.0,m.c.y.y);
    m.c.z.z=max(0.0,m.c.z.z);
    Matrix prev=readMatrix(parent);
    writeMat(parent,plus(prev.a,m.a));
    writeMat(parent+3,plus(prev.b,m.b));
    writeMat(parent+6,plus(prev.c,m.c));
}

[numthreads(128,1,1)]
void main(uint3 tid:SV_DispatchThreadID)
{
    uint a=tid.x+p.rowSize*tid.y;
    if(a>=p.trees) return;
    uint status;
    InterlockedOr(scratch[0].x,0,status);
    if(status!=0) return;
    Tree t=trees[a];
    // Each parent precedes its children. Reverse order makes every child
    // complete before its parent, with no floating-point atomics between siblings.
    for(uint i=t.first+t.count-1;i>t.first;--i) mergeLink(i);
    Matrix inverse=(Matrix)0;
    if(links[t.first].flags.z==0) inverse=inverseRoot(readMatrix(subtreeBase(t.first)));
    writeMatrix(inverseBase(a),inverse);
}
