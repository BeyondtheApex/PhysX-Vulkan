// SPDX-FileCopyrightText: Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// GJK and expanding polytope for a convex core against a tetrahedron.
// Independent queries use the same support tie break at any subgroup size.
#include "VolumeRigid.slangh"
#include "VolumeSphere.slangh"

struct Core
{
    float3 end0,end1;
};
float3 corePoint(Core core,uint id) { return id==0?core.end0:core.end1; }
float3 difference(Core core,Tetra t,float3 d,out uint id)
{
    id=inner(d,core.end1)>inner(d,core.end0)?1:0;
    return corePoint(core,id)-supportVertex(t,-d);
}

float3 coreWitness(Core core,Simplex s,uint3 ids,float3 point)
{
    float3 a=corePoint(core,ids.x);
    if(s.size==1) return a;
    float3 b=corePoint(core,ids.y);
    if(s.size==2)
    {
        float3 d=s.b-s.a;
        float v=-inner(s.a,d)/sq(d);
        return fma(a,(1.f-v).xxx,b*v);
    }
    float3 n=wedge(s.b-s.a,s.c-s.a);
    float3 an=abs(n);
    uint axis=an.x>=max(an.y,an.z)?0:an.y>=an.z?1:2;
    float mult=1.f/n[axis];
    float u=wedge(s.b-point,s.c-point)[axis]*mult;
    float v=wedge(s.c-point,s.a-point)[axis]*mult;
    precise float w=1.f-u-v;
    return fma(corePoint(core,ids.z),w.xxx,fma(a,u.xxx,b*v));
}

float3 farthest(Core core,Tetra t,float3 d,float3 origin,out uint id)
{
    uint i,j;
    float3 a=difference(core,t,d,i);
    float3 b=difference(core,t,-d,j);
    bool first=abs(inner(a-origin,d))>abs(inner(b-origin,d));
    id=first?i:j;
    return first?a:b;
}

float innerRadius(Tetra t,float3 center)
{
    float r=3.402823466e38f;
    [unroll] for(uint i=0;i<4;++i)
    {
        float3 a=t.v[i],b=t.v[(i+1)%4],c=t.v[(i+2)%4];
        float3 n=wedge(b-a,c-a);
        r=min(r,abs(inner(center-a,n*rsqrt(sq(n)))));
    }
    return r;
}

// A lane holds the live-face mask, with the same 18 vertex / 32 face
// budget as PhysX. The horizon is a directed cycle on vertex indices.
bool expandCore(Core core,Tetra t,float eps,Simplex s,uint3 ids,float height,float3 apex,uint apexId,
                out float3 normal,out float3 witness,out float sep)
{
    float3 vertex[18];
    uint source[18];
    uint3 face[32],adj[32];
    float4 plane[32];
    vertex[0]=s.a; vertex[1]=s.b; vertex[2]=s.c;
    source[0]=ids.x; source[1]=ids.y; source[2]=ids.z;
    uint live=3,count=3;
    face[0]=uint3(0,1,2);
    if(s.size==4)
    {
        vertex[3]=apex;
        source[3]=apexId;
        live=15;
        count=4;
        adj[0]=uint3(2,3,1);
        plane[0]=float4(s.normal,height)*rsqrt(projection(s.normal,s.normal));
        [unroll] for(uint j=0;j<3;++j)
        {
            uint k=(j+1)%3;
            float3 a=apex-vertex[j],b=apex-vertex[k];
            float3 n=wedge(projection(b,b)<projection(a,a)?b:a,vertex[k]-vertex[j]);
            plane[j+1]=float4(n,projection(n,apex))*rsqrt(projection(n,n));
            face[j+1]=uint3(3,k,j);
            adj[j+1]=uint3(0,1+(j+2)%3,1+k);
        }
    }
    else
    {
        if(s.size<2) vertex[1]=farthest(core,t,float3(1,0,0),s.a,source[1]);
        float3 a=vertex[1]-s.a;
        if(s.size<3)
        {
            float3 d=wedge(abs(a.x)<abs(a.y)?float3(1,0,0):float3(0,1,0),a);
            vertex[2]=farthest(core,t,d,s.a,source[2]);
        }
        float3 b=vertex[2]-s.a;
        float3 n=wedge(sq(a)<=sq(b)?a:b,vertex[2]-vertex[1]);
        n*=rsqrt(sq(n));
        plane[0]=float4(n,inner(n,s.a));
        plane[1]=-plane[0];
        face[1]=uint3(1,0,2);
        adj[0]=uint3(1,1,1);
        adj[1]=uint3(0,0,0);
    }
    float upper=3.402823466e38f;
    float4 best=0;
    uint3 chosen=0;
    bool valid=true;
    [loop] while(count<18)
    {
        uint at=firstbitlow(live);
        [loop] for(uint m=live&(live-1);m!=0;m&=m-1)
        {
            uint i=firstbitlow(m);
            if(plane[i].w<plane[at].w) at=i;
        }
        float4 f=plane[at];
        uint id;
        float3 v=difference(core,t,f.xyz,id);
        float distance=inner(v,f.xyz);
        bool done=abs(distance-f.w)<=eps;
        if(!done && f.w>upper) break;
        if(done || distance<upper)
        {
            best=f;
            chosen=face[at];
            upper=distance;
        }
        if(done) break;
        // Remove only the connected patch visible from the new vertex.
        uint removed=0,pending=1u<<at,seen=0;
        [loop] while(pending!=0)
        {
            uint j=firstbitlow(pending);
            pending&=pending-1;
            seen|=1u<<j;
            if(inner(plane[j].xyz,v)-plane[j].w>=eps)
            {
                removed|=1u<<j;
                uint3 links=uint3(1,1,1)<<adj[j];
                pending|=(links.x|links.y|links.z)&~seen;
            }
        }
        if(removed==0 || removed==live) { valid=false; break; }
        live&=~removed;
        uint next[18],owner[18],side[18];
        uint start=18,edges=0,starts=0;
        [loop] for(uint m=live;m!=0;m&=m-1)
        {
            uint j=firstbitlow(m),last=18;
            [unroll] for(uint k=0;k<3;++k)
                if((removed&(1u<<adj[j][k]))!=0)
                {
                    last=face[j][(k+2)%3];
                    next[last]=face[j][(k+1)%3];
                    owner[last]=j;
                    side[last]=k;
                    starts|=1u<<last;
                    ++edges;
                }
            if(start==18) start=last;
        }
        if(start==18 || countbits(starts)!=edges || edges<3 || edges>count || edges>countbits(~live)) { valid=false; break; }
        vertex[count]=v;
        source[count]=id;
        uint a=start,available=~live,first=firstbitlow(available);
        uint previous=first,visited=0;
        [loop] for(uint k=0;k<edges;++k)
        {
            if(((starts&~visited)&(1u<<a))==0) { valid=false; break; }
            visited|=1u<<a;
            uint b=next[a],j=firstbitlow(available);
            available&=available-1;
            face[j]=uint3(count,a,b);
            adj[j]=uint3(owner[a],k+1==edges?first:firstbitlow(available),previous);
            adj[owner[a]][side[a]]=j;
            live|=1u<<j;
            float3 e0=vertex[a]-v,e1=vertex[b]-v;
            float3 n=wedge(sq(e0)<sq(e1)?e0:e1,vertex[b]-vertex[a]);
            float len=sqrt(sq(n));
            n*=inverseLength(len);
            float h=inner(n,v);
            if(len==0 || (f.w>0 && h-f.w<-.0001f)) { valid=false; break; }
            plane[j]=float4(n,h);
            previous=j;
            a=b;
        }
        if(!valid || a!=start) { valid=false; break; }
        adj[first].z=previous;
        ++count;
    }
    s.a=vertex[chosen.x]; s.b=vertex[chosen.y]; s.c=vertex[chosen.z]; s.size=3;
    ids=uint3(source[chosen.x],source[chosen.y],source[chosen.z]);
    normal=best.xyz;
    float3 q=normal*best.w;
    float3 a=coreWitness(core,s,ids,q);
    // CUDA stores both witnesses before projecting their difference.
    // Retain the two FP32 roundings even when b-a simplifies to -q.
    precise float3 b=a-q;
    precise float3 delta=b-a;
    witness=b;
    sep=projection(delta,normal);
    return valid;
}

// Each update retains the source index on the rigid core so that both
// the separated and penetrating cases reconstruct a surface witness.
uint sourceOf(float3 v,Simplex s,uint3 ids)
{
    return all(v==s.a)?ids.x:all(v==s.b)?ids.y:ids.z;
}

bool queryCore(Core core,Tetra t,float limit,out float3 normal,out float3 witness,out float sep)
{
    float3 center=(t.v[0]+t.v[1]+t.v[2]+t.v[3])*.25f;
    float3 point=p.originDistance.xyz-center;
    if(sq(point)==0) point=float3(1,0,0);
    const float ratio=1.f-.000225f;
    normal=witness=0;
    sep=0;
    [loop] for(uint attempt=0;attempt<2;++attempt)
    {
        Simplex s=(Simplex)0,previous=s;
        uint3 ids=0,backup=0;
        float3 previousPoint=point,apex=0;
        bool restore=false;
        uint apexId=0;
        float height=0;
        float upper=3.402823466e38f,lower=-upper,cm=sqrt(projection(point,point));
        [loop] for(;;)
        {
            float3 d=point/cm;
            uint id;
            float3 v=difference(core,t,-d,id);
            float bound=projection(d,v);
            if(!isfinite(bound)) { fail(0x800000); return false; }
            if(bound>lower)
            {
                normal=-d;
                lower=bound;
                if(lower>limit && attempt==0) return false;
                if(lower>=upper*ratio) break;
            }
            Simplex updated=s;
            float3 q;
            if(!extendSimplex(updated,v,q)) break;
            if(updated.size==4)
            {
                apex=v;
                apexId=id;
                s.size=4;
                restore=false;
                upper=0;
                break;
            }
            if(updated.size==3)
            {
                float3 a=v-s.a,b=v-s.b;
                height=s.size==2?projection(wedge(s.b-s.a,projection(b,b)<projection(a,a)?b:a),v):
                                 projection(updated.normal,v);
            }
            cm=sqrt(projection(q,q));
            if(!isfinite(cm)) { fail(0x800000); return false; }
            if(cm>=upper && updated.size<=s.size) break;
            restore=cm>=upper;
            if(restore) { previous=s; previousPoint=point; backup=ids; }
            else upper=cm;
            ids=(updated.size==2 && s.size==1)?uint3(ids.x,id,0):
                uint3(id,sourceOf(updated.b,s,ids),sourceOf(updated.c,s,ids));
            s=updated;
            point=q;
            if(upper==0 || lower>=upper*ratio) break;
        }
        if(restore) { s=previous; point=previousPoint; ids=backup; }
        if(s.size==0) { fail(0x800000); return false; }
        if(attempt==0 && upper>0)
        {
            float3 dir=-point*rsqrt(sq(point));
            if(inner(dir,normal)>=.999f)
            {
                float3 a=coreWitness(core,s,ids,point);
                witness=fma(dir,upper.xxx,a);
                sep=projection(witness-a,normal);
                return true;
            }
        }
        if(expandCore(core,t,.5f*innerRadius(t,center)*(1.f-ratio),s,ids,height,apex,apexId,normal,witness,sep) || attempt!=0)
            return true;
        point=float3(0,1,0);
    }
    return false;
}

[numthreads(64,1,1)]
void main(uint3 index:SV_DispatchThreadID)
{
    uint i=index.x+index.y*p.row;
    if(i>=p.count) return;
    uint face=p.begin+i;
    if(staticFiltered(face)) return;
    Tetra t;
    [unroll] for(uint j=0;j<4;++j)
    {
        uint id=data[5*p.tets+2*p.collisionTets+p.entries+4*face+j];
        if(id>=p.m) { fail(0x800000); return; }
        t.v[j]=asfloat(state[2*p.n+id].xyz);
    }
    float4 q=p.rotation;
    precise float h=2.f*p.halfHeight;
    // Round the rotated half-axis before forming the two support points.
    // Contracting that calculation changes the GJK normal on tilted capsules.
    precise float3 axis=fma(q.xyz,(q.x*h).xxx,float3(h*fma(q.w,q.w,-.5f),q.z*h*q.w,-q.y*h*q.w));
    Core core;
    core.end0=p.originDistance.xyz+axis;
    core.end1=p.originDistance.xyz-axis;
    float3 dir,x;
    float sep;
    if(!queryCore(core,t,p.radius+p.originDistance.w,dir,x,sep)) return;
    if(!all(isfinite(dir)) || sq(dir)==0 || !isfinite(sep)) { fail(0x800000); return; }
    writeContact(face,x,-dir,sep-p.radius);
}
