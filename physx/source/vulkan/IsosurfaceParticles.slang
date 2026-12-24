// SPDX-License-Identifier: Apache-2.0
// Gather active attributes, gather optional axes, then splat signed
// distances. A tile only bounds temporary storage, not particle count.
struct Push
{
    uint stage,width,first,count,capacity,flags,mask,phaseStart;
    uint nx,ny,nz;
    float dx,ox,oy,oz,kernel,factor;
    uint slots,padding,hashBase,neighborBase,run,inputBase,outputBase;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] StructuredBuffer<uint> a;
[[vk::binding(1,0)]] StructuredBuffer<uint> b;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> c;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> dst;

float product(float3 u,float3 v)
{
    return fma(u.z,v.z,fma(u.x,v.x,u.y*v.y));
}
float4 axis(uint at)
{
    return asfloat(uint4(a[at],a[at+1],a[at+2],a[at+3]));
}
void put(uint at,float4 v)
{
    dst[at]=asuint(v.x); dst[at+1]=asuint(v.y);
    dst[at+2]=asuint(v.z); dst[at+3]=asuint(v.w);
}
float4 transform(float4 v,float3 point)
{
    float3 inv=v.xyz*(1.0f/v.w);
    return float4(inv,-product(inv,point));
}

// The sparse directory is built entirely on device. First deduplicate
// occupied and required neighboring blocks with a half-full hash table.
// Then merge the keys into CUDA z,y,x order before assigning mesh IDs.
uint blockKey(int3 q)
{
    if(any(q< -512) || any(q>511)) return 0xffffffff;
    uint3 shifted=uint3(q+512);
    return shifted.x|(shifted.y<<10)|(shifted.z<<20);
}
int3 blockCoord(uint key)
{
    return int3(key&1023,(key>>10)&1023,key>>20)-512;
}
uint lookup(int3 q)
{
    uint key=blockKey(q);
    if(key==0xffffffff) return 0xffffffff;
    uint lo=0,hi=min(dst[3],p.slots);
    while(lo<hi)
    {
        uint mid=(lo+hi)>>1;
        uint found=dst[p.inputBase+mid];
        if(key==found) return mid;
        if(found<key) lo=mid+1;
        else hi=mid;
    }
    return 0xffffffff;
}
void insertBlock(int3 q)
{
    uint key=blockKey(q),old;
    if(key==0xffffffff) { InterlockedOr(dst[0],8,old); return; }
    uint size=2*p.slots;
    uint h=key^(key>>16);
    h=(h*0x7feb352du);
    h=(h^(h>>15))%size;
    for(uint probe=0;probe<size;++probe)
    {
        InterlockedCompareExchange(dst[p.hashBase+h],0xffffffff,key,old);
        if(old==key) return;
        if(old==0xffffffff)
        {
            uint index;
            InterlockedAdd(dst[3],1,index);
            if(index<p.slots) dst[p.inputBase+index]=key;
            else InterlockedOr(dst[0],8,old);
            return;
        }
        if(++h==size) h=0;
    }
    InterlockedOr(dst[0],8,old);
}
void buildDirectory(uint i)
{
    uint n=min(dst[3],p.slots);
    if(i>=n) return;
    uint key=dst[p.inputBase+i];
    if(p.stage==4)
    {
        uint begin=(i&~(p.run-1))^p.run;
        uint lo=begin,hi=min(begin+p.run,n);
        while(lo<hi)
        {
            uint mid=(lo+hi)>>1;
            if(dst[p.inputBase+mid]<key) lo=mid+1;
            else hi=mid;
        }
        dst[p.outputBase+(i&~p.run)+(lo-begin)]=key;
        return;
    }
    int3 q=blockCoord(key);
    for(uint j=0;j<27;++j)
    {
        int3 step=int3(j%3,(j/3)%3,j/9)-1;
        dst[p.neighborBase+27*i+j]=lookup(q+step);
    }
}

[numthreads(128,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    uint i=id.x+id.y*p.width;
    if(p.stage==6 || p.stage==7)
    {
        uint sites=min(p.slots,dst[3])*p.nx*p.ny*p.nz;
        if(p.stage==6)
        {
            if(i!=0) return;
            uint groups=(sites+127)/128;
            dst[p.outputBase]=min(groups,65535u);
            dst[p.outputBase+1]=(groups+65534)/65535;
            dst[p.outputBase+2]=1;
        }
        else if(i<sites) c[i]=0;
        return;
    }
    if(i>=p.count) return;
    if(p.stage>=4) { buildDirectory(i); return; }
    uint base=16*i;
    if(p.stage==0)
    {
        uint j=i+p.first;
        if((p.flags&2)!=0) j=c[j];
        if(j>=p.capacity) { dst[base+3]=0xfffffffe; return; }
        if((p.flags&1)!=0 && (b[p.phaseStart+j]&p.mask)==0)
        {
            dst[base+3]=0xffffffff;
            return;
        }
        put(base,axis(4*j));
        dst[base+3]=j;
        return;
    }
    if(p.stage==1)
    {
        uint j=dst[base+3];
        if(j>=p.capacity) return;
        uint k=4*j;
        float4 x=float4(1,0,0,1),y=float4(0,1,0,1),z=float4(0,0,1,1);
        if((p.flags&4)!=0) { x=axis(k); x.w*=p.factor; }
        if((p.flags&8)!=0)
        {
            y=asfloat(uint4(b[k],b[k+1],b[k+2],b[k+3]));
            y.w*=p.factor;
        }
        if((p.flags&16)!=0)
        {
            z=asfloat(uint4(c[k],c[k+1],c[k+2],c[k+3]));
            z.w*=p.factor;
        }
        put(base+4,x); put(base+8,y); put(base+12,z);
        return;
    }
    uint old;
    if((p.flags&32)!=0 && b[0]!=0) { InterlockedOr(dst[0],16,old); return; }
    uint index=a[base+3];
    if(index==0xffffffff) return;
    if(index>=p.capacity) { InterlockedOr(dst[0],1,old); return; }
    float3 point=axis(base).xyz;
    if(!all(isfinite(point))) { InterlockedOr(dst[0],1,old); return; }
    int3 dims=int3(p.nx,p.ny,p.nz),block=int3(0);
    float invDx=1.0f/p.dx;
    if(p.slots!=0)
    {
        float3 id3=floor(point/(float3(dims)*p.dx));
        if(any(id3< -512) || any(id3>511)) { InterlockedOr(dst[0],8,old); return; }
        block=int3(id3);
        point-=id3*p.dx*float3(dims);
    }
    else point-=float3(p.ox,p.oy,p.oz);
    float3 cell=floor(point*invDx);
    uint slot=0;
    if(p.slots==0)
    {
        if(any(cell<0) || any(cell>=float3(dims-1))) return;
    }
    else
    {
        cell=clamp(cell,0.0f,float3(dims-1));
        if(p.stage==3)
        {
            // A legal two-cell subgrid can be smaller than the stencil.
            int3 lower=(int(p.padding)+dims-1-int3(cell))/dims;
            int3 upper=(int(p.padding)+int3(cell))/dims;
            for(int z=-lower.z;z<=upper.z;++z)
            for(int y=-lower.y;y<=upper.y;++y)
            for(int x=-lower.x;x<=upper.x;++x)
                insertBlock(block+int3(x,y,z));
            return;
        }
        slot=lookup(block);
        if(slot==0xffffffff) { InterlockedOr(dst[0],8,old); return; }
    }
    float4 x=float4(1,0,0,1),y=float4(0,1,0,1),z=float4(0,0,1,1);
    if((p.flags&28)!=0) { x=axis(base+4); y=axis(base+8); z=axis(base+12); }
    x=transform(x,point); y=transform(y,point); z=transform(z,point);
    if(!all(isfinite(x)) || !all(isfinite(y)) || !all(isfinite(z)))
    {
        InterlockedOr(dst[0],1,old);
        return;
    }
    // The original iso_ComputeParticleDensityUsingSDF stencil is at most
    // six samples along each axis, including anisotropic transfers.
    int3 lo=int3(max(cell-2,ceil((point-p.kernel)*invDx)));
    int3 hi=int3(min(cell+3,floor((point+p.kernel)*invDx)));
    if(p.slots==0)
    {
        lo=max(lo,int3(0));
        hi=min(hi,dims-1);
    }
    for(int iz=lo.z;iz<=hi.z;++iz)
    for(int iy=lo.y;iy<=hi.y;++iy)
    for(int ix=lo.x;ix<=hi.x;++ix)
    {
        float3 q=float3(ix,iy,iz)*p.dx;
        float3 r=float3(product(x.xyz,q)+x.w,product(y.xyz,q)+y.w,product(z.xyz,q)+z.w);
        float v=sqrt(product(r,r))-p.kernel;
        // Negative IEEE-754 words increase as the value decreases.
        // Start each frame at +0 and never publish negative zero.
        if(v<0.0f)
        {
            int3 local=int3(ix,iy,iz);
            uint target=slot;
            if(p.slots!=0)
            {
                int3 step=int3(local>=dims)-int3(local<0);
                uint key=uint(13+step.x+3*step.y+9*step.z);
                target=dst[p.neighborBase+27*slot+key];
                if(target==0xffffffff) { InterlockedOr(dst[0],8,old); continue; }
                local-=step*dims;
                if(any(local>=dims))
                {
                    int3 second=int3(local>=dims);
                    target=lookup(block+step+second);
                    if(target==0xffffffff) { InterlockedOr(dst[0],8,old); continue; }
                    local-=second*dims;
                }
            }
            uint address=local.x+p.nx*(local.y+p.ny*(local.z+p.nz*target));
            InterlockedMax(c[address],asuint(v),old);
        }
    }
}
