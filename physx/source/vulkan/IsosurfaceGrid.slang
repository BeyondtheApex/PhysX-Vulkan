// SPDX-License-Identifier: Apache-2.0
// Work starts with status, vertex count, triangle count and grid count.
// The next 512 words encode two words per marching-cubes case, then
// 12 edge descriptors, then one block sum per tile of 128 lattice sites.
struct Push
{
    uint stage,width,nx,ny,nz,n,tiles,maxVerts,maxTris,filterMode;
    float dx,ox,oy,oz,threshold,neighbor;
    uint slots,keyBase,neighborBase,indirectBase;
};
[[vk::push_constant]] ConstantBuffer<Push> p;
[[vk::binding(0,0)]] RWStructuredBuffer<uint> work;
[[vk::binding(1,0)]] StructuredBuffer<uint> src;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> edges;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> dst;
groupshared uint prefix[128];

int4 coords(uint i)
{
    uint j=i/(p.nx*p.ny);
    return int4(i%p.nx,(i/p.nx)%p.ny,j%p.nz,j/p.nz);
}
uint address(int4 q,int3 offset)
{
    int3 xyz=q.xyz+offset;
    int3 dims=int3(p.nx,p.ny,p.nz);
    uint slot=uint(q.w);
    if(any(xyz<0) || any(xyz>=dims))
    {
        if(p.slots==0) return 0xffffffff;
        int3 step=int3(xyz>=dims)-int3(xyz<0);
        uint key=uint(13+step.x+3*step.y+9*step.z);
        slot=work[p.neighborBase+27*slot+key];
        if(slot==0xffffffff) return 0xffffffff;
        xyz-=step*dims;
    }
    return xyz.x+p.nx*(xyz.y+p.ny*(xyz.z+p.nz*slot));
}
float sampleAt(int4 q,int3 offset)
{
    uint i=address(q,offset);
    if(i==0xffffffff) return 0.0f;
    return asfloat(src[i]);
}

void filterSite(uint i,int4 q)
{
    float signValue=p.filterMode==2?-1.0f:1.0f;
    float sum=0.0f,total=0.0f;
    float best=signValue*asfloat(src[i]);
    for(int x=-1;x<=1;++x)
    for(int y=-1;y<=1;++y)
    for(int z=-1;z<=1;++z)
    {
        float v=sampleAt(q,int3(x,y,z));
        if(p.filterMode==1)
        {
            float w=(x==0?1.0f:p.neighbor)*(y==0?1.0f:p.neighbor)*(z==0?1.0f:p.neighbor);
            total+=w;
            sum=fma(w,v,sum);
        }
        else best=max(best,signValue*v);
    }
    dst[i]=asuint(p.filterMode==1?sum/total:signValue*best);
}

uint exclusive(uint lane,uint value)
{
    prefix[lane]=value;
    GroupMemoryBarrierWithGroupSync();
    for(uint stride=1;stride<128;stride*=2)
    {
        uint add=0;
        if(lane>=stride) add=prefix[lane-stride];
        GroupMemoryBarrierWithGroupSync();
        prefix[lane]+=add;
        GroupMemoryBarrierWithGroupSync();
    }
    return prefix[lane]-value;
}

void writeDispatch(uint at,uint count)
{
    uint groups=(count+127)/128;
    work[at]=min(groups,65535u);
    work[at+1]=(groups+65534)/65535;
    work[at+2]=1;
}

void scanBlocks(uint lane,uint tiles)
{
    uint span=(tiles+127)/128;
    uint begin=lane*span,end=min(begin+span,tiles);
    uint sum=0;
    for(uint i=begin;i<end;++i) sum+=work[528+i];
    uint cursor=exclusive(lane,sum);
    for(uint i=begin;i<end;++i)
    {
        uint count=work[528+i];
        work[528+i]=cursor;
        cursor+=count;
    }
    if(lane==127)
    {
        if(p.stage==2)
        {
            work[1]=cursor;
            if(cursor>p.maxVerts) work[0]|=2;
        }
        else
        {
            work[2]=cursor;
            if(cursor>p.maxTris) work[0]|=4;
            writeDispatch(p.indirectBase+3,work[0]!=0?0:work[1]);
            writeDispatch(p.indirectBase+6,work[0]!=0?0:3*cursor);
        }
    }
}

uint maskAt(int4 q,float start)
{
    uint mask=0;
    for(uint d=0;d<3;++d)
    {
        int3 step=int3(0);
        step[d]=1;
        if(p.slots==0 && q[d]+1>=int3(p.nx,p.ny,p.nz)[d]) continue;
        float end=sampleAt(q,step);
        if((start<=p.threshold && end>=p.threshold) || (start>=p.threshold && end<=p.threshold))
            mask|=1u<<d;
    }
    return mask;
}

void emitVertices(uint i,int4 q,uint tile)
{
    uint mask=edges[i]>>29;
    if(mask==0) return;
    uint id=work[528+tile]+(edges[i]&0x1fffffff);
    edges[i]=(id&0x1fffffff)|(mask<<29);
    if(work[0]!=0) return;
    float start=asfloat(src[i]);
    float3 origin=float3(p.ox,p.oy,p.oz);
    if(p.slots!=0)
    {
        uint key=work[p.keyBase+q.w];
        int3 block=int3(key&1023,(key>>10)&1023,key>>20)-512;
        origin=float3(block)*p.dx*float3(p.nx,p.ny,p.nz);
    }
    float3 base=fma(float3(q.xyz),p.dx.xxx,origin);
    for(uint d=0;d<3;++d)
    {
        if((mask&(1u<<d))==0) continue;
        int3 step=int3(0);
        step[d]=1;
        float end=sampleAt(q,step);
        float t=start==end?.5f:clamp((p.threshold-start)/(end-start),0.0f,1.0f);
        float3 v=base;
        v[d]+=t*p.dx;
        dst[4*id]=asuint(v.x); dst[4*id+1]=asuint(v.y);
        dst[4*id+2]=asuint(v.z); dst[4*id+3]=0;
        ++id;
    }
}

uint cubeCode(int4 q)
{
    uint code=0;
    for(uint i=0;i<8;++i)
    {
        int3 step=int3((i^(i>>1))&1,(i>>1)&1,i>>2);
        if(sampleAt(q,step)>=p.threshold) code|=1u<<i;
    }
    return code;
}

uint buildTriangles(int4 q,uint code,uint first,bool emit)
{
    uint triangles=work[5+2*code]>>28;
    uint count=0;
    for(uint t=0;t<triangles;++t)
    {
        uint3 ids;
        bool valid=true;
        for(uint j=0;j<3;++j)
        {
            uint k=t*3+j;
            uint edge=(work[4+2*code+(k>>3)]>>(4*(k&7)))&15;
            uint loc=work[516+edge];
            int3 step=int3(loc&1,(loc>>1)&1,(loc>>2)&1);
            uint site=address(q,step);
            if(site==0xffffffff) { valid=false; break; }
            uint encoded=edges[site],bit=1u<<(loc>>3);
            uint mask=encoded>>29;
            if((mask&bit)==0) { valid=false; break; }
            ids[j]=(encoded&0x1fffffff)+countbits(mask&(bit-1));
        }
        if(!valid) continue;
        if(emit)
        {
            uint index=3*(first+count);
            dst[index]=ids.x; dst[index+1]=ids.y; dst[index+2]=ids.z;
        }
        ++count;
    }
    return count;
}

[numthreads(128,1,1)]
void main(uint3 group:SV_GroupID,uint lane:SV_GroupIndex)
{
    uint tile=group.x+p.width*group.y;
    uint sites=p.slots==0?p.n:min(work[3],p.slots)*p.nx*p.ny*p.nz;
    uint tiles=(sites+127)/128;
    if(p.stage==2 || p.stage==5) { scanBlocks(lane,tiles); return; }
    if(tile>=tiles) return;
    uint i=tile*128+lane;
    int4 q=coords(i);
    bool live=i<sites;
    bool inside=live && (p.slots!=0 || all(q.xyz<int3(p.nx-1,p.ny-1,p.nz-1)));
    if(p.stage==0)
    {
        if(live) filterSite(i,q);
    }
    else if(p.stage==1 || p.stage==4)
    {
        uint code=0,count=0;
        // A high boundary site cannot anchor a cube, but can still own
        // the two tangent edges used by adjoining interior cubes.
        if(p.stage==1 && live) { code=maskAt(q,asfloat(src[i])); count=countbits(code); }
        if(p.stage==4 && inside) { code=cubeCode(q); count=buildTriangles(q,code,0,false); }
        uint offset=exclusive(lane,count);
        if(lane==127) work[528+tile]=offset+count;
        if(i<p.n)
        {
            if(p.stage==1) edges[i]=(code<<29)|offset;
            else dst[i]=(code<<16)|offset;
        }
    }
    else if(i<p.n)
    {
        if(p.stage==3) emitVertices(i,q,tile);
        else if(inside && work[0]==0)
        {
            uint entry=src[i];
            buildTriangles(q,entry>>16,work[528+tile]+(entry&65535),true);
        }
    }
}
