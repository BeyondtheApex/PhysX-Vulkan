// SPDX-License-Identifier: Apache-2.0
// Replay the pinned cloth kernels without sharing any solver code with Vulkan.
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "PxActor.h"
#include "PxgFEMCloth.h"
#include "PxsDeformableSurfaceMaterialCore.h"
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using namespace physx;
using U=PxU32;
using C=PxgFEMCloth;
using Material=PxsDeformableSurfaceMaterialData;
extern "C" __global__ void cloth_solveNonSharedTriangleEnergyLaunch(C*,const U*,const Material*,float,U,bool);

static void ck(cudaError_t e)
{
    if(e!=cudaSuccess) { std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(e)); std::exit(2); }
}
static std::vector<void*> allocated;
template<class T> T* alloc(size_t n)
{
    T* p=nullptr;
    ck(cudaMalloc(&p,n*sizeof(T)));
    allocated.push_back(p);
    ck(cudaMemset(p,0,n*sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& v)
{
    auto* d=alloc<T>(v.size());
    ck(cudaMemcpy(d,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    return d;
}
template<class T> void write(FILE* file,const T* src,size_t n)
{
    if(std::fwrite(src,sizeof(T),n,file)!=n) std::exit(3);
}
template<class T> void capture(FILE* file,T* src,U n)
{
    std::vector<T> values(n);
    ck(cudaMemcpy(values.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost));
    write(file,values.data(),n);
}



static void sample(FILE* out,U mode,U count)
{
    const U n=count*4,tris=2*count;
    const bool tgs=mode&1;
    const float dt=mode%3?1.f/128.f:1.f/60.f;
    std::vector<float4> v(3*n);
    std::vector<uint4> ids(tris);
    std::vector<float4> q(tris),material(tris);
    std::vector<PxU16> slots(tris);
    std::vector<Material> materials(6);
    for(U j=0;j<6;++j)
    {
        auto& mat=materials[j];
        mat.youngs=j==0?0.f:j==1?200.f:j==4?1.e7f:200000.f;
        mat.poissons=j==2?0.f:j==3?.49f:.3f;
        mat.thickness=j==5?.0025f:.025f;
    }
    for(U i=0;i<count;++i)
    {
        U base=4*i;
        float x=float(int(i%19)-9)*.125f,y=float(int(i%11)-5)*.03125f;
        float z=mode&2?float(int(i%13)-6)*.015625f:0;
        v[base]=make_float4(x,y+.125f,z,mode&4?0:1.f);
        v[base+1]=make_float4(x+.25f,y-.1875f,.125f+z,.5f);
        v[base+2]=make_float4(x,y,0,.25f);
        v[base+3]=make_float4(x+.375f,y,.0625f,mode&8?0:1.f);
        if(mode&16)
        {
            if(i%11==0) v[base+2]=v[base+3];
            if(i%13==0) for(U j=0;j<4;++j) v[base+j].w=0;
        }
        for(U j=0;j<4;++j)
        {
            v[n+base+j]=make_float4(.125f*j,-.25f,.25f,v[base+j].w);
            v[2*n+base+j]=make_float4(.00025f*j,0,-.000125f,v[base+j].w);
        }
        ids[i]=make_uint4(base+2,base+3,base,2*i);
        ids[count+i]=make_uint4(base+3,base+2,base+1,2*i+1);
        q[i]=make_float4(3,0,-.125f,6.f);
        q[count+i]=make_float4(3,0,-1.5f,5.f);
    }
    for(U i=0;i<tris;++i)
    {
        auto& slot=slots[ids[i].w];
        slot=PxU16((mode+ids[i].w)%6);
        auto& m=materials[slot];
        material[i]=make_float4(m.youngs,m.poissons,m.thickness,0);
    }
    const U sizes[]={n,tris,mode&1};
    write(out,sizes,3);
    write(out,&dt,1);
    write(out,v.data(),v.size());
    write(out,ids.data(),ids.size());
    write(out,q.data(),q.size());
    write(out,material.data(),material.size());
    auto* state=upload(v);
    auto* mat=upload(materials);
    auto* active=alloc<U>(1);
    C c{};
    c.mNbVerts=n;
    c.mNbTriangles=tris;
    c.mMaterialIndices=upload(slots);
    c.mPosition_InvMass=state;
    c.mVelocity_InvMass=state+n;
    c.mAccumulatedDeltaPos=state+2*n;
    c.mOrderedNonSharedTriangleVertexIndices_triIndex=upload(ids);
    c.mOrderedNonSharedTriangleRestPoseInv=upload(q);
    c.mOrderedNonSharedTriangleLambdas=alloc<float2>(tris);
    c.mNbNonSharedTriPartitions=2;
    c.mNonSharedTriAccumulatedPartitionsCP=upload(std::vector<U>{count,tris});
    auto* cloth=upload(std::vector<C>{c});
    for(U it=0;it<4;++it) for(U partition=0;partition<2;++partition)
    {
        cloth_solveNonSharedTriangleEnergyLaunch<<<(count+127)/128,128>>>(cloth,active,mat,dt,partition,tgs);
        ck(cudaGetLastError());
        capture(out,state,3*n);
        capture(out,c.mOrderedNonSharedTriangleLambdas,tris);
    }
    for(auto* ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* out=nullptr;
    if(argc!=2 || fopen_s(&out,argv[1],"wb")) return 1;
    const U counts[]={1,3,31,32,63,127,128,129,257,1025};
    for(U i=0;i<32;++i) sample(out,i,counts[(i+i/10)%10]);
    return std::fclose(out)?1:0;
}
