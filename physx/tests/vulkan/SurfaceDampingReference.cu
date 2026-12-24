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
extern "C" __global__ void cloth_accumulateInPlaneDampingDeltaVelocity(C*,const U*,const Material*,float);
extern "C" __global__ void cloth_accumulateBendingDampingDeltaVelocity(C*,const U*,float);
extern "C" __global__ void cloth_applyAccumulatedDeltaVelocity(C*,const U*);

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
    const U n=count*4,tris=2*count,pairs=count,shared=mode%3==0?0:mode%3==1?count:count/2;
    const float dt=mode%2?1.f/128.f:1.f/60.f;
    std::vector<float4> v(2*n);
    std::vector<uint4> ids(tris+pairs);
    std::vector<float4> params(tris+pairs);
    std::vector<PxU16> slots(tris);
    std::vector<Material> materials(4);
    materials[0].elasticityDamping=0;
    materials[1].elasticityDamping=.25f;
    materials[2].elasticityDamping=32.f;
    materials[3].elasticityDamping=200.f;
    for(U i=0;i<count;++i)
    {
        U base=4*i;
        const float a=float(int(i%31)-15),b=float(int(i%13)-6);
        float x=a*.125f,y=b*.03125f,t=mode&2?b*.0625f:0.f;
        v[base]=make_float4(x,y+.125f,t,mode&4?0:1.f);
        v[base+1]=make_float4(x+.25f,y-.1875f,.125f+t,.5f);
        v[base+2]=make_float4(x,y,0,.25f);
        v[base+3]=make_float4(x+.375f,y,.0625f,mode&8?0:1.f);
        if(mode&16)
        {
            if(i%11==0) v[base+2]=v[base+3];
            if(i%13==0) for(U j=0;j<4;++j) v[base+j].w=0;
        }
        for(U j=0;j<4;++j) v[n+base+j]=make_float4(.0625f*a*j,.25f*b-.125f*j,.125f*b*j,v[base+j].w);
        ids[2*i]=make_uint4(base,base+2,base+3,0);
        ids[2*i+1]=make_uint4(base+1,base+3,base+2,0);
        ids[tris+i]=make_uint4(base,base+1,base+2,base+3);
        for(U j=2*i;j<2*i+2;++j)
        {
            slots[j]=PxU16((mode+j)%4);
            params[j]=make_float4(materials[slots[j]].elasticityDamping,0,0,0);
        }
        params[tris+i]=make_float4(.25f,i%7==5?0:1,materials[(mode+i)%4].elasticityDamping,0);
    }
    const U sizes[]={n,tris,pairs};
    write(out,sizes,3);
    write(out,&dt,1);
    write(out,v.data(),v.size());
    write(out,ids.data(),ids.size());
    write(out,params.data(),params.size());
    auto* state=upload(v);
    auto* index=upload(ids);
    auto* coefficients=upload(params);
    auto* mat=upload(materials);
    auto* active=alloc<U>(1);
    C c{};
    c.mNbVerts=n;
    c.mNbTriangles=tris;
    c.mNbTrianglePairs=pairs;
    c.mNbSharedTrianglePairs=shared;
    c.mMaterialIndices=upload(slots);
    c.mPosition_InvMass=state;
    c.mVelocity_InvMass=state+n;
    c.mAccumulatedDeltaVel=alloc<float4>(n);
    c.mTriangleVertexIndices=index;
    c.mOrderedSharedTrianglePairVertexIndices=index+tris;
    c.mOrderedNonSharedTrianglePairVertexIndices=index+tris+shared;
    c.mOrderedSharedRestBendingAngle_flexuralStiffness_damping=coefficients+tris;
    c.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping=coefficients+tris+shared;
    auto* cloth=upload(std::vector<C>{c});
    cloth_accumulateInPlaneDampingDeltaVelocity<<<(tris+255)/256,256>>>(cloth,active,mat,dt);
    ck(cudaGetLastError());
    capture(out,c.mAccumulatedDeltaVel,n);
    cloth_accumulateBendingDampingDeltaVelocity<<<(pairs+255)/256,256>>>(cloth,active,dt);
    ck(cudaGetLastError());
    capture(out,c.mAccumulatedDeltaVel,n);
    cloth_applyAccumulatedDeltaVelocity<<<(n+255)/256,256>>>(cloth,active);
    ck(cudaGetLastError());
    capture(out,c.mVelocity_InvMass,n);
    capture(out,c.mAccumulatedDeltaVel,n);
    for(auto* ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* out=nullptr;
    if(argc!=2 || fopen_s(&out,argv[1],"wb")) return 1;
    const U counts[]={1,31,32,63,64,127,128,129,257,1025};
    for(U i=0;i<64;++i) sample(out,i,counts[(i+i/10)%10]);
    return std::fclose(out)?1:0;
}
