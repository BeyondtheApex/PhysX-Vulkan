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
extern "C" __global__ void cloth_solveTrianglePairEnergyLaunch(C*,const U*,const Material*,float,U,bool,bool);
extern "C" __global__ void cloth_averageTrianglePairVertsLaunch(C*,const U*,float,bool);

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
    const U n=count*6,pairs=2*count;
    const bool tgs=mode&1,shared=mode&2,chain=mode&4;
    const float dt=mode%3?1.f/128.f:1.f/60.f;
    std::vector<float4> v(3*n),params(pairs),edges(pairs),rest(pairs),mat0(pairs),mat1(pairs);
    std::vector<uint4> ids(pairs),dest(pairs);
    std::vector<U> ends(n),map(pairs*4);
    std::vector<Material> materials(4);
    for(U j=0;j<4;++j)
    {
        auto& mat=materials[j];
        mat.youngs=j==0?0.f:j==1?200.f:200000.f;
        mat.poissons=j==2?0.f:.3f;
        mat.thickness=.025f;
    }
    U copies=0;
    for(U i=0;i<count;++i)
    {
        U base=6*i;
        float x=float(int(i%19)-9)*.125f,y=float(int(i%11)-5)*.03125f;
        float z=float(int(i%13)-6)*.015625f;
        v[base]=make_float4(x,y+.125f,z,mode&8?0:1.f);
        v[base+1]=make_float4(x+.25f,y-.1875f,.125f+z,.5f);
        v[base+2]=make_float4(x,y,0,.25f);
        v[base+3]=make_float4(x+.375f,y,.0625f,mode&16?0:1.f);
        v[base+4]=make_float4(x+.125f,y+.18f,-.0625f+z,.25f);
        v[base+5]=make_float4(x+.25f,y-.25f,z,.625f);
        for(U j=0;j<6;++j)
        {
            v[n+base+j]=make_float4(.125f*j,-.25f,.25f,v[base+j].w);
            v[2*n+base+j]=make_float4(.00025f*j,0,-.000125f,v[base+j].w);
            copies+=(!chain && (j==2 || j==3))?2:1;
            ends[base+j]=copies;
        }
        ids[i]=make_uint4(base,base+1,base+2,base+3);
        ids[count+i]=make_uint4(base+4,base+5,base+2,base+3);
    }
    for(U i=0;i<pairs;++i)
    {
        auto& a=materials[i%4];auto& b=materials[(i+1)%4];
        mat0[i]=make_float4(a.youngs,a.poissons,a.thickness,0);
        mat1[i]=make_float4(b.youngs,b.poissons,b.thickness,0);
        params[i]=make_float4(mode&32?3.125f:.125f,i%7==3?0.f:i%3?.003f:.00001f,0,0);
        edges[i]=make_float4(.025f,.18f,.25f,.2f);
        rest[i]=make_float4(.375f,float(i%4),float((i+1)%4),0);
        U vertices[]={ids[i].x,ids[i].y,ids[i].z,ids[i].w};
        for(U j=0;j<4;++j)
        {
            U id=vertices[j];
            U start=id?ends[id-1]:0;
            U at=4*pairs+start;
            if(j>=2 && chain && i<count) at=j*pairs+i+count;
            if(j>=2 && !chain && i>=count) ++at;
            map[j*pairs+i]=at;
        }
        dest[i]=make_uint4(map[i],map[pairs+i],map[2*pairs+i],map[3*pairs+i]);
    }
    const U sizes[]={n,pairs,copies,mode&3};
    write(out,sizes,4);
    write(out,&dt,1);
    write(out,v.data(),v.size());
    write(out,ids.data(),ids.size());
    write(out,dest.data(),dest.size());
    for(auto* field:{&params,&edges,&rest,&mat0,&mat1}) write(out,field->data(),pairs);
    write(out,ends.data(),ends.size());
    auto* state=upload(v);
    auto* mat=upload(materials);
    auto* active=alloc<U>(1);
    C c{};
    c.mNbVerts=n;
    c.mNbTrianglePairs=pairs;
    c.mNbSharedTrianglePairs=shared?pairs:0;
    c.mNbNonSharedTrianglePairs=shared?0:pairs;
    c.mPosition_InvMass=state;
    c.mVelocity_InvMass=state+n;
    c.mAccumulatedDeltaPos=state+2*n;
    c.mPosition_InvMassCP=alloc<float4>(4*pairs+copies);
    c.mNonSharedTriPair_hasActiveBending=true;
    c.mOrderedNonSharedTrianglePairVertexIndices=c.mOrderedSharedTrianglePairVertexIndices=upload(ids);
    c.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping=c.mOrderedSharedRestBendingAngle_flexuralStiffness_damping=upload(params);
    c.mNonSharedBendingLambdas=c.mSharedBendingLambdas=alloc<float>(pairs);
    c.mOrderedSharedTriangleLambdas=alloc<float2>(2*pairs);
    c.mOrderedSharedRestEdge0_edge1=upload(edges);
    c.mOrderedSharedRestEdgeLength_material0_material1=upload(rest);
    c.mSharedTriPairRemapOutputCP=c.mNonSharedTriPairRemapOutputCP=upload(map);
    c.mSharedTriPairAccumulatedCopiesCP=c.mNonSharedTriPairAccumulatedCopiesCP=upload(ends);
    c.mNbSharedTriPairPartitions=c.mNbNonSharedTriPairPartitions=2;
    c.mSharedTriPairAccumulatedPartitionsCP=c.mNonSharedTriPairAccumulatedPartitionsCP=upload(std::vector<U>{count,pairs});
    auto* cloth=upload(std::vector<C>{c});
    for(U it=0;it<4;++it)
    {
        for(U j=0;j<2;++j)
        {
            cloth_solveTrianglePairEnergyLaunch<<<(count+127)/128,128>>>(cloth,active,mat,dt,j,shared,tgs);
            ck(cudaGetLastError());
        }
        cloth_averageTrianglePairVertsLaunch<<<(n+127)/128,128>>>(cloth,active,1.f/dt,shared);
        ck(cudaGetLastError());
        capture(out,state,3*n);
        capture(out,c.mOrderedSharedTriangleLambdas,2*pairs);
        capture(out,c.mSharedBendingLambdas,pairs);
    }
    for(auto* ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* out=nullptr;
    if(argc!=2 || fopen_s(&out,argv[1],"wb")) return 1;
    const U counts[]={1,3,31,32,63,127,128,129,257};
    for(U i=0;i<64;++i) sample(out,i,counts[(i+i/9)%9]);
    return std::fclose(out)?1:0;
}
