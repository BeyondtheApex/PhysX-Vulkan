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
#include "PxgDeformableContactInfo.h"
using Info=PxgFemFemContactInfo;
extern "C" __global__ void cloth_queryClothClothContactVTCountLaunch(C*,Info*,U*);
extern "C" __global__ void cloth_queryClothClothContactEECountLaunch(C*,Info*,U*);
extern "C" __global__ void cloth_solveClothClothDeltaVTLaunch(C*,Info*,U*,float);
extern "C" __global__ void cloth_solveClothClothDeltaEELaunch(C*,Info*,U*,float);
extern "C" __global__ void cloth_applyExternalDeltasLaunch(C*,const U*,float);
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
    const U n=count*4,repeats=(mode&2)?3:1,total=count*repeats;
    const float dt=(mode&4)?1.f/128.f:1.f/60.f;
    const bool ee=(mode&1)!=0;
    std::vector<float4> state(4*n);
    std::vector<float> friction(n);
    std::vector<uint4> faces(count*2),ids(total);
    std::vector<Info> pairs(total);
    const float rest=.03125f;
    for(U i=0;i<count;++i)
    {
        U a=4*i,b=a+1,c=a+2,d=a+3;
        const float shift=float(int(i%5)-2)*.03125f;
        const float z=(i%8==0)?0.f:i%8==1?.0625f:i%8==2?.125f:.015625f;
        const float s=(mode&8)?.0625f:0.f;
        if(ee)
        {
            state[a]=make_float4(-.125f,shift,z,1);
            state[b]=make_float4(.125f,shift+s,z,.5f);
            state[c]=make_float4(shift,-.125f,0,.75f);
            state[d]=make_float4(shift-s,.125f,0,2);
            switch(i%11)
            {
                case 1: state[b]=state[a]; break;
                case 4: state[c].x=state[d].x=.125f; break;
                case 6: state[c].x=-.125f; state[d].x=.125f; state[c].y=state[d].y=0; break;
                case 8: state[d].z=.03125f; break;
            }
        }
        else
        {
            state[a]=make_float4(.0625f+2*shift,.0625f-shift,z,1);
            state[b]=make_float4(0,0,0,.5f);
            state[c]=make_float4(.25f,s,0,.75f);
            state[d]=make_float4(0,.25f,0,2);
            switch(i%11)
            {
                case 1: state[a].x=-.03125f; break;
                case 2: state[a].x=state[a].y=.15625f; break;
                case 3: state[a].y=-.015625f; break;
                case 5: state[a].x=state[a].y=-.015625f; break;
                case 7: state[a].x=.265625f; state[a].y=0; break;
                case 8: state[a].x=0; state[a].y=.265625f; break;
                case 9: state[d].z=.0625f; break;
            }
        }
        faces[2*i]=make_uint4(a,b,c,0);
        faces[2*i+1]=ee?make_uint4(c,d,a,0):make_uint4(b,c,d,0);
        for(U j=a;j<=d;++j)
        {
            auto& v=state[j];
            if((mode&16) && ((i%13==0) || j==b)) v.w=0;
            state[n+j]=make_float4(.0625f,shift,0,v.w);
            state[2*n+j]=make_float4(.001953125f,0,0,v.w);
            state[3*n+j]=make_float4(v.x-(j==a?.03125f:0.f),v.y+shift,v.z,1);
            friction[j]=(mode&32)?.125f*float(1+j%5):0.f;
        }
        for(U k=0;k<repeats;++k)
        {
            U q=k*count+i;
            auto& pair=pairs[q];
            pair.pairInd0=ee?2*i:a;
            pair.pairInd1=2*i+1;
            bool valid=(i%17!=12);
            pair.auxInd=(U(valid)<<31)|(U(ee)<<30)|(1u<<29);
            ids[q]=make_uint4(valid?a:0x80000000u|a,b,c,d);
        }
    }
    write(out,&n,1);
    write(out,&total,1);
    write(out,&dt,1);
    write(out,&rest,1);
    write(out,state.data(),state.size());
    write(out,friction.data(),n);
    write(out,ids.data(),total);
    C cloth={};
    auto* input=upload(state);
    cloth.mPosition_InvMass=input;
    cloth.mVelocity_InvMass=input+n;
    cloth.mAccumulatedDeltaPos=input+2*n;
    cloth.mPrevPositionInContactOffset=input+3*n;
    cloth.mTriangleVertexIndices=upload(faces);
    cloth.mDynamicFrictions=upload(friction);
    cloth.mDeltaPos=alloc<float4>(n);
    cloth.mNbVerts=n;
    cloth.mRestDistance=rest;
    auto* actor=upload(std::vector<C>{cloth});
    auto* active=alloc<U>(1);
    auto* size=upload(std::vector<U>{total});
    auto* contacts=upload(pairs);
    for(U round=0;round<2;++round)
    {
        if(ee) cloth_queryClothClothContactEECountLaunch<<<3,256>>>(actor,contacts,size);
        else cloth_queryClothClothContactVTCountLaunch<<<3,256>>>(actor,contacts,size);
        ck(cudaGetLastError());
        capture(out,cloth.mDeltaPos,n);
        ck(cudaMemcpy(pairs.data(),contacts,total*sizeof(Info),cudaMemcpyDeviceToHost));
        for(auto& pair:pairs) { U flag=pair.isInCollision(); write(out,&flag,1); }
        if(ee) cloth_solveClothClothDeltaEELaunch<<<3,256>>>(actor,contacts,size,dt);
        else cloth_solveClothClothDeltaVTLaunch<<<3,256>>>(actor,contacts,size,dt);
        ck(cudaGetLastError());
        capture(out,cloth.mDeltaPos,n);
        cloth_applyExternalDeltasLaunch<<<(n+255)/256,256>>>(actor,active,dt);
        ck(cudaGetLastError());
        capture(out,input,3*n);
    }
    for(auto* p:allocated) ck(cudaFree(p));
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
