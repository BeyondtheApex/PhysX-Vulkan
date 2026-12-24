// SPDX-License-Identifier: Apache-2.0
// Replay the pinned cloth kernels without sharing any solver code with Vulkan.
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "PxActor.h"
#include "PxgFEMCloth.h"
#include <vector>
#include <cstring>
#include <cstdio>
#include <cstdlib>
using namespace physx;
using U=PxU32;
using C=PxgFEMCloth;
extern "C" __global__ void cloth_preIntegrateLaunch(C*,const U*,PxVec3,float,bool,float*,bool,bool,PxU8*,U*,U*);
extern "C" __global__ void cloth_stepLaunch(C*,U*,float,PxVec3,bool,bool,bool,PxU8*,U*,U*);
extern "C" __global__ void cloth_updateClothContactValidityLaunch(C*,const U*,bool,bool,const PxU8*,U*,U*,float);
extern "C" __global__ void cloth_finalizeVelocitiesLaunch(C*,const U*,float,float,bool);
extern "C" __global__ void cloth_sleeping(C*,U,const U*,float,float,float*,U*);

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

struct Config
{
    U n,flags,steps,reserved;
    float gx,gy,gz,dt;
    float damping,limit,rest,offset;
    float settle,sleep,drag,reset;
};
struct Status
{
    U error,active;
    float sweep;
    U update,vt,ee;
    float wake;
    U changed;
};
static void sample(FILE* out,U mode,U n)
{
    const bool tgs=mode&1,adaptive=mode&2,every=tgs && (mode&4),disable=mode&8;
    const bool average=(mode&16)!=0;
    const U steps=tgs?((mode&4)?5u:4u):0u;
    const U flags=tgs+2u*adaptive+4u*every+8u*disable+16u*average;
    const float speeds[]={PX_MAX_F32,-1.f,.75f,0.f};
    const bool quiet=mode>=128;
    Config p={n,flags,steps,0,.125f,-9.8125f,-.0625f,mode%3?1.f/128:1.f/60,
              mode%7?.25f:200.f,speeds[(mode/32)%4],.004f,mode%3?.0025f:1.f,
              quiet?.25f:.03125f,quiet?.125f:.015625f,mode%5?8.f:0.f,.4f};
    Status init={0,0,0,0,77,23,mode%3?.003f:0.f,0};
    std::vector<float4> v(5*n);
    for(U i=0;i<n;++i)
    {
        const float a=float(int(i%31)-15),b=float(int(i%13)-6);
        v[i]=make_float4(.125f*a,.015625f*b,.25f,float(i%7)*.125f);
        v[n+i]=quiet?make_float4(.001f,.002f,0,1):make_float4(.25f*a,-.25f*b,-.0125f*b,1);
        v[3*n+i]=v[4*n+i]=v[i];
        v[3*n+i].w=mode%5?1.f:0.f;
        if(mode%11==0 && i==n-1) v[3*n+i].z+=.25f;
    }
    write(out,&p,1);
    write(out,&init,1);
    write(out,v.data(),v.size());
    auto* state=upload(v);
    auto* status=upload(std::vector<Status>{init});
    auto* id=alloc<U>(1);
    C c{};
    c.mNbVerts=n;
    c.mPosition_InvMass=state;
    c.mVelocity_InvMass=state+n;
    c.mAccumulatedDeltaPos=state+2*n;
    c.mPrevPositionInContactOffset=state+3*n;
    c.mPrevPositionInRestOffset=state+4*n;
    c.mLinearDamping=p.damping;
    c.mRestDistance=p.rest;
    c.mOriginalContactOffset=p.offset;
    c.mMaxLinearVelocity=p.limit;
    c.mActorFlags=disable?PxActorFlag::eDISABLE_GRAVITY:0;
    c.mSettlingThreshold=p.settle;
    c.mSleepThreshold=p.sleep;
    c.mSettlingDamping=p.drag;
    auto* cloth=upload(std::vector<C>{c});
    auto* update=reinterpret_cast<PxU8*>(&status->update);
    const PxVec3 g(p.gx,p.gy,p.gz);
    const U groups=(n+1023)/1024;
    const auto save=[&](){
        ck(cudaGetLastError());
        ck(cudaMemcpy(&status->active,&cloth->mIsActive,sizeof(U),cudaMemcpyDeviceToDevice));
        capture(out,status,1);
        capture(out,state,5*n);
    };
    cloth_preIntegrateLaunch<<<(n+511)/512,dim3(32,16)>>>(cloth,id,g,p.dt,tgs,&status->sweep,every,adaptive,update,&status->vt,&status->ee);
    save();
    for(U i=0;i<steps;++i)
    {
        const float dt=p.dt/steps;
        const bool force=!adaptive && i%2==0;
        cloth_stepLaunch<<<groups,1024>>>(cloth,id,dt,g,every,adaptive,force,update,&status->vt,&status->ee);
        save();
        cloth_updateClothContactValidityLaunch<<<groups,1024>>>(cloth,id,adaptive,force,update,&status->vt,&status->ee,dt);
        save();
        // The narrow phase consumes the update request before the next step.
        ck(cudaMemset(update,0,1));
    }
    cloth_finalizeVelocitiesLaunch<<<groups,1024>>>(cloth,id,1.f/p.dt,p.dt,average);
    cloth_sleeping<<<1,1024>>>(cloth,1,id,p.dt,p.reset,&status->wake,&status->changed);
    save();
    for(auto* ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* out=nullptr;
    if(argc!=2 || fopen_s(&out,argv[1],"wb")) return 1;
    const U counts[]={1,3,31,32,127,128,129,511,512,513,1023,1024,1025,2051};
    for(U i=0;i<160;++i) sample(out,i,counts[(i+i/14)%14]);
    return std::fclose(out)?1:0;
}
