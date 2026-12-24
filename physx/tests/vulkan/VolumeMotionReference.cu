// SPDX-License-Identifier: Apache-2.0
// Drive the pinned SDK's compiled kernels directly. This file supplies
// inputs and records each boundary. No solver equations are emulated here.
#include <cuda_runtime.h>
#include "foundation/PxVec3.h"
#include "PxgSoftBody.h"
#include "PxDeformableVolume.h"
#include "PxgBodySim.h"
#include "PxgSolverBody.h"
#include "PxgSolverCoreDesc.h"
#include "PxgSimulationCoreDesc.h"
#include "PxNodeIndex.h"
#include "PxgArticulation.h"
#include "PxgArticulationCoreDesc.h"
#include "PxgArticulationBlockData.h"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace physx;
using U=PxU32;
using S=PxgSoftBody;
extern "C" __global__ void sb_gm_preIntegrateLaunch(S*,const U*,const PxVec3,float,bool,float*,bool);
extern "C" __global__ void sb_gm_stepSoftbodyLaunch(const S*,const U*,float,const PxVec3,bool);
extern "C" __global__ void sb_gm_zeroTetMultipliers(S*,const U*);
extern "C" __global__ void sb_gm_updateTetModelVertsLaunch(S*,const U*);
extern "C" __global__ void sb_gm_applyExternalDeltasLaunch(S*,const U*,float);
extern "C" __global__ void sb_gm_applyDeformationDeltasLaunch(S*,const U*,float);
extern "C" __global__ void sb_gm_finalizeVelocitiesLaunch(S*,const U*,float,float,float,bool);
extern "C" __global__ void sb_sleeping(S*,U,const U*,float,float,float*,U*);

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
struct Body
{
    U vertex,tet,collision,jacobi,flags;
    float damping,maxSpeed,scale,settle,sleep,drag;
    U reserved;
};
struct Time
{
    float gx,gy,gz,dt,scale,reset;
    U steps,substeps;
};
static void run(FILE* f,U mode)
{
    const U count=160;
    Time time={.03125f,-9.8125f,.125f,1.f/60.f,.7f,.4f,mode?5u:0u,mode==2?1u:0u};
    const PxVec3 gravity(time.gx,time.gy,time.gz);
    const float step=time.dt/float(time.steps?time.steps:1);
    std::vector<Body> bodies;
    std::vector<float4> pos,vel,targets,weights,external,elastic;
    std::vector<uint4> ids,remaps;
    std::vector<U> jacobi,active,remap;
    std::vector<float> wake(count);
    U maxN=0;
    for(U b=0;b<count;++b)
    {
        const U sizes[]={4,5,31,32,33,127,128,129,1023,1024,1025,4099};
        const U n=b<12?sizes[b]:4+((b*17)%43);
        maxN=PxMax(maxN,n);
        U flags=0;
        if(b%7==1) flags=1|4;
        if(b%7==2) flags=2|4;
        if(b%7==3) flags=2;
        if(b%7==4) flags=1;
        if(b%3==0 || b%13==0) flags|=8;
        if(b%4) flags|=16;
        active.push_back(count-1-b);
        wake[count-1-b]=(b%3)*.0125f;
        for(U j=0;j<n;++j)
        {
            float x=(int(j%17)-8)*.25f,y=(int(b%29)-14)*.125f,z=(int(j%23)-11)*.0625f;
            float w=(b%13==0 || j%19==0)?0.f:.125f*(1+j%7);
            pos.push_back(make_float4(x,y,z,w));
            vel.push_back(make_float4(y,-x,z,7.f));
            targets.push_back(make_float4(x+.03125f,y-.015625f,z+.0078125f,j%3?w:0.f));
            if(j%3==1 && b%9) jacobi.push_back(j);
            float q=w*.001953125f;
            external.push_back(make_float4(x*q,y*q,-z*q,float(j%5)));
            elastic.push_back(make_float4(-q*z,q*x,q*y,2.f));
        }
        const U nt=n-3;
        for(U j=0;j<nt;++j) ids.push_back(make_uint4(j,j+1,j+2,j+3));
        for(U j=0;j<n/2+1;++j)
        {
            U tet=(j*37)%nt;
            remap.push_back(tet);
            remaps.push_back(make_uint4(tet,0,0,0));
            weights.push_back(j%2?make_float4(.1f,.2f,.3f,.4f):make_float4(-.125f,.5f,.5f,.125f));
        }
        bodies.push_back({U(pos.size()),U(ids.size()),U(remap.size()),U(jacobi.size()),flags,
                          b%8==3?120.f:.375f,b%5==0?.65f:PX_MAX_F32,.25f,.625f,.125f,3.f,0});
    }
    const U n=U(pos.size()),m=U(remap.size()),t=U(ids.size()),j=U(jacobi.size());
    const U layout[]={count,n,t,m,j};
    write(f,layout,5);
    write(f,&time,1);
    write(f,bodies.data(),count);
    write(f,targets.data(),n);
    write(f,ids.data(),t);
    write(f,remaps.data(),m);
    write(f,weights.data(),m);
    jacobi.resize((j+3)&~3u);
    write(f,jacobi.data(),jacobi.size());
    write(f,pos.data(),n);
    write(f,vel.data(),n);
    for(U b=0;b<count;++b) write(f,&wake[active[b]],1);
    write(f,external.data(),n);
    write(f,elastic.data(),n);
    auto* x=upload(pos);
    auto* v=upload(vel);
    auto* k=upload(targets);
    auto* elements=upload(ids);
    auto* mapping=upload(remap);
    auto* bary=upload(weights);
    auto* indices=upload(jacobi);
    auto* actors=upload(active);
    auto* clocks=upload(wake);
    auto* offsets=alloc<float>(count);
    auto* masks=alloc<U>(count/32);
    auto* collision=alloc<float4>(m);
    auto* dx=alloc<float4>(n);
    auto* corrections=alloc<float4>(n);
    auto* deformed=alloc<bool>(n);
    auto* fixed=alloc<bool>(n);
    auto* multipliers=alloc<PxgSpatialVectorBlock>(t/32+count);
    std::vector<S> objects(count);
    std::memset(objects.data(),0,count*sizeof(S));
    U base=0,first=0,point=0,start=0,block=0;
    for(U b=0;b<count;++b)
    {
        auto& s=objects[active[b]];
        const Body& a=bodies[b];
        s.mNumVertsGM=a.vertex-base;
        s.mNumVerts=a.collision-point;
        s.mNumTetsGM=a.tet-first;
        s.mNumJacobiVertices=a.jacobi-start;
        s.mSimPosition_InvMass=x+base;
        s.mSimVelocity_InvMass=v+base;
        s.mSimKinematicTarget=(a.flags&4)?k+base:nullptr;
        s.mVertsAreDeformed=deformed+base;
        s.mVertsCanNotDeform=fixed+base;
        s.mSimDeltaPos=dx+base;
        s.mSimDelta=corrections+base;
        s.mSimTetIndices=elements+first;
        s.mVertsBarycentricInGridModel=bary+point;
        s.mVertsRemapInGridModel=mapping+point;
        s.mPosition_InvMass=collision+point;
        s.mSimJacobiVertIndices=indices+start;
        s.mSimTetraMultipliers=multipliers+block;
        block+=(s.mNumTetsGM+31)/32;
        s.mLinearDamping=a.damping;
        s.mMaxLinearVelocity=a.maxSpeed;
        s.mJacobiScale=a.scale;
        s.mSettlingThreshold=a.settle;
        s.mSleepThreshold=a.sleep;
        s.mSettlingDamping=a.drag;
        if(a.flags&1) s.mBodyFlags|=PxDeformableBodyFlag::eKINEMATIC;
        if(a.flags&2) s.mVolumeFlags|=PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC;
        if(a.flags&8) s.mActorFlags|=PxActorFlag::eDISABLE_GRAVITY;
        if(a.flags&16) s.mBodyFlags|=PxDeformableBodyFlag::eENABLE_SPECULATIVE_CCD;
        base=a.vertex; first=a.tet; point=a.collision; start=a.jacobi;
    }
    auto* device=upload(objects);
    dim3 grid((maxN+1023)/1024,count);
    auto snapshot=[&]()
    {
        sb_gm_updateTetModelVertsLaunch<<<grid,1024>>>(device,actors);
        ck(cudaGetLastError());
        capture(f,x,n);
        capture(f,v,n);
        capture(f,collision,m);
        capture(f,dx,n);
        capture(f,corrections,n);
    };
    sb_gm_preIntegrateLaunch<<<grid,dim3(32,32)>>>(device,actors,gravity,time.dt,time.steps!=0,offsets,time.substeps!=0);
    ck(cudaGetLastError());
    sb_gm_zeroTetMultipliers<<<grid,1024>>>(device,actors);
    snapshot();
    for(U i=0;i<time.steps;++i)
    {
        sb_gm_stepSoftbodyLaunch<<<grid,1024>>>(device,actors,step,gravity,time.substeps!=0);
        snapshot();
    }
    ck(cudaMemcpy(corrections,external.data(),n*16,cudaMemcpyHostToDevice));
    sb_gm_applyExternalDeltasLaunch<<<grid,1024>>>(device,actors,1.f/step);
    snapshot();
    ck(cudaMemcpy(corrections,elastic.data(),n*16,cudaMemcpyHostToDevice));
    sb_gm_applyDeformationDeltasLaunch<<<grid,1024>>>(device,actors,1.f/step);
    snapshot();
    sb_gm_finalizeVelocitiesLaunch<<<grid,1024>>>(device,actors,1.f/time.dt,time.scale,time.dt,mode==1);
    sb_sleeping<<<1,1024>>>(device,count,actors,time.dt,time.reset,clocks,masks);
    snapshot();
    ck(cudaMemcpy(objects.data(),device,count*sizeof(S),cudaMemcpyDeviceToHost));
    std::vector<float> ccd(count);
    ck(cudaMemcpy(ccd.data(),offsets,count*4,cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(wake.data(),clocks,count*4,cudaMemcpyDeviceToHost));
    for(U id:active)
    {
        write(f,&wake[id],1);
        write(f,&ccd[id],1);
        write(f,&objects[id].mAwake,1);
    }
    capture(f,masks,count/32);
    for(auto ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
    std::printf("Volume %u vertices %u tets %u embedded %u Jacobi %u\n",mode,n,t,m,j);
}

int main(int argc,char** argv)
{
    FILE* f=nullptr;
    if(argc!=2 || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char header[]="PhysX-4f5f4773/VolumeMotion/1";
    write(f,header,sizeof(header));
    for(U i=0;i<3;++i) run(f,i);
    return std::fclose(f)!=0;
}
