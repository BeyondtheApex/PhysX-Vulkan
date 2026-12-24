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
#include "PxsDeformableVolumeMaterialCore.h"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace physx;
using U=PxU32;
using S=PxgSoftBody;
extern "C" __global__ void sb_gm_preIntegrateLaunch(S*,const U*,const PxVec3,float,bool,float*,bool);
extern "C" __global__ void sb_gm_stepSoftbodyLaunch(const S*,const U*,float,const PxVec3,bool);
using M=PxsDeformableVolumeMaterialData;
extern "C" __global__ void sb_gm_cp_solveTetrahedronsPartitionLaunch(S*,const U*,U,float,U,bool,bool,M*);
extern "C" __global__ void sb_gm_cp_averageVertsLaunch(S*,const U*,float);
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

// A pair of positively oriented tetrahedra sharing a face. Some cells
// forward shared vertices through the second partition and others have
// two independent copies merged at the end of each solve.
static void simulate(FILE* file,bool tgs)
{
    constexpr U cells=129,n=cells*5,t=cells*2,iterations=6;
    const float dt=1.f/60,step=tgs?dt/iterations:dt;
    std::vector<float4> pos(n),vel(n),rot(t),rows(4*t);
    std::vector<uint4> ids(t),pull(t),output(t);
    std::vector<U> ends(n);
    std::vector<PxgMat33Block> rest((t+31)/32);
    std::vector<M> materials(t);
    std::vector<PxU16> materialId(t);
    U copies=0;
    for(U c=0;c<cells;++c)
    {
        U i=5*c;
        const bool chain=c%3!=0;
        const float scale=c%2?1.f:.5f;
        const PxVec3 points[]={PxVec3(0),PxVec3(1,0,0),PxVec3(0,1,0),PxVec3(0,0,1),PxVec3(0,0,-1)};
        for(U j=0;j<5;++j)
        {
            const PxVec3 p=scale*points[j];
            const float shear=(int(c%13)-6)*.03125f;
            const float invMass=(!j && c%4==1)?0.f:.25f*(1+(j+c)%5);
            pos[i+j]=make_float4(p.x+shear*p.y,p.y+p.z*.0625f,p.z*(1+shear),invMass);
            vel[i+j]=make_float4(p.z*.125f,p.x*.0625f,-p.y*.25f,invMass);
            copies+=(!chain && j<3)?2:1;
            ends[i+j]=copies;
        }
        ids[c]=make_uint4(i,i+1,i+2,i+3);
        ids[c+cells]=make_uint4(i,i+2,i+1,i+4);
        for(U h=0;h<2;++h)
        {
            U a=c+h*cells;
            const PxMat33 inv=h?PxMat33(points[2],points[1],points[4])*(1.f/scale):PxMat33(PxIdentity)*(1.f/scale);
            const PxMat33 q=c==cells-1?PxMat33(PxZero):inv;
            storePxMat33(rest[a/32],a%32,q);
            materialId[a]=PxU16(a);
            M& mat=materials[a];
            mat.youngs=(c%17==2)?0.f:(c%4==3?5.e5f:20000.f);
            mat.poissons=(c%5==1)?0.f:(c%5==2?.5f:.35f);
            mat.elasticityDamping=(c%3==1)?.001f:0;
            mat.materialModel=(c+h)%2?PxDeformableVolumeMaterialModel::eCO_ROTATIONAL:PxDeformableVolumeMaterialModel::eNEO_HOOKEAN;
            for(U j=0;j<3;++j)
                rows[a*4+j]=make_float4(q[j].x,q[j].y,q[j].z,0);
            rows[a*4+3]=make_float4(mat.youngs,mat.poissons,mat.elasticityDamping,float(mat.materialModel));
            if(c%7==4) rot[a]=make_float4(0,0,.6f,.8f);
            pull[a]=ids[a];
            for(U j=0;j<4;++j)
            {
                U v=(&ids[a].x)[j];
                if(chain && h && j<3) (&pull[a].x)[j]=0x7fffffff;
                U partner=j==1?2:j==2?1:j;
                (&output[a].x)[j]=(chain && !h && j<3)?c+cells+partner*t:
                    4*t+ends[v]-1-U(!chain && !h && j<3);
            }
        }
    }
    const U info[]={n,t,copies,iterations,U(tgs)};
    write(file,info,5);
    write(file,pos.data(),n); write(file,vel.data(),n); write(file,rot.data(),t);
    write(file,ids.data(),t); write(file,rows.data(),rows.size());
    write(file,pull.data(),t); write(file,output.data(),t); write(file,ends.data(),n);
    std::vector<S> bodies(1);
    S& b=bodies[0];
    std::memset(&b,0,sizeof(b));
    b.mNumVertsGM=n; b.mNumTetsGM=t; b.mNumTetsPerElement=1; b.mNumPartitionsGM=2;
    b.mMaxLinearVelocity=PX_MAX_F32;
    b.mInitialRotation=PxQuat(PxIdentity);
    b.mSimPosition_InvMass=upload(pos); b.mSimVelocity_InvMass=upload(vel);
    b.mSimTetraRestPoses=upload(rest); b.mSimTetraRotations=upload(rot);
    b.mSimPosition_InvMassCP=alloc<float4>(4*t+copies);
    b.mSimVelocity_invMassCP=alloc<float4>(4*t+copies);
    b.mSimAccumulatedCopiesCP=upload(ends); b.mSimPullIndices=upload(pull);
    b.mSimAccumulatedPartitionsCP=upload(std::vector<U>{cells,t});
    b.mSimRemapOutputCP=upload(output); b.mOrderedMaterialIndices=upload(materialId);
    b.mSimDeltaPos=alloc<float4>(n); b.mSimDelta=alloc<float4>(n);
    b.mVertsAreDeformed=alloc<bool>(n); b.mVertsCanNotDeform=alloc<bool>(n);
    b.mSimTetraMultipliers=alloc<PxgSpatialVectorBlock>(rest.size());
    S* device=upload(bodies);
    U* active=upload(std::vector<U>{0});
    M* material=upload(materials);
    float* ccd=alloc<float>(1);
    sb_gm_preIntegrateLaunch<<<1,dim3(32,32)>>>(device,active,PxVec3(0),dt,tgs,ccd,false);
    ck(cudaGetLastError());
    for(U j=0;j<iterations;++j)
    {
        if(tgs) sb_gm_stepSoftbodyLaunch<<<1,1024>>>(device,active,step,PxVec3(0),false);
        for(U part=0;part<2;++part)
            sb_gm_cp_solveTetrahedronsPartitionLaunch<<<(cells+31)/32,32>>>(device,active,1,1.f/step,part,tgs,!j,material);
        ck(cudaGetLastError());
        sb_gm_cp_averageVertsLaunch<<<1,1024>>>(device,active,1.f/step);
        ck(cudaGetLastError());
        capture(file,b.mSimPosition_InvMass,n);
        capture(file,b.mSimVelocity_InvMass,n);
        capture(file,b.mSimDeltaPos,n);
        capture(file,b.mSimTetraRotations,t);
        std::vector<PxgSpatialVectorBlock> blocks(rest.size());
        ck(cudaMemcpy(blocks.data(),b.mSimTetraMultipliers,blocks.size()*sizeof(blocks[0]),cudaMemcpyDeviceToHost));
        for(U a=0;a<t;++a) write(file,&blocks[a/32].mbyz[a%32],1);
    }
    for(auto ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* f=nullptr;
    if(argc!=2 || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char header[]="PhysX-4f5f4773/VolumeElastic/1";
    write(f,header,sizeof(header));
    simulate(f,false);
    simulate(f,true);
    return std::fclose(f)!=0;
}
