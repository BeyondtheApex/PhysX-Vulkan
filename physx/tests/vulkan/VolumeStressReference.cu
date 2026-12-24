// SPDX-License-Identifier: Apache-2.0
#include "VolumeReference.cuh"
extern "C" __global__ void sb_updateTetrahedraRotationsLaunch(S*,const U*);
extern "C" __global__ void sb_calculateStressLaunch(S*,const U*,M*);

// Use the original collision tetrahedron rotation and stress entry points.
// Positions deliberately differ between prediction and final embedding.
int main(int argc,char** argv)
{
    FILE* f=nullptr;
    const bool limit=argc==3 && std::strcmp(argv[2],"--limit")==0;
    if((argc!=2 && !limit) || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char header[]="PhysX-4f5f4773/VolumeStress/1";
    write(f,header,sizeof(header));
    constexpr U count=513,n=4*count;
    std::vector<uint4> ids(count);
    std::vector<PxMat33> rest(count);
    std::vector<PxU16> slots(count);
    std::vector<M> materials(count);
    std::vector<float4> x(n);
    const PxQuat initial(0,0,.6f,.8f);
    write(f,&initial,1);
    for(U i=0;i<count;++i)
    {
        ids[i]=make_uint4(4*i,4*i+1,4*i+2,4*i+3);
        slots[i]=PxU16(i);
        rest[i]=PxMat33(PxVec3(i%2?.5f:1.f,0,0),PxVec3(.125f,1,0),PxVec3(0,.0625f,1));
        materials[i].youngs=i%19==0?0.f:(i%3==1?5.e5f:20000.f);
        materials[i].poissons=limit?.5f:i%5==0?0.f:(i%3==0?.49f:.35f);
        write(f,&ids[i],1);
        for(U j=0;j<3;++j)
        {
            const auto& v=rest[i][j];
            const float4 column=make_float4(v.x,v.y,v.z,0);
            write(f,&column,1);
        }
        const float4 pair=make_float4(materials[i].youngs,materials[i].poissons,0,0);
        write(f,&pair,1);
    }
    std::vector<S> bodies(1);
    S& b=bodies[0];
    std::memset(&b,0,sizeof(b));
    b.mVolumeFlags=PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR;
    b.mBodyFlags=PxDeformableBodyFlag::eDISABLE_SELF_COLLISION;
    b.mInitialRotation=initial;
    b.mNumTets=count;
    b.mTetIndices=upload(ids);
    b.mTetraRestPoses=upload(rest);
    b.mTetraRotations=alloc<float4>(count);
    b.mPosition_InvMass=alloc<float4>(n);
    b.mTetraStresses=alloc<PxMat33>(count);
    b.mTetraStressCoefficient=alloc<float>(count);
    b.mMaterialIndices=upload(slots);
    S* device=upload(bodies);
    U* active=upload(std::vector<U>{0});
    M* mat=upload(materials);
    for(U step=0;step<16;++step)
    {
        for(U phase=0;phase<2;++phase)
        {
            for(U i=0;i<count;++i)
            {
                const float a=(int(i%17)-8)*.03125f;
                const float h=(2*step+phase)/256.f;
                const float s=i%2?2.f:1.f;
                const PxVec3 v[]={{0,0,0},{s,h,0},{a,1+h,0},{h,.0625f,1+a}};
                for(U j=0;j<4;++j)
                {
                    const PxVec3 q=initial.rotate(v[j])+PxVec3(float(i%4),-.125f,2.f);
                    x[4*i+j]=make_float4(q.x,q.y,q.z,1);
                }
            }
            write(f,x.data(),n);
            ck(cudaMemcpy(b.mPosition_InvMass,x.data(),n*sizeof(float4),cudaMemcpyHostToDevice));
            if(!phase) sb_updateTetrahedraRotationsLaunch<<<(count+255)/256,256>>>(device,active);
            else sb_calculateStressLaunch<<<(count+255)/256,256>>>(device,active,mat);
            ck(cudaGetLastError());
        }
        capture(f,b.mTetraRotations,count);
        capture(f,b.mTetraStresses,count);
        capture(f,b.mTetraStressCoefficient,count);
    }
    for(auto p:allocated) ck(cudaFree(p));
    return std::fclose(f)!=0;
}
