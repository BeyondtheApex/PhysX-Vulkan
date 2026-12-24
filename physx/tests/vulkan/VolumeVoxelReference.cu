// SPDX-License-Identifier: Apache-2.0
#include "VolumeReference.cuh"
extern "C" __global__ void sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch(S*,const U*,U,float,bool,M*);
extern "C" __global__ void sb_gm_applyDeformationDeltasLaunch(S*,const U*,float);

// Independent strips of three face-sharing cells. The first cell uses
// GS, the remaining two both contribute to the same four Jacobi vertices.
static void simulate(FILE* file,U arity,bool tgs)
{
    constexpr U strips=129,n=strips*16,cells=strips*3,iterations=6;
    const U t=cells*arity;
    const float dt=1.f/128,step=tgs?dt/iterations:dt;
    const U corners[][4]={
        {0,6,3,5},{0,1,5,3},{6,7,3,5},{4,5,6,0},{2,3,0,6},
        {1,7,4,2},{1,0,2,4},{7,6,4,2},{5,4,1,7},{3,2,7,1},
        {0,1,6,2},{0,1,4,6},{1,4,6,5},{1,2,3,6},{1,3,7,6},{1,5,6,7}
    };
    std::vector<float4> pos(n),vel(n),rot(t),parameters(cells),columns(3*t);
    std::vector<uint4> ids(t),pull(2*cells);
    std::vector<U> jacobi;
    std::vector<PxgMat33Block> rest((t+31)/32);
    std::vector<M> materials(cells);
    std::vector<PxU16> materialId(cells);
    std::vector<PxVec3> points(n);
    for(U i=0;i<n;++i)
    {
        U strip=i/16;
        float scale=strip%2?1.f:.5f;
        PxVec3 p=scale*PxVec3(float(i/4%4),float(i/2%2),float(i%2));
        points[i]=p;
        float shear=(int(strip%13)-6)*.03125f;
        float w=(i%13==0)?0.f:.25f*(1+(i+strip)%5);
        pos[i]=make_float4(p.x+shear*p.y,p.y+p.z*.0625f,p.z*(1+shear),w);
        vel[i]=make_float4(p.z*.125f,p.x*.0625f,-p.y*.25f,w);
        if(i%16>=4) jacobi.push_back(i);
    }
    for(U i=0;i<cells;++i)
    {
        U a=16*(i%strips)+4*(i/strips);
        bool flip=arity==5 && i%2;
        pull[i]=make_uint4(a|(U(flip)<<31),a+4,a+1,a+5);
        pull[i+cells]=make_uint4(a+2,a+6,a+3,a+7);
        materialId[i]=PxU16(i);
        auto& m=materials[i];
        m.youngs=i%3?20000.f:500000.f;
        m.poissons=i%5?.35f:.5f;
        m.elasticityDamping=i%3?.001f:0;
        m.materialModel=i%2?PxDeformableVolumeMaterialModel::eCO_ROTATIONAL:PxDeformableVolumeMaterialModel::eNEO_HOOKEAN;
        parameters[i]=make_float4(m.youngs,m.poissons,m.elasticityDamping,float(m.materialModel));
        for(U k=0;k<arity;++k)
        {
            const U* pattern=corners[(arity==6?10:flip?5:0)+k];
            U v[4];
            for(U j=0;j<4;++j) v[j]=a+4*(pattern[j]%2)+pattern[j]/2;
            U j=i*arity+k,idx=i+k*cells;
            ids[j]=make_uint4(v[0],v[1],v[2],v[3]);
            PxVec3 origin=points[v[0]];
            PxMat33 inv=PxMat33(points[v[1]]-origin,points[v[2]]-origin,points[v[3]]-origin).getInverse();
            if(!(inv.getDeterminant()>0)) std::exit(4);
            storePxMat33(rest[idx/32],idx%32,inv);
            for(U h=0;h<3;++h) columns[3*j+h]=make_float4(inv[h].x,inv[h].y,inv[h].z,0);
        }
    }
    const U info[]={n,t,arity,iterations,U(tgs)};
    write(file,info,5);
    write(file,pos.data(),n); write(file,vel.data(),n);
    write(file,ids.data(),t); write(file,pull.data(),pull.size());
    write(file,parameters.data(),cells); write(file,columns.data(),columns.size());
    write(file,jacobi.data(),jacobi.size());
    std::vector<S> bodies(1);
    S& b=bodies[0];
    std::memset(&b,0,sizeof(b));
    b.mNumVertsGM=n; b.mNumTetsGM=t; b.mNumTetsPerElement=arity; b.mNumPartitionsGM=9;
    b.mNumJacobiVertices=U(jacobi.size()); b.mJacobiScale=.5f;
    b.mSimJacobiVertIndices=upload(jacobi);
    b.mSimAccumulatedPartitionsCP=upload(std::vector<U>{strips,strips,strips,strips,strips,strips,strips,strips,cells});
    b.mMaxLinearVelocity=PX_MAX_F32;
    b.mInitialRotation=PxQuat(PxIdentity);
    b.mSimPosition_InvMass=upload(pos); b.mSimVelocity_InvMass=upload(vel);
    b.mSimTetraRestPoses=upload(rest); b.mSimTetraRotations=upload(rot);
    b.mSimPullIndices=upload(pull);
    b.mOrderedMaterialIndices=upload(materialId);
    b.mSimDeltaPos=alloc<float4>(n); b.mSimDelta=alloc<float4>(n);
    b.mVertsAreDeformed=alloc<bool>(n); b.mVertsCanNotDeform=alloc<bool>(n);
    b.mSimTetraMultipliers=alloc<PxgSpatialVectorBlock>(rest.size());
    S* device=upload(bodies);
    U* active=upload(std::vector<U>{0});
    M* material=upload(materials);
    float* ccd=alloc<float>(1);
    sb_gm_preIntegrateLaunch<<<(n+1023)/1024,dim3(32,32)>>>(device,active,PxVec3(0),dt,tgs,ccd,false);
    ck(cudaGetLastError());
    for(U j=0;j<iterations;++j)
    {
        if(tgs) sb_gm_stepSoftbodyLaunch<<<(n+1023)/1024,1024>>>(device,active,step,PxVec3(0),false);
        sb_gm_cp_solveTetrahedronsPartitionLaunch<<<(strips+31)/32,32>>>(device,active,1,1.f/step,0,tgs,!j,material);
        ck(cudaGetLastError());
        sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch<<<(2*strips+31)/32,32>>>(device,active,1,1.f/step,tgs,material);
        ck(cudaGetLastError());
        sb_gm_applyDeformationDeltasLaunch<<<(jacobi.size()+255)/256,256>>>(device,active,1.f/step);
        ck(cudaGetLastError());
        capture(file,b.mSimPosition_InvMass,n);
        capture(file,b.mSimVelocity_InvMass,n);
        capture(file,b.mSimDeltaPos,n);
        std::vector<PxgSpatialVectorBlock> blocks(rest.size());
        ck(cudaMemcpy(rot.data(),b.mSimTetraRotations,t*sizeof(float4),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(blocks.data(),b.mSimTetraMultipliers,blocks.size()*sizeof(blocks[0]),cudaMemcpyDeviceToHost));
        for(U a=0;a<t;++a) write(file,&rot[a/arity+(a%arity)*cells],1);
        for(U a=0;a<t;++a)
        {
            U idx=a/arity+(a%arity)*cells;
            write(file,&blocks[idx/32].mbyz[idx%32],1);
        }
    }
    for(auto ptr:allocated) ck(cudaFree(ptr));
    allocated.clear();
}
int main(int argc,char** argv)
{
    FILE* f=nullptr;
    if(argc!=2 || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char header[]="PhysX-4f5f4773/VolumeVoxel/1";
    write(f,header,sizeof(header));
    for(U arity:{5u,6u})
    {
        simulate(f,arity,false);
        simulate(f,arity,true);
    }
    return std::fclose(f)!=0;
}
