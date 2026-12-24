// SPDX-License-Identifier: Apache-2.0
#include "VolumeReference.cuh"
#include "GuBV32.h"
#include "PxgDeformableContactInfo.h"
#include "PxgDeformableConstraints.h"
using Info=PxgFemFemContactInfo;
using Block=PxgSoftBodySoftBodyConstraintBlock;
extern "C" __global__ void sb_fem_contact_remap_to_simLaunch(const S*,float4*,float4*,Info*,U*,U*,U);
extern "C" __global__ void sb_softbodyContactPrepareLaunch(S*,float4*,float4*,float4*,float4*,Info*,U*,Block*,float2*,U);
extern "C" __global__ void sb_solveOutputSSDeltaVLaunch(S*,Info*,Block*,U*,float,float,float2*,M*);
extern "C" __global__ void sb_solveOutputSSDeltaVLaunchTGS(S*,Info*,Block*,U*,float,float,float2*,M*);
#include "PxgNpKernelIndices.h"
extern "C" __global__ void sb_refitBoundLaunch(S*,const U*,U,float*,float*,float*,PxBounds3*,const U*);
extern "C" __global__ void sb_selfCollisionMidphaseGeneratePairsLaunch(const U*,const float*,const S*,PxgSoftBodyContactWriter);

int main(int argc,char** argv)
{
    FILE* f=nullptr;
    if(argc!=2 || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char tag[]="PhysX-4f5f4773/VolumeSelf/2";
    write(f,tag,sizeof(tag));
    using Node=Gu::BV32DataPacked;
    using Level=Gu::BV32DataDepthInfo;
    constexpr U cells=257,tets=2*cells,n=4*tets,nodes=18;
    std::vector<Node> tree(nodes);
    std::vector<U> remap(nodes),owners(n);
    std::vector<PxU8> surface(n),faces(tets);
    std::vector<float> stress(tets);
    std::vector<PxgNonRigidFilterPair> excluded;
    std::vector<uint4> ids(tets);
    for(U i=0;i<tets;++i)
    {
        ids[i]=make_uint4(4*i,4*i+1,4*i+2,4*i+3);
        for(U j=0;j<4;++j) owners[4*i+j]=i;
    }
    tree[0].mNbNodes=nodes-1;
    for(U i=1;i<nodes;++i)
    {
        remap[i]=i;
        tree[i].mNbNodes=i+1==nodes?1:16;
        tree[i].mDepth=1;
        tree[0].mData[i-1]=(i<<GU_BV4_CHILD_OFFSET_SHIFT_COUNT)|(tree[i].mNbNodes<<1);
        for(U j=0;j<tree[i].mNbNodes;++j)
            tree[i].mData[j]=((32*(i-1)+2*j)<<7)|5;
    }
    for(U i=0;i<cells;++i)
    {
        surface[8*i]=surface[8*i+4]=1;
        faces[2*i]=i%23==21?0:i%7==0?1:15;
        stress[2*i]=i%19==1?.25f:0;
        if(i%13==9 || i%17==8)
        {
            PxgNonRigidFilterPair item;
            item.index0=8*i+4;
            item.index1=i%13==9?2*i:PX_MAX_NB_DEFORMABLE_VOLUME_TET;
            excluded.push_back(item);
        }
    }
    Level levels[]={{0,1},{1,17}};
    const uint4 header=make_uint4(n,tets,2,nodes);
    write(f,&header,1);
    for(auto& node:tree)
    {
        write(f,&node.mNbNodes,1);
        write(f,node.mData,node.mNbNodes);
    }
    write(f,ids.data(),ids.size());
    write(f,owners.data(),n);
    write(f,surface.data(),n);
    write(f,faces.data(),tets);
    write(f,stress.data(),tets);
    U filters=U(excluded.size());
    write(f,&filters,1);
    for(auto& item:excluded)
    {
        const U pair[]={U(item.index0),item.index1};
        write(f,pair,2);
    }

    auto* packed=alloc<unsigned char>(16+sizeof(Node)*nodes+sizeof(levels)+4*nodes);
    auto* gpuTree=reinterpret_cast<Node*>(packed+16);
    ck(cudaMemcpy(packed,&header,16,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(gpuTree,tree.data(),sizeof(Node)*nodes,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(gpuTree+nodes,levels,sizeof(levels),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(packed+16+sizeof(Node)*nodes+sizeof(levels),remap.data(),4*nodes,cudaMemcpyHostToDevice));
    std::vector<S> bodies(1);
    S& b=bodies[0];
    std::memset(&b,0,sizeof(b));
    b.mNumTets=tets;
    b.mNumVerts=n;
    b.mTetMeshData=packed;
    b.mTetIndices=upload(ids);
    b.mPosition_InvMass=alloc<float4>(n);
    b.mRestPosition=alloc<float4>(n);
    b.mPackedNodeBounds=alloc<PxBounds3>(nodes);
    b.mTetMeshSurfaceHint=upload(faces);
    b.mTetraStressCoefficient=upload(stress);
    b.mSurfaceVertsHint=upload(surface);
    b.mSurfaceVertToTetRemap=upload(owners);
    b.mSelfCollisionStressTolerance=.125f;
    b.mSelfCollisionFilterDistance=.0625f;
    b.mFilteringPairs=upload(excluded);
    b.mNumFilterPairs=filters;
    std::vector<U> ends(tets),candidates;
    std::vector<PxU16> slots(tets);
    std::vector<M> materials(3);
    materials[0].dynamicFriction=.125f;
    materials[1].dynamicFriction=.375f;
    materials[2].dynamicFriction=0;
    for(U i=0;i<tets;++i)
    {
        slots[i]=PxU16(i%3);
        // Include candidates past the first warp. Distant tets cannot
        // win, but the last item must still participate in the search.
        if(i%3==1) for(U j=0;j<35;++j) candidates.push_back((i+126+2*j)%tets);
        candidates.push_back(i);
        ends[i]=U(candidates.size());
    }
    write(f,ends.data(),tets);
    write(f,candidates.data(),candidates.size());
    b.mTetsRemapColToSim=upload(candidates);
    b.mTetsAccumulatedRemapColToSim=upload(ends);
    b.mSimTetIndices=b.mTetIndices;
    b.mSimPosition_InvMass=b.mPosition_InvMass;
    b.mSimVelocity_InvMass=alloc<float4>(n);
    b.mSimDeltaPos=alloc<float4>(n);
    b.mSimDelta=alloc<float4>(n);
    b.mRestDistance=.0078125f;
    b.mMaterialIndices=upload(slots);
    M* mat=upload(materials);
    U* prior=alloc<U>(1);
    auto* constraints=alloc<Block>((n+31)/32);
    auto* forces=alloc<float2>(n);
    std::vector<float4> velocity(n),displacement(n);
    for(U i=0;i<n;++i)
    {
        float speed=(int(i%7)-3)*.125f;
        velocity[i]=make_float4(speed,-speed*.5f,.125f,1);
        displacement[i]=make_float4(speed/64,-speed/128,.125f/64,1);
    }
    ck(cudaMemcpy(b.mSimVelocity_InvMass,velocity.data(),16*n,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(b.mSimDeltaPos,displacement.data(),16*n,cudaMemcpyHostToDevice));
    write(f,velocity.data(),n);
    write(f,displacement.data(),n);
    S* device=upload(bodies);
    U* active=upload(std::vector<U>{0});
    auto* bounds=alloc<PxBounds3>(1);
    auto* offsets=upload(std::vector<float>{.0625f,.0625f,0});
    auto* output=alloc<float4>(4*n);
    PxgSoftBodyContactWriter writer={output,output+n,output+2*n,output+3*n,alloc<PxgFemFemContactInfo>(n),alloc<U>(1),n};
    std::vector<float4> x(n),rest(n);
    for(U step=0;step<16;++step)
    {
        for(U i=0;i<cells;++i)
        {
            U v=8*i;
            const float a=float(i)*4.f;
            const float h=(int((i+step)%19)-9)*.015625f;
            x[v]=make_float4(a,0,0,1);
            x[v+1]=make_float4(a+1,0,0,1);
            x[v+2]=make_float4(a,1,0,1);
            x[v+3]=make_float4(a,0,i%31==4?-.5f:1.f,1);
            for(U j=0;j<4;++j) rest[v+j]=x[v+j];
            float4 p=make_float4(a+.25f,.1875f,h,1);
            if(i%6==1) p=make_float4(a+h,.25f,.375f,1);
            if(i%6==2) p=make_float4(a+.25f,h,.375f,1);
            if(i%6==3) p=make_float4(a+.375f,.375f,.25f-h,1);
            if(i%6==4) p=make_float4(a-.03125f,.25f,h,1);
            if(i%6==5) p=make_float4(a-.03125f,-.0625f,h,1);
            for(U j=0;j<4;++j)
            {
                x[v+4+j]=make_float4(p.x+(j==1),p.y+(j==2),p.z+(j==3),1);
                rest[v+4+j]=x[v+4+j];
                rest[v+4+j].z+=i%11==0?0.f:2.f;
            }
        }
        ck(cudaMemcpy(b.mPosition_InvMass,x.data(),n*sizeof(float4),cudaMemcpyHostToDevice));
        ck(cudaMemcpy(b.mRestPosition,rest.data(),n*sizeof(float4),cudaMemcpyHostToDevice));
        ck(cudaMemset(writer.totalContactCount,0,4));
        sb_refitBoundLaunch<<<1,dim3(32,SB_REFIT_WAPRS_PER_BLOCK)>>>(device,active,1,offsets,offsets+1,offsets+2,bounds,active);
        ck(cudaGetLastError());
        sb_selfCollisionMidphaseGeneratePairsLaunch<<<(n+1)/2,dim3(32,MIDPHASE_WARPS_PER_BLOCK)>>>(active,offsets+1,device,writer);
        ck(cudaGetLastError());
        U found=0;
        ck(cudaMemcpy(&found,writer.totalContactCount,4,cudaMemcpyDeviceToHost));
        if(!found || found>cells) return 2;
        std::vector<PxgFemFemContactInfo> infos(found);
        std::vector<float4> results(4*n);
        ck(cudaMemcpy(infos.data(),writer.outContactInfo,found*sizeof(infos[0]),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(results.data(),output,4*n*sizeof(float4),cudaMemcpyDeviceToHost));
        std::vector<U> ordered(cells,0xffffffffu);
        for(U i=0;i<found;++i)
        {
            U cell=U(infos[i].pairInd0)/2;
            if(cell>=cells || infos[i].pairInd1!=2*cell || ordered[cell]!=0xffffffffu) return 3;
            ordered[cell]=i;
        }
        write(f,x.data(),n);
        write(f,rest.data(),n);
        write(f,&found,1);
        for(U i:ordered) if(i!=0xffffffffu)
        {
            const U pair[]={U(infos[i].pairInd0),infos[i].pairInd1};
            write(f,pair,2);
            for(U j=0;j<4;++j) write(f,&results[j*n+i],1);
        }
        sb_fem_contact_remap_to_simLaunch<<<dim3((found+1)/2,2),dim3(32,2)>>>(device,writer.outBarycentric0,writer.outBarycentric1,
            writer.outContactInfo,writer.totalContactCount,prior,n);
        ck(cudaGetLastError());
        sb_softbodyContactPrepareLaunch<<<(found+127)/128,128>>>(device,output,output+n,output+2*n,output+3*n,
            writer.outContactInfo,writer.totalContactCount,constraints,forces,n);
        ck(cudaGetLastError());
        std::vector<Block> blocks((found+31)/32);
        ck(cudaMemcpy(blocks.data(),constraints,blocks.size()*sizeof(Block),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(infos.data(),writer.outContactInfo,found*sizeof(Info),cudaMemcpyDeviceToHost));
        for(U i:ordered) if(i!=0xffffffffu)
        {
            const U pair[]={U(infos[i].pairInd0),infos[i].pairInd1};
            write(f,pair,2);
            auto& block=blocks[i/32];
            write(f,&block.barycentric0[i%32],1);
            write(f,&block.barycentric1[i%32],1);
            write(f,&block.normal_pen[i%32],1);
            write(f,&block.velMultiplier[i%32],1);
        }
        for(U mode=0;mode<2;++mode)
        {
            ck(cudaMemset(forces,0,n*sizeof(float2)));
            for(U iteration=0;iteration<2;++iteration)
            {
                ck(cudaMemset(b.mSimDelta,0,n*sizeof(float4)));
                if(mode) sb_solveOutputSSDeltaVLaunchTGS<<<(found+127)/128,128>>>(device,writer.outContactInfo,
                    constraints,writer.totalContactCount,1.f/64,48.f,forces,mat);
                else sb_solveOutputSSDeltaVLaunch<<<(found+127)/128,128>>>(device,writer.outContactInfo,
                    constraints,writer.totalContactCount,1.f/64,64.f,forces,mat);
                ck(cudaGetLastError());
                std::vector<float2> lambdas(found);
                ck(cudaMemcpy(lambdas.data(),forces,found*sizeof(float2),cudaMemcpyDeviceToHost));
                for(U i:ordered) if(i!=0xffffffffu) write(f,&lambdas[i],1);
                capture(f,b.mSimDelta,n);
            }
        }
        std::printf("Step %u contacts %u\n",step,found);
    }
    for(auto p:allocated) ck(cudaFree(p));
    return std::fclose(f)!=0;
}
