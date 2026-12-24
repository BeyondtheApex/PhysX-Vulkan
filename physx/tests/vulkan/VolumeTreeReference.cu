// SPDX-License-Identifier: Apache-2.0
#include "VolumeReference.cuh"
#include "GuBV32.h"
#include "PxgNpKernelIndices.h"
extern "C" __global__ void sb_refitBoundLaunch(S*,const U*,U,float*,float*,float*,PxBounds3*,const U*);

int main(int argc,char** argv)
{
    FILE* f=nullptr;
    if(argc!=2 || fopen_s(&f,argv[1],"wb")) return 1;
    constexpr char tag[]="PhysX-4f5f4773/VolumeTree/1";
    write(f,tag,sizeof(tag));
    using Node=Gu::BV32DataPacked;
    using Level=Gu::BV32DataDepthInfo;
    constexpr U nodes=43,depth=3,frames=12;
    std::vector<Node> tree(nodes);
    std::vector<uint4> tets;
    std::vector<U> remap(nodes);
    Level levels[]={{0,1},{1,3},{4,nodes-4}};
    for(U i=0;i<nodes;++i)
    {
        tree[i].mNbNodes=i==0?4:i==1?32:i==2?14:i==3?3:1+(i*17)%32;
        tree[i].mDepth=i==0?0:i<4?1:2;
        remap[i]=i<4?i:nodes+3-i;
    }
    for(U i=0;i<nodes;++i)
    {
        auto& node=tree[i];
        for(U j=0;j<node.mNbNodes;++j)
        {
            U child=0;
            if(!i && j<3) child=j+1;
            if(i==1 && j<30) child=j+4;
            if(i==2 && j>=5) child=j+29;
            if(child)
                node.mData[j]=(child<<GU_BV4_CHILD_OFFSET_SHIFT_COUNT)|(tree[child].mNbNodes<<1);
            else
            {
                U count=1+(11*j+7*i)%32;
                node.mData[j]=(U(tets.size())<<7)|(count<<1)|1;
                for(U k=0;k<count;++k)
                {
                    U v=4*U(tets.size());
                    tets.push_back(make_uint4(v,v+1,v+2,v+3));
                }
            }
        }
    }
    const U n=4*U(tets.size());
    const uint4 header=make_uint4(n,U(tets.size()),depth,nodes);
    write(f,&header,1);
    write(f,levels,depth);
    write(f,remap.data(),nodes);
    for(auto& node:tree)
    {
        write(f,&node.mNbNodes,1);
        write(f,node.mData,node.mNbNodes);
    }
    write(f,tets.data(),tets.size());
    auto* packed=alloc<unsigned char>(16+sizeof(Node)*nodes+sizeof(levels)+4*nodes);
    auto* gpuTree=reinterpret_cast<Node*>(packed+16);
    ck(cudaMemcpy(packed,&header,16,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(gpuTree,tree.data(),sizeof(Node)*nodes,cudaMemcpyHostToDevice));
    ck(cudaMemcpy(gpuTree+nodes,levels,sizeof(levels),cudaMemcpyHostToDevice));
    ck(cudaMemcpy(packed+16+sizeof(Node)*nodes+sizeof(levels),remap.data(),4*nodes,cudaMemcpyHostToDevice));
    std::vector<S> bodies(1);
    S& b=bodies[0];
    std::memset(&b,0,sizeof(b));
    b.mNumTets=U(tets.size());
    b.mTetMeshData=packed;
    b.mTetIndices=upload(tets);
    b.mPosition_InvMass=alloc<float4>(n);
    b.mPackedNodeBounds=alloc<PxBounds3>(nodes);
    b.mBodyFlags=PxDeformableBodyFlag::eENABLE_SPECULATIVE_CCD;
    b.mOriginalContactOffset=.03125f;
    S* device=upload(bodies);
    U* active=upload(std::vector<U>{0});
    auto* bounds=alloc<PxBounds3>(1);
    auto* offsets=upload(std::vector<float>{0,0,.0625f});
    std::vector<float4> x(n);
    for(U step=0;step<frames;++step)
    {
        for(U i=0;i<n;++i)
        {
            float a=float(i/4)*.25f+float(step*step)*.5f;
            float h=float((i/4+step)%23)*.0625f;
            x[i]=make_float4(a+(i%4==1),h+(i%4==2),-a+(i%4==3),1);
        }
        ck(cudaMemcpy(b.mPosition_InvMass,x.data(),n*sizeof(float4),cudaMemcpyHostToDevice));
        sb_refitBoundLaunch<<<1,dim3(32,SB_REFIT_WAPRS_PER_BLOCK)>>>(device,active,1,offsets,offsets+1,offsets+2,bounds,active);
        ck(cudaGetLastError());
        ck(cudaMemcpy(tree.data(),gpuTree,nodes*sizeof(Node),cudaMemcpyDeviceToHost));
        write(f,x.data(),n);
        capture(f,bounds,1);
        capture(f,offsets,2);
        capture(f,b.mPackedNodeBounds,nodes);
        for(auto& node:tree)
        {
            write(f,node.mMin,node.mNbNodes);
            write(f,node.mMax,node.mNbNodes);
        }
    }
    for(auto p:allocated) ck(cudaFree(p));
    return std::fclose(f)!=0;
}
