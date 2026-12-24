// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool volumeTreeCase(vk::Context& ctx,const std::string& path,bool narrow)
{
    using U=PxU32;
    std::ifstream file(path.substr(0,path.find_last_of("/\\")+1)+"volume-tree-v1.ref",std::ios::binary);
    const auto read=[&](void* dst,size_t bytes){return bool(file.read(static_cast<char*>(dst),bytes));};
    constexpr char header[]="PhysX-4f5f4773/VolumeTree/1";
    char tag[sizeof(header)];
    U info[4],levels[6],order[43];
    constexpr U n=42364,t=10591,count=43,edges=685;
    if(!read(tag,sizeof(tag)) || std::memcmp(header,tag,sizeof(tag)) || !read(info,16) ||
       info[0]!=n || info[1]!=t || info[2]!=3 || info[3]!=count ||
       !read(levels,sizeof(levels)) || !read(order,sizeof(order))) return false;
    std::vector<Gu::BV32DataPacked> nodes(count);
    U total=0;
    for(auto& node:nodes)
    {
        if(!read(&node.mNbNodes,4) || node.mNbNodes>32 || !read(node.mData,4*node.mNbNodes)) return false;
        total+=node.mNbNodes;
    }
    std::vector<U> indices(4*t);
    if(total!=edges || !read(indices.data(),16*t)) return false;
    std::vector<PxU16> shortIndices(indices.size());
    for(U i=0;i<indices.size();++i)
    {
        if(indices[i]>=n) return false;
        shortIndices[i]=PxU16(indices[i]);
    }
    vk::VolumeTree tree(ctx);
    const auto build=[&](){return tree.build(n,t,narrow?static_cast<const void*>(shortIndices.data()):indices.data(),narrow,count,nodes.data());};
    // Cyclic root, duplicate parents, overlapping leaves and bad geometry.
    const auto original=nodes[0].mData[0];
    nodes[0].mData[0]=0;
    if(build()) return false;
    nodes[0].mData[0]=nodes[0].mData[1];
    if(build()) return false;
    nodes[0].mData[0]=original;
    const auto last=nodes.back().mData[0];
    nodes.back().mData[0]=nodes[0].mData[3];
    if(build()) return false;
    nodes.back().mData[0]=last;
    const U saved=indices.back();
    indices.back()=n;
    shortIndices.back()=PxU16(n);
    if(build()) return false;
    indices.back()=saved;
    shortIndices.back()=PxU16(saved);
    if(!build() || tree.depth()!=3 || build()) return false;
    struct Test
    {
        vk::ComputePass submit;
        vk::Buffer state,work,readback;
        Test(vk::Context& c):submit(c) {}
        ~Test(){for(auto* b:{&state,&work,&readback}) b->destroy(submit.device);}
    } test(ctx);
    auto& pass=test.submit;
    if(!pass.createCommands() || !test.state.create(ctx,16*(n+1),true) || !test.work.create(ctx,48,true) ||
       !test.readback.create(ctx,tree.boxes().size,true,false,true)) return false;
    auto* x=static_cast<PxVec4*>(test.state.mapped);
    auto* work=static_cast<PxVec4*>(test.work.mapped);
    const auto* actual=static_cast<const PxVec4*>(test.readback.mapped);
    auto run=[&](){
        std::memset(test.work.mapped,0,48);
        if(!pass.begin() || !tree.refit(pass.cmd,test.state,0,test.work,true,.03125f)) return false;
        const VkBufferCopy copy={0,0,tree.boxes().size};
        vkCmdCopyBuffer(pass.cmd,tree.boxes().handle,test.readback.handle,1,&copy);
        if(!pass.finish()) return false;
        tree.complete();
        return true;
    };
    for(U step=0;step<12;++step)
    {
        PxBounds3 root;
        float offset[2];
        PxBounds3 refs[count];
        if(!read(x,16*n) || !read(&root,24) || !read(offset,8) || !read(refs,sizeof(refs))) return false;
        x[n]=PxVec4(0,.0625f,0,0);
        if(!step)
        {
            const float lastX=x[n-1].x;
            x[n-1].x=std::numeric_limits<float>::quiet_NaN();
            if(!run() || static_cast<const U*>(test.work.mapped)[0]!=0x100000) return false;
            x[n-1].x=lastX;
        }
        if(!run() || static_cast<const U*>(test.work.mapped)[0] ||
           work[1]!=PxVec4(root.minimum,offset[0]) || work[2]!=PxVec4(root.maximum,offset[1])) return false;
        U start=count;
        for(U i=0;i<count;++i)
        {
            if(actual[2*i]!=PxVec4(refs[i].minimum,0) || actual[2*i+1]!=PxVec4(refs[i].maximum,0)) return false;
            PxVec4 lo[32],hi[32];
            const U slots=nodes[i].mNbNodes;
            if(!read(lo,16*slots) || !read(hi,16*slots)) return false;
            for(U j=0;j<slots;++j)
            {
                if(actual[2*start]!=lo[j] || actual[2*start+1]!=hi[j])
                { std::printf("Tree mismatch step %u node %u slot %u\n",step,i,j); return false; }
                ++start;
            }
        }
    }
    if(file.peek()!=std::char_traits<char>::eof() || file.bad()) return false;
    return true;
}
static bool volumeTree(vk::Context& ctx,const std::string& path)
{
    if(!volumeTreeCase(ctx,path,false) || !volumeTreeCase(ctx,path,true)) return false;
    std::puts("Volume tree: 12 CUDA frames, 43 packed nodes, 685 slots, CCD margins and retry passed");
    return true;
}
