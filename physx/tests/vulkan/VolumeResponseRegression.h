// SPDX-License-Identifier: Apache-2.0
#pragma once
static bool volumeSelf(vk::Context& ctx,const std::string& path)
{
    using U=PxU32;
    std::ifstream file(path.substr(0,path.find_last_of("/\\")+1)+"volume-response-v1.ref",std::ios::binary);
    const auto read=[&](void* dst,size_t bytes){return bool(file.read(static_cast<char*>(dst),bytes));};
    constexpr char header[]="PhysX-4f5f4773/VolumeSelf/2";
    char tag[sizeof(header)];
    U info[4];
    constexpr U n=2056,t=514,count=18,edges=274;
    if(!read(tag,sizeof(tag)) || std::memcmp(header,tag,sizeof(tag)) || !read(info,16) ||
       info[0]!=n || info[1]!=t || info[2]!=2 || info[3]!=count) return false;
    std::vector<Gu::BV32DataPacked> nodes(count);
    U total=0;
    for(auto& node:nodes)
    {
        if(!read(&node.mNbNodes,4) || node.mNbNodes>32 || !read(node.mData,4*node.mNbNodes)) return false;
        total+=node.mNbNodes;
    }
    std::vector<U> indices(4*t),owners(n);
    std::vector<PxU8> surface(n),hints(t);
    std::vector<float> coefficients(t);
    U filters=0;
    if(total!=edges || !read(indices.data(),16*t) || !read(owners.data(),4*n) || !read(surface.data(),n) ||
       !read(hints.data(),t) || !read(coefficients.data(),4*t) || !read(&filters,4) || filters>n) return false;
    vk::VolumeTree tree(ctx);
    if(!tree.build(n,t,indices.data(),false,count,nodes.data())) return false;
    vk::VolumeSelf detect(ctx);
    vk::VolumeSelf::Push p={n,t,count,edges,filters,0,n,0,.125f,.0625f*.0625f,.125f};
    vk::VolumeResponse response(ctx);
    std::vector<U> ends(t);
    std::vector<U> pairs(2*filters);
    if(!read(pairs.data(),8*filters) || !read(ends.data(),4*t) || !ends.back() || ends.back()>40*t) return false;
    vk::VolumeResponse::Push prm={n,t,n,t,ends.back(),0,0,0,0,.0078125f,1.f/64,64.f};
    struct Test
    {
        vk::ComputePass submit;
        vk::Buffer data,work,output,model,state;
        Test(vk::Context& c):submit(c) {}
        ~Test(){for(auto* b:{&data,&work,&output,&model,&state}) b->destroy(submit.device);}
    } test(ctx);
    auto& pass=test.submit;
    if(!pass.createCommands() || !test.data.create(ctx,detect.inputBytes(p),true) || !test.work.create(ctx,16*(1+2*n),true,false,true) ||
       !test.output.create(ctx,response.bufferBytes(prm),true,false,true) ||
       !test.model.create(ctx,response.inputBytes(prm),true) || !test.state.create(ctx,48*n,true)) return false;
    auto* words=static_cast<U*>(test.data.mapped);
    auto* out=static_cast<const U*>(test.output.mapped);
    for(U i=0;i<n;++i) words[8*n+i]=surface[i]?owners[i]:0xffffffffu;
    for(U i=0;i<t;++i) words[9*n+i]=hints[i];
    std::memcpy(words+9*n+t,coefficients.data(),4*t);
    std::memcpy(words+9*n+2*t,pairs.data(),8*filters);
    auto* model=static_cast<U*>(test.model.mapped);
    auto* next=static_cast<PxVec4*>(test.state.mapped);
    auto* work=static_cast<PxVec4*>(test.work.mapped);
    std::memcpy(model,indices.data(),16*t);
    for(U i=0;i<t;++i)
    {
        const float friction=i%3==0?.125f:i%3==1?.375f:0;
        std::memcpy(model+4*t+i,&friction,4);
    }
    std::memcpy(model+5*t,ends.data(),4*t);
    if(!read(model+6*t,4*ends.back()) || !read(next+n,16*n) || !read(work+1,16*n)) return false;
    float maxFields[3]={};
    U errors[3]={},samples[3]={};
    const auto check=[&](U kind,U index,float actual,float value)
    {
        const float error=std::abs(actual-value);
        ++samples[kind];
        if(!std::isfinite(error) || error>1.e-5f)
        {
            if(errors[kind]++<4) std::printf("Mismatch kind %u index %u %.9g expected %.9g\n",kind,index,actual,value);
        }
        maxFields[kind]=PxMax(maxFields[kind],error);
    };
    auto run=[&](){
        std::memset(test.work.mapped,0,16);
        if(!pass.begin() || !tree.refit(pass.cmd,test.data,0,test.work,false,.0625f) ||
           !detect.detect(pass.cmd,tree,test.data,test.output,p) || !pass.finish()) return false;
        tree.complete();
        return !static_cast<const U*>(test.work.mapped)[0];
    };
    U hits=0,misses=0,bad=0;
    float peak=0;
    for(U step=0;step<16;++step)
    {
        U expected=0;
        if(!read(words,32*n) || !read(&expected,4) || !expected || expected>257) return false;
        if(!step)
        {
            p.capacity=expected-1;
            if(!run() || out[0]!=4 || out[1]!=expected) {std::printf("short %u %u %u\n",out[0],out[1],expected);return false;}
            p.capacity=n;
        }
        if(!run() || out[0]) return false;
        hits+=expected;
        if(out[1]!=expected) std::printf("step %u found %u expected %u\n",step,out[1],expected);
        std::vector<U> contacted;
        std::vector<bool> seen(n);
        for(U j=0;j<expected;++j)
        {
            U pair[2];
            float ref[16];
            if(!read(pair,8) || !read(ref,64) || pair[0]>=t || pair[1]>=t) return false;
            const U v=pair[0]*4;
            contacted.push_back(v);
            auto* item=out+4+12*v;
            if(item[0]!=pair[0] || item[1]!=pair[1] || item[2]!=v || seen[v])
            {
                if(misses++<5) std::printf("miss step %u v%u got %u %u expected %u %u\n",step,v,item[0],item[1],pair[0],pair[1]);
                continue;
            }
            seen[v]=true;
            float actual[16];
            std::memcpy(actual,item+4,32);
            std::memcpy(actual+8,words+4*v,12); actual[11]=0;
            std::memcpy(actual+12,item+4,16);
            for(U k=0;k<16;++k)
            {
                const float err=std::abs(actual[k]-ref[k]);
                if(!std::isfinite(err)) return false;
                peak=PxMax(peak,err);
                if(err>1.e-5f && bad++<6)
                    std::printf("contact step %u v%u k%u %.9g expected %.9g\n",step,v,k,actual[k],ref[k]);
            }
        }
        for(U v=0;v<n;++v) if(!seen[v] && out[4+12*v]!=0xffffffffu) ++misses;
        if(misses) return false;
        std::memcpy(next,words,16*n);
        std::memcpy(next+2*n,words,16*n);
        prm.tgs=0;
        prm.bias=64;
        if(!pass.begin() || !response.prepare(pass.cmd,test.model,test.state,test.work,test.output,prm) ||
           !pass.finish() || static_cast<const U*>(test.work.mapped)[0]) return false;
        for(U v:contacted)
        {
            U pair[2];
            float truth[13];
            if(!read(pair,8) || !read(truth,52)) return false;
            const U* partial=out+4+12*n+16*v;
            if(partial[0]!=pair[0] || partial[1]!=pair[1]) return false;
            float row[13];
            std::memcpy(row,partial+4,32);
            std::memcpy(row+8,out+4+12*v+8,16);
            for(U k=8;k<11;++k) row[k]=-row[k];
            row[11]-=2*prm.rest;
            std::memcpy(row+12,partial+2,4);
            for(U k=0;k<13;++k) check(0,k,row[k],truth[k]);
        }
        for(U mode=0;mode<2;++mode)
        {
            prm.tgs=mode;
            prm.bias=mode?48.f:64.f;
            for(U iteration=0;iteration<2;++iteration)
            {
                std::memset(work+1+n,0,16*n);
                if(!pass.begin() || (!iteration && !response.prepare(pass.cmd,test.model,test.state,test.work,test.output,prm)) ||
                   !response.solve(!iteration) || !pass.finish() || static_cast<const U*>(test.work.mapped)[0]) return false;
                for(U v:contacted)
                {
                    float actual[2],truth[2];
                    std::memcpy(actual,out+4+12*n+16*v+12,8);
                    if(!read(truth,8)) return false;
                    for(U k=0;k<2;++k) check(1,k,actual[k],truth[k]);
                }
                std::vector<PxVec4> delta(n);
                if(!read(delta.data(),16*n)) return false;
                for(U i=0;i<n;++i)
                    for(U k=0;k<4;++k) check(2,4*i+k,work[1+n+i][k],delta[i][k]);
            }
        }
    }
    std::printf("Volume self: %u contacts, %u missed or extra, %u outside, peak %.9g\n",hits,misses,bad,peak);
    for(U i=0;i<3;++i) std::printf("Response field %u errors %u/%u peak %.9g\n",i,errors[i],samples[i],maxFields[i]);
    if(hits!=2410 || samples[0]!=31330 || samples[1]!=19280 || samples[2]!=526336) return false;
    const bool ok=!errors[0] && !errors[1] && !errors[2] && !misses && !bad && file.peek()==std::char_traits<char>::eof() && !file.bad();
    if(ok) std::puts("Volume response: 2410 CUDA contacts, remap, PGS, TGS and capacity retry passed");
    return ok;
}
