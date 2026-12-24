// SPDX-License-Identifier: Apache-2.0
struct VolumeChecks
{
    using Word=PxU32;
    using Layout=vk::VolumeLayout;
    vk::VolumeMotion pass;
    vk::Buffer input,state,next,work,recorded,corrections;
    Layout l={};
    vk::VolumeTime time={};
    Word rows=0;
    explicit VolumeChecks(vk::Context& ctx):pass(ctx) {}
    ~VolumeChecks()
    {
        for(auto* b:{&input,&state,&next,&work,&recorded,&corrections}) b->destroy(pass.device);
    }
    static float decode(Word w)
    {
        float f;
        std::memcpy(&f,&w,4);
        return f;
    }
    void snapshot()
    {
        VkDeviceSize bytes=16ull*(2*l.vertices+l.collision);
        const VkBufferCopy positions={0,16ull*rows,bytes};
        const VkBufferCopy delta={16,16ull*rows+bytes,32ull*l.vertices};
        vkCmdCopyBuffer(pass.cmd,next.handle,recorded.handle,1,&positions);
        vkCmdCopyBuffer(pass.cmd,work.handle,recorded.handle,1,&delta);
        rows+=4*l.vertices+l.collision;
    }
    bool runPass(Word error)
    {
        if(!pass.init() || !pass.begin()) return false;
        rows=0;
        auto shortBuffer=work;
        --shortBuffer.size;
        if(pass.prepare(pass.cmd,l,time,input,state,next,shortBuffer) ||
           pass.prepare(pass.cmd,l,time,input,state,state,work) ||
           !pass.prepare(pass.cmd,l,time,input,state,next,work)) return false;
        if(pass.commit() || (time.positionIterations && pass.finalize())) return false;
        snapshot();
        for(Word i=0;i<time.positionIterations;++i)
        {
            if(!pass.step() || !pass.embed()) return false;
            snapshot();
        }
        if(pass.step()) return false;
        for(Word i=0;i<2;++i)
        {
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            const VkBufferCopy copy={16ull*i*l.vertices,16ull*(1+l.vertices),16ull*l.vertices};
            vkCmdCopyBuffer(pass.cmd,corrections.handle,work.handle,1,&copy);
            if(!(i?pass.applyDeformation():pass.applyExternal()) || !pass.embed()) return false;
            snapshot();
        }
        if(!pass.finalize() || pass.applyExternal() || pass.finalize()) return false;
        snapshot();
        if(!pass.commit() || pass.commit() || !pass.finish()) return false;
        const auto status=static_cast<const Word*>(work.mapped)[0];
        if(status!=error)
        {
            std::printf("Volume status expected %u got %u\n",error,status);
            return false;
        }
        return true;
    }

    // 65537 four-vertex volumes force the virtual vertex grid past 65535
    // workgroups. The last actor uses the first bit of a new mask tile.
    bool wide()
    {
        constexpr Word k=65537,n=k*4;
        l={k,n,k,k,0};
        time={0,-8,0,.125f,1,.5f,0,false};
        if(!input.create(pass.ctx,l.inputBytes(),true) || !state.create(pass.ctx,l.stateBytes(),true) ||
           !next.create(pass.ctx,l.stateBytes(),true) || !work.create(pass.ctx,l.workBytes(),true)) return false;
        std::memset(input.mapped,0,size_t(input.size));
        std::memset(state.mapped,0,size_t(state.size));
        auto* meta=static_cast<Word*>(input.mapped);
        auto* x=static_cast<float*>(state.mapped);
        for(Word b=0;b<k;++b)
        {
            Layout::Body body={4*b+4,b+1,b+1,0,Layout::Speculative,0,10,1,.25f,.125f,3,0};
            std::memcpy(meta+12*b,&body,sizeof(body));
            for(Word j=0;j<4;++j)
            {
                meta[12*k+4*n+4*b+j]=j;
                auto* v=x+4*(4*b+j);
                v[0]=float(j);
                v[1]=2;
                v[2]=float(b);
                v[3]=float(b&1);
            }
            meta[12*k+4*n+8*k+4*b+1]=0x3f800000u;
            x[4*(2*n+k+b)]=.0625f;
        }
        std::vector<float> prior(x,x+state.size/4);
        for(Word testId=0;testId<2;++testId)
        {
            if(!pass.init() || !pass.begin() || !pass.prepare(pass.cmd,l,time,input,state,next,work) ||
               !pass.applyDeformation()) return false;
            if(!testId) vkCmdFillBuffer(pass.cmd,next.handle,16ull*(2*n-1),4,0x7f800000u);
            if(!pass.finalize() || !pass.commit() || !pass.finish()) return false;
            if(static_cast<Word*>(work.mapped)[0]!=(testId?0u:16u)) return false;
            if(!testId && std::memcmp(prior.data(),x,size_t(state.size))) return false;
        }
        const auto* bits=static_cast<const Word*>(work.mapped)+4*(1+3*n+2*k);
        for(Word b=0;b<k;++b)
        {
            const bool moving=(b&1)!=0;
            const auto* info=static_cast<const Word*>(state.mapped)+4*(2*n+k+b);
            if(decode(info[0])!=(moving?.5f:0.f) || decode(info[1])!=(moving?.125f:0.f) ||
               info[2]!=Word(moving) || info[3]!=Word(!moving) || ((bits[b/32]>>(b%32))&1)!=info[3]) return false;
            for(Word j=0;j<4;++j)
            {
                auto* pos=x+4*(4*b+j);
                auto* vel=pos+4*n;
                if(pos[0]!=float(j) || pos[1]!=(moving?1.875f:2.f) || pos[2]!=float(b) ||
                   pos[3]!=float(b&1) || vel[0]!=0 || vel[1]!=(moving?-1.f:0.f) ||
                   vel[2]!=0 || vel[3]!=pos[3]) return false;
            }
            if(std::memcmp(x+4*(2*n+b),x+4*(4*b+1),16)) return false;
        }
        if(bits[k/32]!=1 || bits[k/32+1] || bits[k/32+2] || bits[k/32+3]) return false;
        std::puts("Volume motion: 65537 bodies, two dispatch rows, late rejection and retry passed");
        return true;
    }

    bool faults()
    {
        const Word n=l.vertices,geometry=12*l.bodies+4*n;
        const Word mapping=geometry+4*l.tets;
        const Word list=mapping+8*l.collision;
        auto* meta=static_cast<Word*>(input.mapped);
        auto* prior=static_cast<Word*>(state.mapped);
        auto* deltas=static_cast<Word*>(corrections.mapped);
        std::vector<Word> saved(prior,prior+l.stateBytes()/4);
        struct Edit { Word* at; Word value,code; };
        const Edit cases[]={
            {meta,0,1},{meta+4,32,1},{meta+geometry,meta[0],2},
            {meta+list+1,meta[list],4},{meta+list,0xffffffffu,4},
            {prior+4*n+2,0x7fc00000,8},{prior+3,0xbf800000,8},
            {meta+mapping,meta[1],64},{meta+mapping+4*l.collision,0x7f800000,64},
            {deltas+3,0xbf800000,32},{deltas+4*n+4*5,0x7fc00000,32}
        };
        for(const Edit& e:cases)
        {
            Word old=*e.at;
            *e.at=e.value;
            if(!runPass(e.code)) return false;
            *e.at=old;
            if(std::memcmp(saved.data(),prior,size_t(state.size))) return false;
        }
        return true;
    }

    bool compare(std::istream& stream,Word mode)
    {
        const Word n=l.vertices,m=l.collision,k=l.bodies;
        const Word width=4*(4*n+m);
        std::vector<Word> truth(width);
        const Word* values=static_cast<const Word*>(recorded.mapped);
        Word outliers=0,changed=0;
        float peak=0;
        auto check=[&](Word stage,Word index,Word actual,Word expected)
        {
            float error=std::fabs(decode(actual)-decode(expected));
            if(!std::isfinite(error) || error>1.e-5f)
            {
                if(outliers++<4) std::printf("Volume %u sample %u channel %u got %.9g expected %.9g\n",
                                              mode,stage,index,decode(actual),decode(expected));
            }
            if(error!=0) ++changed;
            if(error>peak) peak=error;
        };
        if(rows*4!=width*(time.positionIterations+4)) return false;
        for(Word i=0;i<time.positionIterations+4;++i)
        {
            if(!stream.read(reinterpret_cast<char*>(truth.data()),width*4)) return false;
            for(Word j=0;j<width;++j) check(i,j,values[i*width+j],truth[j]);
        }
        const auto* dst=static_cast<const Word*>(state.mapped);
        const auto* aux=static_cast<const Word*>(work.mapped);
        if(std::memcmp(dst,next.mapped,size_t(state.size)) ||
           std::memcmp(dst,values+4*rows-width,16ull*(2*n+m))) return false;
        std::vector<Word> expected(3*k),bits((k+31)/32);
        if(!stream.read(reinterpret_cast<char*>(expected.data()),12*k) ||
           !stream.read(reinterpret_cast<char*>(bits.data()),4*bits.size())) return false;
        Word awake=0,transitions=0;
        for(Word b=0;b<k;++b)
        {
            auto* info=dst+4*(2*n+m+b);
            check(100,2*b,info[0],expected[3*b]);
            check(100,2*b+1,info[1],expected[3*b+1]);
            if(info[2]!=expected[3*b+2] || info[3]!=((bits[b/32]>>(b%32))&1u)) return false;
            awake+=info[2];
            transitions+=info[3];
        }
        const auto* tags=aux+4*(1+2*n);
        for(Word i=0;i<n;++i) if(tags[4*i+2] || tags[4*i+3]) return false;
        const auto* lambda=tags+4*n;
        for(Word i=0;i<8*l.tets;++i) if(lambda[i]) return false;
        if(std::memcmp(lambda+8*l.tets,bits.data(),4*bits.size()) || !awake || awake>=k || !transitions) return false;
        std::printf("Volume motion %u: %u values, %u changed, max %.9g, %u outliers, %u awake, %u transitions\n",
                    mode,4*rows+2*k,changed,peak,outliers,awake,transitions);
        return !outliers;
    }

    bool run(std::istream& stream,Word mode)
    {
        Word params[8];
        if(!stream.read(reinterpret_cast<char*>(&l),sizeof(l)) ||
           !stream.read(reinterpret_cast<char*>(params),sizeof(params)) ||
           l.bodies!=160 || l.vertices!=11380 || l.tets!=10900 || l.collision!=5810 || l.jacobi!=3316 ||
           params[6]!=(mode?5u:0u) || params[7]!=Word(mode==2)) return false;
        time={decode(params[0]),decode(params[1]),decode(params[2]),decode(params[3]),decode(params[4]),
              decode(params[5]),params[6],params[7]!=0};
        const auto n=l.vertices;
        if(!input.create(pass.ctx,l.inputBytes(),true) || !state.create(pass.ctx,l.stateBytes(),true) ||
           !next.create(pass.ctx,l.stateBytes(),true) || !work.create(pass.ctx,l.workBytes(),true) ||
           !corrections.create(pass.ctx,32ull*n,true) ||
           !recorded.create(pass.ctx,16ull*(4*n+l.collision)*(time.positionIterations+4),true,false,true)) return false;
        std::memset(state.mapped,0,size_t(state.size));
        std::memset(work.mapped,0xff,size_t(work.size));
        if(!stream.read(static_cast<char*>(input.mapped),input.size) ||
           !stream.read(static_cast<char*>(state.mapped),32ull*n)) return false;
        auto* info=static_cast<Word*>(state.mapped)+4*(2*n+l.collision);
        for(Word i=0;i<l.bodies;++i)
            if(!stream.read(reinterpret_cast<char*>(info+4*i),4)) return false;
        if(!stream.read(static_cast<char*>(corrections.mapped),corrections.size)) return false;
        return (mode || faults()) && runPass(0) && compare(stream,mode);
    }
};
static bool volumeMotion(vk::Context& ctx,const std::string& path)
{
    std::ifstream stream(path.substr(0,path.find_last_of("/\\")+1)+"volume-motion-v1.ref",std::ios::binary);
    constexpr char signature[]="PhysX-4f5f4773/VolumeMotion/1";
    char id[sizeof(signature)];
    if(!stream.read(id,sizeof(id)) || std::memcmp(id,signature,sizeof(id))) return false;
    for(PxU32 mode=0;mode<3;++mode)
        if(!VolumeChecks(ctx).run(stream,mode)) { std::printf("Volume motion %u failed\n",mode); return false; }
    if(stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::puts("Volume motion: 480 bodies, 22 CUDA snapshots, 11 device faults and rollback passed");
    return VolumeChecks(ctx).wide();
}
