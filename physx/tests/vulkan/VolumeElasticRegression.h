// SPDX-License-Identifier: Apache-2.0
struct ElasticChecks : VolumeChecks
{
    static constexpr Word iterations=6;
    Word n,t,frameRows;
    vk::VolumeSchedule schedule;
    ElasticChecks(vk::Context& ctx,Word vertices,Word tets,vk::VolumeSchedule plan)
        :VolumeChecks(ctx),n(vertices),t(tets),frameRows(3*n+3*t),schedule(plan) {}

    bool allocateBuffers()
    {
        if(!input.create(pass.ctx,schedule.inputBytes(l),true) || !state.create(pass.ctx,schedule.stateBytes(l),true) ||
           !next.create(pass.ctx,state.size,true) || !work.create(pass.ctx,schedule.workBytes(l),true) ||
           !recorded.create(pass.ctx,16ull*iterations*frameRows,true,false,true)) return false;
        std::memset(input.mapped,0,size_t(input.size));
        std::memset(state.mapped,0,size_t(state.size));
        return true;
    }
    bool execute(Word error)
    {
        auto bad=schedule;
        bad.ends[1]=0;
        if(!pass.init() || !pass.begin()) return false;
        if(schedule.arity!=1)
        {
            auto invalid=schedule;
            invalid.arity=4;
            auto complete=schedule;
            complete.ends[7]=t/schedule.arity;
            auto copies=schedule;
            copies.copies=1;
            if(pass.prepare(pass.cmd,l,time,input,state,next,work,&invalid) ||
               pass.prepare(pass.cmd,l,time,input,state,next,work,&complete) ||
               pass.prepare(pass.cmd,l,time,input,state,next,work,&copies)) return false;
        }
        auto shortState=state;
        --shortState.size;
        if(pass.prepare(pass.cmd,l,time,input,state,next,work,&bad) ||
           pass.prepare(pass.cmd,l,time,input,shortState,next,work,&schedule) ||
           !pass.prepare(pass.cmd,l,time,input,state,next,work,&schedule) ||
           pass.finalize() || pass.solveElastic(true) || (time.positionIterations && pass.solveElastic())) return false;
        for(Word i=0;i<iterations;++i)
        {
            if(time.positionIterations && (!pass.step() || pass.step() || pass.solveElastic(true))) return false;
            if(error==512 && i+1==iterations)
            {
                vkCmdPipelineBarrier(pass.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0,0,nullptr,0,nullptr,0,nullptr);
                vkCmdFillBuffer(pass.cmd,next.handle,l.stateBytes()+16*(t-1),4,0x7f800000u);
            }
            if(!pass.solveElastic()) return false;
            VkDeviceSize at=16ull*i*frameRows;
            const VkBufferCopy a[]={{0,at,32*n},{l.stateBytes(),at+48*n,16*t}};
            const VkBufferCopy b[]={{16,at+32*n,16*n},{16*(1+3*n),at+48*n+16*t,32*t}};
            vkCmdCopyBuffer(pass.cmd,next.handle,recorded.handle,2,a);
            vkCmdCopyBuffer(pass.cmd,work.handle,recorded.handle,2,b);
        }
        if(!pass.finalize() || pass.solveElastic() || !pass.commit() || !pass.finish()) return false;
        Word status=*static_cast<Word*>(work.mapped);
        if(status!=error) std::printf("Elastic expected %u got %u\n",error,status);
        if(status!=error) return false;
        if(!error)
        {
            const auto* frame=static_cast<const Word*>(recorded.mapped)+4*(iterations-1)*frameRows;
            auto* committed=static_cast<const Word*>(state.mapped);
            if(std::memcmp(state.mapped,next.mapped,size_t(state.size)) ||
               std::memcmp(committed,frame,16*n) ||
               std::memcmp(committed+l.stateBytes()/4,frame+12*n,16*t)) return false;
        }
        return true;
    }
    bool compareElastic(std::istream& stream,Word mode)
    {
        std::vector<float> truth(12*n+6*t);
        Word failures=0;
        for(Word i=0;i<iterations;++i)
        {
            if(!stream.read(reinterpret_cast<char*>(truth.data()),4*truth.size())) return false;
            auto* gpu=static_cast<const float*>(recorded.mapped)+4*i*frameRows;
            float peak[5]={};
            Word worst[5]={},above[5]={};
            for(Word k=0;k<truth.size();++k)
            {
                Word d=k<12*n?k/(4*n):k<12*n+4*t?3:4;
                Word j=k;
                if(d==4) j=12*n+4*t+((k-12*n-4*t)/2)*8+k%2;
                float diff=std::fabs(gpu[j]-truth[k]);
                if(!std::isfinite(diff)) return false;
                if(diff>1.e-5f) { ++above[d]; ++failures; }
                if(diff>peak[d]) { peak[d]=diff; worst[d]=k; }
            }
            std::printf("Volume elastic arity %u %u.%u max x/v/dx/q/lambda %.9g %.9g %.9g %.9g %.9g\n",
                        schedule.arity,mode,i,peak[0],peak[1],peak[2],peak[3],peak[4]);
            for(Word d=0;d<5;++d) if(above[d]) std::printf("  Channel %u outliers %u worst index %u\n",d,above[d],worst[d]);
        }
        return failures==0;
    }
};
struct DirectChecks : ElasticChecks
{
    static constexpr Word copies=774;
    explicit DirectChecks(vk::Context& ctx):ElasticChecks(ctx,645,258,{copies,{129,258,258,258,258,258,258,258}}) {}

    bool load(std::istream& stream,Word mode)
    {
        Word header[5];
        auto read=[&](void* ptr,size_t bytes){ return !!stream.read(static_cast<char*>(ptr),bytes); };
        if(!read(header,sizeof(header)) || header[0]!=n || header[1]!=t || header[2]!=copies ||
           header[3]!=iterations || header[4]!=mode) return false;
        l={1,n,t,1,0};
        time={0,0,0,1.f/60,1,.5f,mode?iterations:0,false};
        if(!allocateBuffers()) return false;
        auto* data=static_cast<Word*>(input.mapped);
        auto* dst=static_cast<Word*>(state.mapped);
        Layout::Body body={n,t,1,0,0,0,PX_MAX_F32,1,0,0,0,0};
        std::memcpy(data,&body,sizeof(body));
        auto* tet=data+12+4*n;
        tet[4*t+4]=0x3f800000u;
        auto* seed=data+l.inputBytes()/4;
        seed[3]=0x3f800000u;
        std::vector<Word> restAndMaterial(16*t),pull(4*t),slots(4*t);
        if(!read(dst,32*n) || !read(dst+l.stateBytes()/4,16*t) || !read(tet,16*t) ||
           !read(restAndMaterial.data(),64*t) || !read(pull.data(),16*t) || !read(slots.data(),16*t) ||
           !read(seed+4+24*t,n*4)) return false;
        for(Word i=0;i<t;++i)
        {
            auto* item=seed+4+24*i;
            item[0]=i;
            for(Word k=0;k<4;++k)
            {
                if(pull[4*i+k]==0x7fffffffu) item[1]|=1u<<k;
                else if(pull[4*i+k]!=tet[4*i+k]) return false;
            }
            std::memcpy(item+4,slots.data()+4*i,16);
            std::memcpy(item+8,restAndMaterial.data()+16*i,64);
        }
        return true;
    }

    bool elasticFaults()
    {
        auto* data=static_cast<Word*>(input.mapped);
        auto* seed=data+l.inputBytes()/4;
        auto* items=seed+4;
        auto* counts=items+24*t;
        auto* original=static_cast<Word*>(state.mapped);
        auto* rotation=original+l.stateBytes()/4;
        std::vector<Word> saved(original,original+state.size/4);
        struct Edit { Word* at; Word value,code; };
        const Edit cases[]={
            {counts,0,128},{counts+n-1,copies-1,128},{items,t,128},{items+24,0,128},
            {items+1,1,128},{items+4,4*t+copies,128},{items+4,items[5],128},
            {items+24*130+1,0,128},{items+23,0x40000000,256},
            {items+21,0x3f800000,256},{items+8,0xbf800000,256},
            {seed+3,0,256},{rotation,0x7fc00000,256}
        };
        for(auto edit:cases)
        {
            Word prev=*edit.at;
            *edit.at=edit.value;
            if(!execute(edit.code)) return false;
            *edit.at=prev;
            if(std::memcmp(saved.data(),original,size_t(state.size))) return false;
        }
        // A legal prefix with both dependent partitions merged must fail
        // before any cross-thread read of the forwarded outputs.
        schedule.ends[0]=t;
        if(!execute(128)) return false;
        schedule.ends[0]=129;
        if(!execute(512)) return false;
        return !std::memcmp(saved.data(),original,size_t(state.size));
    }
};
static bool volumeElastic(vk::Context& ctx,const std::string& path)
{
    std::ifstream stream(path.substr(0,path.find_last_of("/\\")+1)+"volume-elastic-v1.ref",std::ios::binary);
    constexpr char signature[]="PhysX-4f5f4773/VolumeElastic/1";
    char id[sizeof(signature)];
    if(!stream.read(id,sizeof(id)) || std::memcmp(id,signature,sizeof(id))) return false;
    bool ok=true;
    for(PxU32 mode=0;mode<2;++mode)
    {
        DirectChecks test(ctx);
        if(!test.load(stream,mode) || (!mode && !test.elasticFaults()) || !test.execute(0)) return false;
        if(!test.compareElastic(stream,mode)) ok=false;
    }
    if(!ok || stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::puts("Volume elastic: 12 CUDA iterations, 111456 components, 15 GPU faults and retry passed");
    return true;
}
