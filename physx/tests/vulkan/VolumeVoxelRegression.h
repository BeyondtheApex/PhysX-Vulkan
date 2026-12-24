// SPDX-License-Identifier: Apache-2.0
struct VoxelChecks : ElasticChecks
{
    static constexpr Word strips=129,cells=3*strips;
    VoxelChecks(vk::Context& ctx,Word arity):ElasticChecks(ctx,strips*16,cells*arity,
        {0,{strips,strips,strips,strips,strips,strips,strips,strips},arity}) {}

    bool load(std::istream& stream,Word mode)
    {
        Word header[5];
        const Word arity=schedule.arity;
        auto read=[&](void* ptr,size_t bytes){ return !!stream.read(static_cast<char*>(ptr),bytes); };
        if(!read(header,sizeof(header)) || header[0]!=n || header[1]!=t || header[2]!=arity ||
           header[3]!=iterations || header[4]!=mode) return false;
        l={1,n,t,1,12*strips};
        time={0,0,0,1.f/128,1,.5f,mode?iterations:0,false};
        if(!allocateBuffers()) return false;
        auto* data=static_cast<Word*>(input.mapped);
        Layout::Body body={n,t,1,l.jacobi,0,0,PX_MAX_F32,.5f,0,0,0,0};
        std::memcpy(data,&body,sizeof(body));
        auto* tet=data+12+4*n;
        tet[4*t+4]=0x3f800000u;
        auto* seed=data+l.inputBytes()/4;
        seed[3]=0x3f800000u;
        std::vector<Word> pull(8*cells),params(4*cells),columns(12*t);
        if(!read(state.mapped,32*n) || !read(tet,16*t) || !read(pull.data(),32*cells) ||
           !read(params.data(),16*cells) || !read(columns.data(),48*t) || !read(tet+4*t+8,4*l.jacobi)) return false;
        for(Word i=0;i<cells;++i)
        {
            auto* item=seed+4+(16+12*arity)*i;
            item[0]=arity*i;
            item[1]=pull[4*i]>>31;
            std::memcpy(item+4,pull.data()+4*i,16);
            item[4]&=0x7fffffffu;
            std::memcpy(item+8,pull.data()+4*(i+cells),16);
            std::memcpy(item+12,params.data()+4*i,16);
            std::memcpy(item+16,columns.data()+12*arity*i,48*arity);
        }
        return true;
    }

    bool faults()
    {
        auto* data=static_cast<Word*>(input.mapped);
        auto* item=data+l.inputBytes()/4+4;
        auto* jacobi=data+12+4*n+4*t+8;
        auto* original=static_cast<Word*>(state.mapped);
        std::vector<Word> saved(original,original+state.size/4);
        struct Edit { Word* at; Word value,code; };
        const Edit cases[]={
            {item,t,128},{item,t-1,128},{item+1,1,128},{item+4,n,128},{item+5,item[4],128},
            {item+16+12*schedule.arity,0,128},{item+12,0x7fc00000u,256},{item+13,0x3f800000u,256},
            {item+15,0x40000000u,256},{item+16,0x7f800000u,256},{data+7,0x3f800000u,128},
            {jacobi,0,128},{jacobi,jacobi[1],4}
        };
        for(auto edit:cases)
        {
            Word prev=*edit.at;
            *edit.at=edit.value;
            if(!execute(edit.code)) return false;
            *edit.at=prev;
            if(std::memcmp(saved.data(),original,size_t(state.size))) return false;
        }
        for(auto& end:schedule.ends) end=strips+1;
        if(!execute(128)) return false;
        for(auto& end:schedule.ends) end=strips;
        return execute(512) && !std::memcmp(saved.data(),original,size_t(state.size));
    }
};
static bool volumeVoxel(vk::Context& ctx,const std::string& path)
{
    std::ifstream stream(path.substr(0,path.find_last_of("/\\")+1)+"volume-voxel-v1.ref",std::ios::binary);
    constexpr char signature[]="PhysX-4f5f4773/VolumeVoxel/1";
    char id[sizeof(signature)];
    if(!stream.read(id,sizeof(id)) || std::memcmp(id,signature,sizeof(id))) return false;
    bool ok=true;
    for(PxU32 arity:{5u,6u})
    for(PxU32 mode=0;mode<2;++mode)
    {
        VoxelChecks test(ctx,arity);
        if(!test.load(stream,mode) || (!mode && !test.faults()) || !test.execute(0)) return false;
        if(!test.compareElastic(stream,mode)) ok=false;
    }
    if(!ok || stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::puts("Volume voxel: 24 CUDA iterations, 900936 components, 30 GPU faults and retry passed");
    return true;
}
