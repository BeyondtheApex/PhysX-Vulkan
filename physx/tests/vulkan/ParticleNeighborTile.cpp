// SPDX-License-Identifier: Apache-2.0
// CPU comparison for both Vulkan neighbor shaders. No reference capture or
// CUDA installation is needed. The SDK test script passes both build paths.
#include "ParticlePredict.h"
#include "ParticleCompare.h"

namespace {
using namespace particleCompare;
using Predict=physx::vk::ParticlePredict;
static_assert(Predict::useTiledNeighbors(1,8));
static_assert(Predict::useTiledNeighbors(414,96));
static_assert(Predict::useTiledNeighbors(1024,8));
static_assert(!Predict::useTiledNeighbors(1025,96));
static_assert(!Predict::useTiledNeighbors(1024,7));
static_assert(!Predict::useTiledNeighbors(8192,1));
struct Push {
    U capacity,width,x,y,z,limit,rest;
    float cell,solid;
    U implicit;
    static VkDeviceSize bytes(U i){return i==0?1024*1024:i==1?32768:i==2?256:3*1024*1024;}
    void dispatch(VkCommandBuffer cmd,VkPipelineLayout layout,U k)const {
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),this);
        vkCmdDispatch(cmd,k?capacity:(capacity+127)/128,1,1);
    }
};
static_assert(sizeof(Push)==40);
using Gpu=Compare<Push>;
struct Position {float x,y,z;};
Position delta(Position a,Position b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
float d2(Position v){
    const float yy=v.y*v.y;
    return std::fma(v.z,v.z,std::fma(v.x,v.x,yy));
}
struct Particle {
    Position x,r;
    U grid,phase,idx;
};
enum Kind:U { cup,spread,packed,dry,restMask,nonPower,edge,mixed,bad,active,wrapped,countKinds };
constexpr const char* kinds[]{"cup","spread","packed","dry","restMask","nonPower","edge","mixed","bad","active","wrapped"};
struct Fixture {
    U number,n,limit;
    Kind kind;
    bool impl;
    Fixture(U number,U n,U limit,Kind kind,bool imp):number(number),n(n),limit(limit),kind(kind),impl(imp){}
    void run(Gpu& gpu,FILE* csv,FILE* indices)const {
        const bool rest=(kind==restMask || kind==mixed || kind==edge);
        const bool masked=(kind==nonPower||kind==wrapped);
        const U live=kind==active?number%(n+1):(kind==mixed?U(n*7/8):n);
        Push p{n,128*((n+127)/128),masked?5u:32u,masked?3u:32u,masked?6u:32u,limit,
               rest?17u:~0u,1.f,.2f,U(impl)};
        if(kind==wrapped)p.x=p.y=p.z=1;
        const U cells=p.x*p.y*p.z;
        const auto coord=[](float v){return U(int(std::floor(v)));};
        const auto key=[&](Position v,U slot){
            U x=(coord(v.x)+slot%3-1)&(p.x-1);
            U y=(coord(v.y)+(slot/3)%3-1)&(p.y-1);
            U z=(coord(v.z)+slot/9-1)&(p.z-1);
            return (z*p.y+y)*p.x+x;
        };
        constexpr float axis[]={0.f,1.f,-1.f,.99999994f,-.99999994f,1.00000012f,-1.00000012f,
                                .402f,-.402f,.40199998f,.40200004f,-0.f};
        std::vector<Particle> cloud;
        std::mt19937 rng(69+n+31*number);
        auto noise=[&](){return (float(int(rng()%8192u)-4096))/4096.f;};
        for(U i=0;i<live;i++){
            Position v{},r{};
            U phase=0x500000u;
            switch(kind){
            case spread: v={noise()*41,noise()*41,noise()*41};break;
            case packed: case dry:
                v={.45f+.05f*noise(),.45f+.05f*noise(),.45f+.05f*noise()};
                if(kind==dry)phase=3;
                break;
            case edge:
                v={axis[i%12],(i/12)%2?.5f:0.f,0.f};phase=(i%3?0x700000u:0x500001u);break;
            case cup: {
                // Six layers with spacing/neighbor radius close to the interactive vessel.
                U pitch=U(std::ceil(std::cbrt(double(n))));
                v={.42857f*float(i%pitch)-1.73f,.42857f*float((i/pitch)%pitch)+2.f,
                   .42857f*float(i/(pitch*pitch))-.7f};break;
            }
            default:
                v={noise()*2.f,noise()*2.f,noise()*2.f};
                phase=(i%4u)|((i%5u)?0x100000u:0u)|((i%7u)?0x400000u:0u);
                if(rest && (i%3u))phase|=0x200000u;
            }
            if(kind==edge)r={axis[(i/2)%12],0.f,0.f};
            else if(rest) r={.31f*noise(),.25f*noise(),.13f*noise()};
            cloud.push_back({v,r,key(v,13),phase,i});
        }
        std::stable_sort(cloud.begin(),cloud.end(),[](const Particle&a,const Particle&b){return a.grid<b.grid;});
        Words w[4]={Words(20*n+2*cells+4,guard),Words(rest?17+4*n:17,guard),Words(4,0),Words(3*n*limit+n+8,guard)};
        auto& grid=w[0];auto& meta=w[1];auto& work=w[2];
        std::fill_n(grid.begin()+20*n,cells,~0u);
        meta[0]=live;work[0]=(kind==bad)?128u:0;
        for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            std::memcpy(&grid[4*i],&a.x,12);
            grid[16*n+i]=a.phase;grid[19*n+i]=a.idx;
            if(rest)std::memcpy(&meta[p.rest+4*a.idx],&a.r,12);
            grid[20*n+a.grid]=std::min(grid[20*n+a.grid],i);
            grid[20*n+cells+a.grid]=i+1;
        }
        gpu.compare(p,w);
        Words expected=w[3];
        uint64_t scanned=0,entries=0;
        U full=0,maxCount=0;
        const float f2=(2.01f*2.01f)*p.solid*p.solid;
        if(!work[0])for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            U count=0;
            for(U slot=0;slot<27 && count<limit;slot++){
                U hash=key(a.x,slot);
                U start=grid[20*n+hash];
                if(start==~0u) continue;
                U end=grid[20*n+cells+hash];
                for(U j=start;j<end && count<limit;j++){
                    ++scanned;
                    if(i==j)continue;
                    const auto& b=cloud[j];
                    bool same=((a.phase^b.phase)&0xfffffu)==0;
                    if(!(a.phase&0x100000u) && same)continue;
                    if(d2(delta(a.x,b.x))>1.f)continue;
                    if(same && (a.phase&0x200000u) && d2(delta(b.r,a.r))<=f2) continue;
                    U dst=count*live+i;
                    if(!impl || !(a.phase&b.phase&0x400000u)) expected[2*dst]=expected[2*dst+1]=0;
                    expected[2*n*limit+dst]=j;
                    ++count;
                }
            }
            maxCount=std::max(maxCount,count);
            entries+=count;
            if(count==limit)++full;
            expected[3*n*limit+i]=count;
        }
        U diff=0,oracle=0;
        Words baseline(expected.size()),candidate(expected.size());
        std::memcpy(baseline.data(),gpu.ptr[3],4*expected.size());
        std::memcpy(candidate.data(),gpu.ptr[4],4*expected.size());
        for(U i=0;i<U(expected.size());i++){
            const U a=baseline[i],b=candidate[i];
            if(a!=b && diff++<3)std::printf("different case=%u n=%u kind=%s word=%u base=%#x new=%#x\n",number,n,kinds[kind],i,a,b);
            if(a!=expected[i] && oracle++<3)std::printf("oracle case=%u n=%u kind=%s word=%u base=%#x cpu=%#x\n",number,n,kinds[kind],i,a,expected[i]);
        }
        for(U i=0;i<3;i++){
            Words local(w[i].size());
            std::memcpy(local.data(),gpu.ptr[i],w[i].size()*4);
            check(local==w[i],"input damaged");
        }
        std::fprintf(csv,"%u,%s,%u,%u,%u,%u,%llu,%llu,%u,%u,%zu,%u,%u,%u\n",number,kinds[kind],n,
            live,limit,U(impl),scanned,entries,full,maxCount,expected.size(),diff,oracle,U(Predict::useTiledNeighbors(n,limit)));
        check(!std::fflush(csv),"write summary");
        // A frame header followed by all counts and their active indices
        // in sorted column order. Ignore inactive rows. Compare guard values
        // and both impulse words separately above, including unused entries.
        const U header[5]={number,n,live,limit,work[0]};
        check(std::fwrite(header,4,5,indices)==5,"write header");
        if(!work[0])for(U i=0;i<live;i++){
            const U count=candidate[3*n*limit+i];
            check(count<=limit && std::fwrite(&count,4,1,indices)==1,"write count");
            for(U k=0;k<count;k++)
                check(std::fwrite(&candidate[2*n*limit+k*live+i],4,1,indices)==1,"write index");
        }
        check(diff==0,"candidate differs");
        check(oracle==0,"reference differs from CPU");
    }
};
} // namespace

int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,5))return 1;
    FILE* csv=nullptr;
    FILE* indices=nullptr;
    if(fopen_s(&csv,argv[3],"wx"))return 1;
    if(fopen_s(&indices,argv[4],"wbx")){std::fclose(csv);return 1;}
    U index=0;
    try {
        Gpu gpu;
        gpu.init(argv[1],argv[2]);
        std::fputs("case,kind,n,live,limit,implicit,scanned,entries,full,max_count,words,diff,oracle,tiled_path\n",csv);
        auto test=[&](Kind kind,U n,U limit,bool implicit){
            Fixture(index++,n,limit,kind,implicit).run(gpu,csv,indices);
            check(!errors.failed,"reported SDK error");
        };
        // Test both actual binaries even across the selection boundary.
        // Pairs with mutated live counts keep the same backing allocation.
        constexpr U sizes[]={1,2,17,31,32,33,63,64,97,127,128,129,207,414,511,512,513,1023,1024,1025};
        constexpr U limits[]={1,2,7,8,31,32,33,64,96,127,128,129,161};
        for(U i=0;i<countKinds;i++)for(U n:sizes)for(U k=0;k<2;k++)
            test(Kind(i),n,limits[(i+n+5*k)%13],k!=0);
        for(U n:{1023u,1024u,1025u})for(U l:{7u,8u,96u}){
            test(cup,n,l,true);
            test(packed,n,l,false);
        }
        for(U l:{31u,32u,33u,127u,128u,129u})test(edge,257,l,true);
    }catch(const std::exception& e){
        std::fprintf(stderr,"case=%u %s\n",index,e.what());
        std::fclose(csv);std::fclose(indices);
        return 2;
    }
    const int a=std::fclose(csv),b=std::fclose(indices);
    if(a || b || errors.failed)return 2;
    std::printf("PASS neighbor cases=%u\n",index);
    return 0;
}
