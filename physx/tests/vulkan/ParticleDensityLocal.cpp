// SPDX-License-Identifier: Apache-2.0
// Compare the compiled single-invocation and workgroup density pipelines.
// Exercise stable and transient output banks, mixed phases and error paths.
#include "ParticleDensity.h"
#include "ParticleCompare.h"
#include <limits>

namespace {
using namespace particleCompare;
using Density=physx::vk::ParticleDensity;
static_assert(Density::useLocalDensity(32,8));
static_assert(Density::useLocalDensity(414,96));
static_assert(Density::useLocalDensity(1024,128));
static_assert(!Density::useLocalDensity(31,96));
static_assert(!Density::useLocalDensity(1025,96));
static_assert(!Density::useLocalDensity(414,7));
static_assert(!Density::useLocalDensity(414,129));
struct Push {
    U n,groups,materials,stride,limit,flags,row,stage;
    float radius,invRadius,restOffset,restDensity,invRestDensity,surfaceScale;
    float spiky1,spiky2,lambdaScale,boundary;
    static VkDeviceSize bytes(U i){return i==2?2*1024*1024:128*1024;}
    void dispatch(VkCommandBuffer cmd,VkPipelineLayout layout,U k)const {
        VkMemoryBarrier bar{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        bar.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT;
        bar.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT;
        Push args=*this;
        for(args.stage=0;args.stage<3;args.stage++){
            if(args.stage)
                vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&bar,0,0,0,0);
            const U lanes=k?32:128;
            const U count=args.stage==0 || (args.stage==2 && (flags&8))?groups:(args.stage==1?n:std::max(n,groups));
            const U blocks=k && args.stage==1 ? count : (count+lanes-1)/lanes;
            args.row=blocks*lanes;
            vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(args),&args);
            vkCmdDispatch(cmd,blocks,1,1);
        }
    }
};
static_assert(sizeof(Push)==72);
using Gpu=Compare<Push>;
struct Position {float x,y,z;};
Position delta(Position a,Position b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
float d2(Position v){
    const float yy=v.y*v.y;
    return std::fma(v.z,v.z,std::fma(v.x,v.x,yy));
}
struct Particle {
    Position x;
    U grid,phase;
};
enum Kind:U { cup,spread,packed,dry,restMask,nonPower,edge,mixed,coincident,active,wrapped,countKinds };
constexpr const char* kinds[]{"cup","spread","packed","dry","restMask","nonPower","edge","mixed","coincident","active","wrapped"};
struct Fixture {
    U number,n,limit,flags,problem;
    Kind kind;
    void run(Gpu& gpu,FILE* csv)const {
        const bool masked=(kind==nonPower||kind==wrapped);
        const U live=kind==active?number%(n+1):(kind==mixed?U(n*7/8):n);
        struct GridSize {U x,y,z;};
        GridSize p=masked?GridSize{5,3,6}:GridSize{32,32,32};
        if(kind==wrapped)p.x=p.y=p.z=1;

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
            Position v{};
            U phase=0x500000u;
            switch(kind){
            case coincident: v={float(i%3)*.25f,0.f,0.f};break;
            case spread: v={noise()*41,noise()*41,noise()*41};break;
            case packed: case dry:
                v={.45f+.05f*noise(),.45f+.05f*noise(),.45f+.05f*noise()};
                if(kind==dry)phase=3;
                break;
            case edge:
                v={axis[i%12],(i/12)%2?.5f:0.f,0.f};phase=(i%3?0x700000u:0x500001u);break;
            case cup: {
                // Match the approximate spacing/radius ratio in the vessel.
                U pitch=U(std::ceil(std::cbrt(double(n))));
                v={.42857f*float(i%pitch)-1.73f,.42857f*float((i/pitch)%pitch)+2.f,
                   .42857f*float(i/(pitch*pitch))-.7f};break;
            }
            default:
                v={noise()*2.f,noise()*2.f,noise()*2.f};
                phase=(i%4u)|((i%5u)?0x100000u:0u)|((i%7u)?0x400000u:0u);
                if(kind==restMask && (i%3u))phase|=0x200000u;
            }
            cloud.push_back({v,key(v,13),phase});
        }
        std::stable_sort(cloud.begin(),cloud.end(),[](const Particle&a,const Particle&b){return a.grid<b.grid;});
        constexpr U groups=4,materials=3,stride=16;
        const U span=n*limit;
        const U base=4+4*groups;
        const U total=4+8*groups+15*n;
        Words w[4]={Words(17*n+8,guard),Words(1+n+groups+stride*materials,guard),Words(3*span+n+8,guard),Words(total+8,guard)};
        auto& grid=w[0];auto& meta=w[1];auto& table=w[2];auto& fluid=w[3];
        auto word=[](float v){U b;std::memcpy(&b,&v,4);return b;};
        auto real=[](U v){float f;std::memcpy(&f,&v,4);return f;};
        constexpr U inf=0x7f800000,nan=0x7fc00100;
        meta[0]=live;fluid[0]=fluid[1]=fluid[2]=fluid[3]=0;
        for(U i=0;i<groups;i++)meta[1+n+i]=i%materials;
        for(U i=0;i<materials;i++){
            const U offset=1+n+groups+i*stride;
            meta[offset+8]=word((number%4==0 && !problem)?0.f:.2f*float(i+1));
            meta[offset+9]=word(.03f*float(i+1));
        }
        const float radius=(kind==edge||problem)?1.f:(number%2?.0315f:1.f);
        Push push{n,groups,materials,stride,limit,flags,128*((n+127)/128),0,radius,1.f/radius,.3f*radius,10.f,.1f,1.4f,
                  4.77464829f,9.54929658f,.00013f,(number%3&&!problem)?0.f:1.f};
        uint64_t entries=0;
        U largest=0;
        for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            const float invMass=(problem || i%7)?1.f:0.f;
            grid[4*i]=word(a.x.x*radius);grid[4*i+1]=word(a.x.y*radius);grid[4*i+2]=word(a.x.z*radius);grid[4*i+3]=word(invMass);
            grid[4*(n+i)]=word(noise());grid[4*(n+i)+1]=word(noise());grid[4*(n+i)+2]=word(noise());grid[4*(n+i)+3]=word(0.f);
            grid[16*n+i]=a.phase;
            fluid[base+7*n+i]=word(.1f*(1.f+noise()));
            U count=0;
            for(U step=0;step<live && count<limit;step++){
                const U j=(step+13*i)%live;
                if(j==i)continue;
                if(kind!=edge && kind!=wrapped && d2(delta(a.x,cloud[j].x))>1.195f)continue;
                table[2*span+count*live+i]=j;
                ++count;
            }
            table[3*span+i]=count;largest=std::max(largest,count);entries+=count;
        }
        U expected=0;
        if(problem){
            check(kind==packed && n>=8 && live==n && limit>=4,"invalid problem setup");
            switch(problem) {
            case 1: fluid[1]=9;expected=9;break;
            case 2: meta[0]=n+1;expected=65536;break;
            case 3: meta[1+n]=materials;expected=512;break;
            case 4: meta[1+n+groups+8]=nan;expected=1024;break;
            case 5: grid[16*n+1]|=groups;expected=2048;break;
            case 6: fluid[base+7*n]=inf;expected=4096;break;
            case 7: table[3*span]=limit+1;expected=8192;break;
            case 8: table[2*span+3*live]=live;expected=16384;break;
            case 9: table[2*span]=0;expected=16384;break;
            case 10: grid[4*n]=nan;push.flags|=1;expected=32768;break;
            case 11: push.spiky1=std::numeric_limits<float>::max();expected=32768;break;
            case 12: grid[0]=nan;expected=32768;break;
            case 13: grid[16*n+2]|=groups;table[3*span+1]=limit+1;table[2*span]=0;expected=2048|8192|16384;break;
            case 14: fluid[0]=2;expected=2;break;
            case 15:
                // A finite, positive surface tension whose normalized scale
                // rounds to zero. The following projection still reads xyz.
                push.restDensity=2062482.375f;
                push.invRestDensity=1.f/push.restDensity;
                push.surfaceScale=1368704128.f;
                meta[1+n+groups+8]=word(1.e-31f);
                for(U i=0;i<live;i++)for(U j=0;j<3;j++)fluid[base+4*i+j]=nan;
                break;
            }
        }
        gpu.compare(push,w);
        Words baseline(fluid.size()),candidate(fluid.size());
        std::memcpy(baseline.data(),gpu.ptr[3],4*fluid.size());
        std::memcpy(candidate.data(),gpu.ptr[4],4*fluid.size());
        for(U i=0;i<3;i++){
            Words local(w[i].size());
            std::memcpy(local.data(),gpu.ptr[i],w[i].size()*4);
            check(local==w[i],"input damaged");
        }
        if(problem==15){
            check(real(baseline[4])==0.f && real(candidate[4])==0.f,"scale did not round to zero");
            for(U i=0;i<live;i++)for(U j=0;j<3;j++){
                const U at=base+4*i+j;
                check(real(baseline[at])==0.f && real(candidate[at])==0.f,"stale fluid normal");
            }
        }
        U changed=0,significant=0;
        double peak=0;
        for(U i=0;i<U(fluid.size());i++){
            U a=baseline[i],b=candidate[i];
            if(i>=total)check(a==guard && b==guard,"out of bounds");
            if((push.flags&8)==0 && expected && 4<=i && i<base+7*n)
                check(a==guard && b==guard,"partial density publication");
            if(a==b)continue;
            ++changed;
            double x=real(a),y=real(b);
            double err=std::abs(x-y)/std::max({1.,std::abs(x),std::abs(y)});
            peak=std::max(peak,err);
            if(i<4 || a==guard || b==guard || !std::isfinite(x) || !std::isfinite(y) || err>1.e-6){
                if(significant++<3)std::printf("different case=%u n=%u kind=%s word=%u base=%#x new=%#x\n",number,n,kinds[kind],i,a,b);
            }
        }
        if(expected!=baseline[0])std::printf("bad baseline status case=%u mode=%u got=%u need=%u\n",number,problem,baseline[0],expected);
        std::fprintf(csv,"%u,%s,%u,%u,%u,%u,%u,%llu,%u,%u,%u,%u,%u,%.9g,%u\n",number,kinds[kind],
            n,live,limit,push.flags,problem,entries,largest,baseline[0],total,changed,significant,peak,U(Density::useLocalDensity(n,limit)));
        std::fflush(csv);
        check(expected==baseline[0],"baseline status mismatch");
        check(significant==0,"candidate mismatch");
    }
};

}
int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,4))return 1;
    FILE* csv=nullptr;
    if(fopen_s(&csv,argv[3],"wx"))return 1;
    U id=0;
    try {
        Gpu gpu;
        gpu.init(argv[1],argv[2]);
        std::fputs("case,kind,n,live,limit,flags,problem,entries,max_count,status,words,changed,bad,relative,local_path\n",csv);
        auto run=[&](Kind kind,U n,U limit,U flags,U problem){
            Fixture{id++,n,limit,flags,problem,kind}.run(gpu,csv);
            check(!errors.failed,"reported SDK error");
        };
        constexpr U limits[]={1,4,7,8,16,31,32,33,62,64,65,95,96,97,127,128};
        for(U n:{1u,2u,7u,8u,16u,31u,32u,33u,63u,64u,65u,96u,127u,128u,129u,256u,414u,511u,512u,1023u,1024u,1025u}){
            for(U k=0;k<countKinds;k++)for(U flags:{0u,1u,2u,4u,5u,6u,8u,9u,12u,13u})
                run(Kind(k),n,limits[(n+k+flags*3)%16],flags,0);
        }
        for(U problem=1;problem<=14;problem++)for(U flags:{0u,4u,5u,8u,12u,13u})
            run(packed,129,96,flags,problem);
        for(U flags:{4u,12u}) run(packed,129,96,flags,15u);
    }catch(const std::exception& e){
        std::fprintf(stderr,"case=%u %s\n",id,e.what());
        std::fclose(csv);
        return 2;
    }
    if(std::fclose(csv) || errors.failed)return 2;
    std::printf("PASS density cases=%u\n",id);
    return 0;
}
