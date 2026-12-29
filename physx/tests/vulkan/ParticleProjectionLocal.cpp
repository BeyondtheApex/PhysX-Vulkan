// SPDX-License-Identifier: Apache-2.0
// Replay the same projection inputs through both compiled stage zero
// pipelines. Check the uncommitted corrections, forces and first error.
#include "ParticleDensity.h"
#include "ParticleCompare.h"
#include <limits>

namespace {
using namespace particleCompare;
using Density=physx::vk::ParticleDensity;
static_assert(Density::useLocalProjection(32,8,true));
static_assert(Density::useLocalProjection(414,96,true));
static_assert(Density::useLocalProjection(1024,128,true));
static_assert(!Density::useLocalProjection(31,96,true));
static_assert(!Density::useLocalProjection(1025,96,true));
static_assert(!Density::useLocalProjection(414,7,true));
static_assert(!Density::useLocalProjection(414,129,true));
static_assert(!Density::useLocalProjection(414,96,false));
struct Push {
    U n,groups,materials,stride,limit,row,stage;
    float radius,invRadius,solid,invDensity,spiky1,spiky2,dt,coefficient,relaxation,invDt;
    U skipPosition,implicit;
    static VkDeviceSize bytes(U i){return i>=2?2*1024*1024:128*1024;}
    void dispatch(VkCommandBuffer cmd,VkPipelineLayout layout,U k)const {
        vkCmdPushConstants(cmd,layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(Push),this);
        vkCmdDispatch(cmd,k?n:(n+127)/128,1,1);
    }
};
static_assert(sizeof(Push)==76);
using Gpu=Compare<Push,true>;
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
        const U base=4+4*groups,tmp=base+8*n;
        const U total=tmp+8*n+2*span;
        Words w[4]={Words(17*n+8,guard),Words(1+n+groups+stride*materials,guard),Words(3*span+n+8,guard),Words(total+8,guard)};
        auto& state=w[0];auto& meta=w[1];auto& table=w[2];auto& fluid=w[3];
        auto word=[](float v){U b;std::memcpy(&b,&v,4);return b;};
        auto real=[](U v){float f;std::memcpy(&f,&v,4);return f;};
        constexpr U nan=0x7fc00100;
        meta[0]=live;fluid[0]=fluid[1]=fluid[2]=fluid[3]=0;
        const float radius=(kind==edge||problem)?1.f:(number%2?.0315f:1.f);
        const float dt=(flags&16)?1.f/240.f:1.f/60.f;
        Push push{n,groups,materials,stride,limit,128*((n+127)/128),0,
                  radius,1.f/radius,.39f*radius,.1f,4.77464829f,9.54929658f,dt,(flags&32)?-.8f:.93f,1.f,1.f/dt,0,(flags&2)?0u:1u};
        for(U i=0;i<groups;i++){
            meta[1+n+i]=i%materials;
            fluid[4+4*i]=word((flags&32)?0.f:.75f);
            fluid[4+4*i+1]=word((flags&4)?.03f:0.f);
            fluid[4+4*i+2]=word(.2f);fluid[4+4*i+3]=word(.8f);
        }
        for(U i=0;i<materials;i++){
            const U m=1+n+groups+i*stride;
            meta[m]=word(.1f);meta[m+2]=word(.18f);meta[m+4]=word(1.2f);
            meta[m+6]=word((flags&8)?.5f:0.f);meta[m+8]=word((flags&1)?.03f*float(i+1):0.f);
            meta[m+12]=word((flags&16)?.01f:2.f);meta[m+13]=word(.63f);meta[m+14]=word(.72f);
        }
        uint64_t entries=0;
        U largest=0;
        for(U i=0;i<live;i++){
            const auto& a=cloud[i];
            const float invMass=(problem || i%7)?.5f:0.f;
            state[4*i]=word(a.x.x*radius);state[4*i+1]=word(a.x.y*radius);state[4*i+2]=word(a.x.z*radius);state[4*i+3]=word(invMass);
            for(U v=0;v<3;v++){
                state[12*n+4*i+v]=word(noise()*radius*((flags&16)?1.2f:.05f));
                fluid[base+4*i+v]=word(noise());
            }
            state[12*n+4*i+3]=word(1.f);
            state[16*n+i]=a.phase;
            if(i && state[16*n+i-1]!=a.phase)fluid[3]=1;
            fluid[base+4*i+3]=word(1.f);
            fluid[base+6*n+i]=word(noise()*.12f);
            U count=0;
            for(U step=0;step<live && count<limit;step++){
                const U j=(step+13*i)%live;
                if(j==i)continue;
                if(kind!=edge && kind!=wrapped && d2(delta(a.x,cloud[j].x))>1.195f)continue;
                U slot=count*live+i;
                table[2*span+slot]=j;
                table[2*slot]=word(-.1f*std::abs(noise()));table[2*slot+1]=word(.08f*std::abs(noise()));
                ++count;
            }
            table[3*span+i]=count;largest=std::max(largest,count);entries+=count;
        }
        U expected=0;
        if(problem){
            check(kind==packed && n>=8 && live==n && limit>=4,"invalid problem setup");
            switch(problem) {
            case 1: fluid[0]=9;expected=9;break;
            case 2: meta[0]=n+1;expected=65536;break;
            case 3: meta[1+n]=materials;expected=131072;break;
            case 4: meta[1+n+groups+8]=nan;expected=1048576;break;
            case 5: state[16*n+1]|=groups;fluid[3]=1;expected=131072;break;
            case 6: state[3]=word(-.5f);expected=262144;break;
            case 7: table[3*span]=limit+1;expected=524288;break;
            case 8: table[2*span+3*live]=live;expected=2097152;break;
            case 9: table[2*span]=0;expected=2097152;break;
            case 10: table[0]=nan;expected=push.implicit?0:4194304;break;
            case 11: state[0]=word(std::numeric_limits<float>::max());expected=4194304;break;
            case 12: state[0]=nan;expected=262144|4194304;break;
            case 13: table[3*span+1]=limit+1;table[2*span]=0;expected=524288|2097152;break;
            case 14: fluid[base+6*n]=nan;expected=8388608;break;
            case 15: fluid[base]=nan;expected=(flags&1)?8388608:0;break;
            case 16: table[2*span+live]=live;table[4*live]=nan;expected=2097152;break;
            case 17:
                for(U i=1;i<live;i++)table[3*span+i]=0;
                table[2*span]=0;
                state[4*table[2*span+live]]=word(std::numeric_limits<float>::max());
                expected=2097152;break;
            case 18:
                for(U i=1;i<live;i++)table[3*span+i]=0;
                state[4*table[2*span]]=word(std::numeric_limits<float>::max());
                table[2*span+live]=0;expected=4194304;break;
            }
        }
        gpu.compare(push,w);
        Words baseline(fluid.size()),candidate(fluid.size());
        std::memcpy(baseline.data(),gpu.ptr[3],4*fluid.size());
        std::memcpy(candidate.data(),gpu.ptr[4],4*fluid.size());
        for(U i=0;i<3;i++)
            check(!std::memcmp(gpu.ptr[i],w[i].data(),w[i].size()*4),"input damaged");
        check(!std::memcmp(gpu.ptr[5],table.data(),table.size()*4),"tiled input damaged");
        // The correction scratch contains the first row to publish in
        // its fourth component. Check that suffix independently of the
        // shaders, especially inherited impulses after a solid contact.
        if(!problem)for(U i=0;i<live;i++){
            const U count=table[3*span+i];
            U first=count;
            auto point=[&](U j){return Position{real(state[4*j]),real(state[4*j+1]),real(state[4*j+2])};};
            for(U k=0;k<count;k++){
                const U slot=k*live+i,j=table[2*span+slot];
                const bool pair=(state[16*n+i]&state[16*n+j]&0x400000u)!=0;
                const bool activePair=real(state[4*i+3])!=0 && d2(delta(point(i),point(j)))>=1.e-10f;
                if(activePair && !pair)first=std::min(first,k);
                for(U c=0;c<2;c++){
                    const U offset=tmp+8*n+2*slot+c;
                    if(k<first)check(baseline[offset]==guard,"unexpected staged impulse");
                    else if(pair || !activePair){
                        const U value=pair && push.implicit?0:table[2*slot+c];
                        check(baseline[offset]==value,"changed inherited impulse");
                    }
                    else check(std::isfinite(real(baseline[offset])) && baseline[offset]!=guard,"missing impulse");
                }
            }
            check(baseline[tmp+4*n+4*i+3]==first,"force suffix mismatch");
        }
        U changed=0,significant=0;
        double peak=0;
        for(U i=0;i<U(fluid.size());i++){
            U a=baseline[i],b=candidate[i];
            if(i>=total)check(a==guard && b==guard,"out of bounds");
            if(i<tmp && i!=2)check(a==fluid[i] && b==fluid[i],"published before validation");
            const bool marker=i>=tmp+4*n && i<tmp+8*n && (i-tmp)%4==3;
            if(a==b)continue;
            ++changed;
            double x=real(a),y=real(b);
            double err=std::abs(x-y)/std::max({1.,std::abs(x),std::abs(y)});
            peak=std::max(peak,err);
            if(i<tmp || marker || a==guard || b==guard || !std::isfinite(x) || !std::isfinite(y) || err>1.e-6){
                if(significant++<3)std::printf("different case=%u n=%u kind=%s word=%u base=%#x new=%#x\n",number,n,kinds[kind],i,a,b);
            }
        }
        if(expected!=baseline[2])std::printf("bad baseline status case=%u mode=%u got=%u need=%u\n",number,problem,baseline[2],expected);
        std::fprintf(csv,"%u,%s,%u,%u,%u,%u,%u,%llu,%u,%u,%u,%u,%u,%.9g,%u\n",number,kinds[kind],
            n,live,limit,flags,problem,entries,largest,baseline[2],total,changed,significant,peak,U(Density::useLocalProjection(n,limit,push.implicit!=0)));
        std::fflush(csv);
        check(expected==baseline[2],"baseline status mismatch");
        check(significant==0,"candidate mismatch");
        // Private PGS stage 9 writes impulses directly into the contact
        // table. Give both shaders pristine tables and check the staged
        // reference as well as untouched indices, counts and guard words.
        if(!problem && Density::useLocalProjection(n,limit,push.implicit!=0)){
            push.stage=9;
            gpu.compare(push,w);
            check(!gpu.ptr[3][2] && !gpu.ptr[4][2],"private projection failure");
            for(U i=0;i<U(table.size());i++){
                const U staged=i<2*span?baseline[tmp+8*n+i]:guard;
                const U want=staged==guard?table[i]:staged;
                check(gpu.ptr[2][i]==want && gpu.ptr[5][i]==want,"private impulse mismatch");
            }
            for(U i=0;i<U(fluid.size());i++){
                const U a=gpu.ptr[3][i],b=gpu.ptr[4][i];
                if(i<tmp || i>=tmp+4*live)
                    check(a==fluid[i] && b==fluid[i],"private scratch overrun");
                else if(a!=b){
                    const double x=real(a),y=real(b);
                    check(std::isfinite(x) && std::isfinite(y) &&
                          std::abs(x-y)<=1.e-6*std::max({1.,std::abs(x),std::abs(y)}),"private correction mismatch");
                }
            }
        }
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
            for(U k=0;k<countKinds;k++)for(U flags:{0u,1u,2u,4u,8u,13u,15u,16u,29u,61u})
                run(Kind(k),n,limits[(n+k+flags*3)%16],flags,0);
        }
        for(U problem=1;problem<=18;problem++)for(U flags:{0u,1u,2u,13u,29u,61u})
            run(packed,129,96,flags,problem);
    }catch(const std::exception& e){
        std::fprintf(stderr,"case=%u %s\n",id,e.what());
        std::fclose(csv);
        return 2;
    }
    if(std::fclose(csv) || errors.failed)return 2;
    std::printf("PASS projection cases=%u\n",id);
    return 0;
}
