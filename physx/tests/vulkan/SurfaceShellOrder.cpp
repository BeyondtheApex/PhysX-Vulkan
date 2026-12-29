// SPDX-License-Identifier: Apache-2.0
#include "PxPhysicsAPI.h"
#include "SurfaceShell.h"
#include "RegressionDevice.h"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace physx;
// Compare the generic SDK dispatch sequence with the per-plan path.
// No CUDA reference files or external scene assets are required.
namespace {
using U=PxU32;
struct Buffers {
    vk::Context& ctx;
    vk::Buffer state,work,status,readback;
    explicit Buffers(vk::Context& c):ctx(c){}
    ~Buffers(){for(auto* b:{&state,&work,&status,&readback})b->destroy(ctx.device);}
};
U bits(float x){U v;std::memcpy(&v,&x,4);return v;}
#define TEST(cond) do{if(!(cond)){std::fprintf(stderr,"failure at %d: %s\n",__LINE__,#cond);return false;}}while(0)
bool run(vk::Context& ctx,U width,U levels,U vertices,U flags,U pinned,bool candidate,std::vector<float>& result)
{
    const U pairs=width*levels,copies=4*width,base=4*pairs;
    std::vector<U> shape(28*pairs+vertices),ends(levels);
    // Valid nontrivial forward chains. Each partition permutes and
    // reverses the previous one, including across hardware subgroups.
    for(U k=0;k<levels;k++){
        ends[k]=width*(k+1);
        for(U j=0;j<width;j++){
            U i=k*width+j;
            for(U a=0;a<4;a++){
                shape[4*i+a]=a;
                const U to=(width-j+17*k+11*a+3)%width;
                shape[base+4*i+a]=k+1<levels?a*pairs+(k+1)*width+to:base+a*width+to;
            }
            U* p=shape.data()+2*base+4*i;
            p[0]=bits(-.02f+.03f*float(j+1)/float(width));
            p[1]=bits(.008f+.00001f*float((i*3)%17));
            p[base+0]=bits(.05f);p[base+1]=bits(.13f);
            p[base+2]=bits(.05f);p[base+3]=bits(-.12f);p[2*base]=bits(.14f);
            for(U h=3;h<=4;h++){
                p[h*base]=bits(5000.f);p[h*base+1]=bits(.23f);p[h*base+2]=bits(.003f);
            }
        }
    }
    for(U j=0;j<vertices;j++)shape[28*pairs+j]=std::min(j+1,4u)*width;
    Buffers mem(ctx);
    const U stateBytes=48*vertices, workBytes=96*pairs+16*copies;
    const U row=stateBytes+32*pairs;
    TEST(mem.state.create(ctx,stateBytes,true));
    TEST(mem.work.create(ctx,workBytes,false));
    TEST(mem.status.create(ctx,4,true));
    TEST(mem.readback.create(ctx,4ull*row,true));
    std::memset(mem.status.mapped,0,4);
    std::memset(mem.state.mapped,0,stateBytes);
    auto* p=static_cast<PxVec4*>(mem.state.mapped);
    p[0]=PxVec4(0,.03f,.13f,pinned?0.f:2.f);
    p[1]=PxVec4(0,-.02f,-.12f,3.f);
    p[2]=PxVec4(-.05f,0,0,4.f);
    p[3]=PxVec4(.09f,0,0,pinned?0.f:5.f);
    vk::SurfacePlan plan(ctx);
    vk::ComputePass commands(ctx);
    vk::SurfaceShell solver(ctx);
    TEST(commands.createCommands() && commands.begin());
    if(width>1 && levels>1 && !flags && !pinned){
        // Duplicate destinations and successors in the current partition must fail.
        U tmp=shape[base];
        shape[base]=shape[base+4];
        TEST(!plan.build(commands.cmd,vertices,pairs,copies,shape.data(),4ull*shape.size(),ends.data(),levels));
        shape[base]=0;
        TEST(!plan.build(commands.cmd,vertices,pairs,copies,shape.data(),4ull*shape.size(),ends.data(),levels));
        shape[base]=tmp;
    }
    TEST(plan.build(commands.cmd,vertices,pairs,copies,shape.data(),4ull*shape.size(),ends.data(),levels));
    TEST(solver.init(candidate?&plan:nullptr));
    TEST(!solver.solve());
    TEST(solver.prepare(commands.cmd,plan,flags,1.f/120.f,mem.state,mem.work,mem.status));
    const bool local=candidate && width<=128 && levels<=12 && vertices<=512;
    vk::SurfaceShell original(ctx);
    TEST(original.init());
    TEST((original.pipeline!=solver.pipeline)==local);
    TEST(!solver.partition(0) && !solver.average());
    vk::SurfacePlan other(ctx);
    if(local){
        TEST(!solver.partition(width));
        // A schedule-bound pipeline cannot silently reuse packed widths for another graph.
        TEST(other.build(commands.cmd,vertices,pairs,copies,shape.data(),4ull*shape.size(),ends.data(),levels));
        TEST(!solver.init(&other));
        TEST(!solver.prepare(commands.cmd,other,flags,1.f/120.f,mem.state,mem.work,mem.status));
    }
    for(U k=0;k<4;k++){
        if(candidate)TEST(solver.solve());
        else{
            for(U end:ends)TEST(solver.partition(end));
            TEST(solver.average());
        }
        VkBufferCopy s={0,k*row,stateBytes},w={workBytes-32ull*pairs,k*row+stateBytes,32ull*pairs};
        vkCmdCopyBuffer(commands.cmd,mem.state.handle,mem.readback.handle,1,&s);
        vkCmdCopyBuffer(commands.cmd,mem.work.handle,mem.readback.handle,1,&w);
    }
    TEST(commands.finish());
    TEST(!*static_cast<U*>(mem.status.mapped));
    result.resize(row);
    std::memcpy(result.data(),mem.readback.mapped,4ull*row);
    for(float value:result)TEST(std::isfinite(value));
    TEST(result[5]!=-.02f);
    for(U k=0;k<4;k++){
        U offset=k*row/4;
        if(pinned)TEST(result[offset]==0 && result[offset+1]==.03f && result[offset+12]==.09f);
        if(flags&1)for(U i=0;i<8*pairs;i++)TEST(result[offset+stateBytes/4+i]==0);
    }
    return true;
}
bool exercise(vk::Context& ctx,FILE* csv)
{
    U cases=0;PxU64 total=0;double worst=0;
    std::fprintf(csv,"width,levels,n,flags,pinned,local,words,differences,position,velocity,delta,lambda\n");
    for(auto x:std::vector<std::vector<U>>{{1,1,4},{2,2,5},{7,3,17},{31,4,127},{32,5,128},{33,6,129},{63,7,143},{64,8,199},{65,9,257},{91,10,289},{127,11,511},{128,12,512},{129,12,512},{128,13,512},{128,12,513}})
    for(U flags=0;flags<4;flags++)for(U pinned=0;pinned<2;pinned++){
        U w=x[0],k=x[1],n=x[2];
        std::vector<float> a,b;
        TEST(run(ctx,w,k,n,flags,pinned,false,a));
        TEST(run(ctx,w,k,n,flags,pinned,true,b));
        TEST(a.size()==b.size());
        U changed=0;
        double err[4]={};
        for(size_t i=0;i<a.size();i++){
            U field=U(std::min<size_t>(3,(i%(a.size()/4))/(4*n)));
            changed+=a[i]!=b[i];
            const double d=std::abs(double(a[i])-b[i]);
            err[field]=std::max(err[field],d);
            worst=std::max(worst,d);
        }
        std::fprintf(csv,"%u,%u,%u,%u,%u,%d,%zu,%u,%.9g,%.9g,%.9g,%.9g\n",w,k,n,flags,pinned,
            int(w<=128 && k<=12 && n<=512),a.size(),changed,err[0],err[1],err[2],err[3]);
        total+=a.size();++cases;
    }
    std::printf("cases=%u words=%llu max=%.9g\n",cases,static_cast<unsigned long long>(total),worst);
    return cases==120 && worst<1.e-5;
}
}
int main(int argc,char** argv){
    if(!regressionDevice::parse(argc,argv,2))return 1;
    regressionDevice::config.enableValidation=true;
    PxDefaultAllocator alloc;
    struct Errors final:PxErrorCallback {
        bool failed=false;
        void reportError(PxErrorCode::Enum code,const char* msg,const char* file,int line) override {
            if(code!=PxErrorCode::eDEBUG_INFO && code!=PxErrorCode::eDEBUG_WARNING)failed=true;
            std::fprintf(stderr,"PhysX %d %s:%d %s\n",int(code),file?file:"",line,msg?msg:"");
        }
    } err;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,err);
    if(!foundation)return 2;
    auto* gpu=PxCreateVulkanContext(*foundation,regressionDevice::config);
    FILE* csv=nullptr;
#if defined(_MSC_VER)
    if(fopen_s(&csv,argv[1],"wbx"))csv=nullptr;
#else
    csv=std::fopen(argv[1],"wbx");
#endif
    bool ok=gpu && csv;
    if(ok){regressionDevice::report(*gpu);ok=exercise(static_cast<vk::Context&>(*gpu),csv);}
    if(csv)std::fclose(csv);
    PX_RELEASE(gpu);PX_RELEASE(foundation);
    return ok && !err.failed?0:3;
}
