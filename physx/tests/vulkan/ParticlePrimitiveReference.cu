// SPDX-License-Identifier: Apache-2.0
#include "cudaParticleSystem.cu"
#include <cstdio>
#include <vector>
#include "ParticleCoreCases.h"

// Verify the signed values used by the Vulkan contact and diffuse tests
// independently of the public scene trajectories. The six full-dimensional
// curved samples exercise the original particle GJK/EPA decision directly.
__global__ void measureDepth(particleCoreFixture::Query* input)
{
    using namespace particleCoreFixture;
    const unsigned i=threadIdx.x;
    if(i>=n) return;
    Query& sample=input[i];
    if(sample.kind<base+3 || !sample.size.x || !sample.size.y || (sample.kind==base+3 && !sample.size.z)) return;
    Gu::ConvexShape shape;
    shape.coreType=Gu::ConvexCore::Type::Enum(sample.kind-base);
    shape.pose=PxTransform(PxVec3(3.f*i,0.f,0.f));
    shape.margin=.0625f;
    PxVec3 data=sample.size;
    if(sample.kind!=base+3) data.x*=2;
    memcpy(shape.coreData,&data,sizeof(data));
    PxVec3 normal;
    float distance;
    bool ok=particleConvexCore(normal,distance,shape.pose.p+sample.x,shape,.125f);
    sample.hit=ok?PxVec4(normal,distance):PxVec4(PX_MAX_F32);
}
extern "C" __global__ void ps_diffuseParticleOneWayCollision(PxgParticleSystem*,const PxU32*,PxU32);
extern "C" __global__ void ps_accumulateRigidDensity(PxgParticleSystem*,PxgParticlePrimitiveContact*,PxU32*,PxU32*,PxU32*);
struct Record { float4 point, prediction, pose, rotation, scale, volume, contact; uint4 flags; };
__global__ void measure(Record* r, unsigned n)
{
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    Record& a=r[i];
    PxVec3 p=PxLoad3(a.point),q=PxLoad3(a.prediction),c=p;
    float radius=a.point.w;
    bool ccd=a.flags.y!=0;
    if(ccd) radius=getParticleSpeculativeContactVolume(c,p,q,radius,a.flags.z!=0,a.flags.w!=0);
    PxgShape shape={};
    shape.type=a.flags.x;
    shape.scale.scale=PxLoad3(a.scale);
    PxTransform t(PxLoad3(a.pose),PxQuat(a.rotation.x,a.rotation.y,a.rotation.z,a.rotation.w));
    PxVec3 normal;
    float distance;
    bool h=particlePrimitiveCollision(p,c,radius,t,PxGeometryType::Enum(shape.type),shape.scale.scale,shape,ccd,normal,distance);
    a.volume=make_float4(c.x,c.y,c.z,radius);
    a.contact=h?make_float4(normal.x,normal.y,normal.z,distance-a.prediction.w):make_float4(0,0,0,0);
    a.scale.w=h?1.f:0.f;
}
#define GPU(call) do { auto rc=(call); if(rc!=cudaSuccess){std::printf("%d %s\n",__LINE__,cudaGetErrorString(rc));return 5;} }while(0)
int main(int argc,char** argv)
{
    if(argc!=2) return 1;
    {
        using namespace particleCoreFixture;
        Query* device=nullptr;
        Query measured[n];
        GPU(cudaMalloc(&device,sizeof(cases)));
        GPU(cudaMemcpy(device,cases,sizeof(cases),cudaMemcpyHostToDevice));
        measureDepth<<<1,32>>>(device);
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(measured,device,sizeof(measured),cudaMemcpyDeviceToHost));
        GPU(cudaFree(device));
        for(unsigned i=0;i<n;++i)
            if(!measured[i].hit.isFinite() || (cases[i].hit-measured[i].hit).magnitude()>2.e-6f)
            {
                const auto& v=measured[i].hit;
                std::printf("CUDA core sample %u changed %.9g %.9g %.9g %.9g\n",i,v.x,v.y,v.z,v.w);
                return 6;
            }
        std::puts("Particle core CUDA: 6 interior normals and depths verified");
    }
    std::vector<Record> data;
    unsigned seed=17;
    auto rnd=[&](){seed=1664525u*seed+1013904223u;return float(int(seed>>16)-32768)/16384.f;};
    unsigned types[]={PxGeometryType::ePLANE,PxGeometryType::eSPHERE,PxGeometryType::eCAPSULE,PxGeometryType::eBOX};
    const unsigned batch=2049;
    for(auto type:types) for(unsigned mode=0;mode<8;++mode) for(unsigned i=0;i<batch;++i)
    {
        if(i==0) seed=17;
        Record a={};
        a.flags=make_uint4(type,mode&1,(mode>>1)&1,mode>>2);
        a.scale=make_float4(.75f,.5f,.25f,0);
        a.pose=make_float4(0,0,0,0);
        a.rotation=make_float4(0,0,0,1);
        if(i>16 && (i&1)) { a.pose=make_float4(.25f,-.125f,.375f,0); a.rotation=make_float4(.2f,.4f,-.4f,.8f); }
        const float x=rnd(),y=rnd(),z=rnd();
        a.point=make_float4(x,y,z,.125f);
        if(i<=16) a.point=make_float4(float(i)*.125f,0,0,.125f);
        const float dx=rnd(),dy=rnd(),dz=rnd();
        a.prediction=make_float4(a.point.x+dx,a.point.y+dy,a.point.z+dz,.0625f);
        data.push_back(a);
    }
    Record* gpu=nullptr;
    size_t bytes=data.size()*sizeof(Record);
    GPU(cudaMalloc(&gpu,bytes));
    GPU(cudaMemcpy(gpu,data.data(),bytes,cudaMemcpyHostToDevice));
    measure<<<(data.size()+127)/128,128>>>(gpu,unsigned(data.size()));
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(data.data(),gpu,bytes,cudaMemcpyDeviceToHost));
    GPU(cudaFree(gpu));
    // Replay all four manifolds in fixed shape order. The 5.9.1 one-way
    // kernel consumes columns at the active stride, independently of sorting.
    constexpr unsigned n=4*batch;
    std::vector<float4> predicted(n);
    std::vector<PxgParticleContactInfo> contacts(4*n);
    std::vector<unsigned> counts(n,0);
    for(unsigned m=0;m<4;++m) for(unsigned i=0;i<batch;++i)
    {
        unsigned id=m*batch+i, mode=2+(m&1)+4*(m>>1);
        predicted[id]=data[mode*batch+i].prediction;
        for(unsigned k=0;k<4;++k)
        {
            const Record& r=data[(8*k+mode)*batch+i];
            if(r.scale.w) contacts[id+n*counts[id]++].mNormal_PenW=r.contact;
        }
    }
    PxgParticleSystem host={};
    PxgParticleSystem* system=nullptr;
    int active=n;
    PxU32 zero=0,*systems=nullptr;
    auto upload=[](auto*& target,const auto* src,size_t count) {
        GPU(cudaMalloc(&target,count*sizeof(*src)));
        GPU(cudaMemcpy(target,src,count*sizeof(*src),cudaMemcpyHostToDevice));
        return 0;
    };
    if(upload(host.mDiffuseSortedPos_LifeTime,predicted.data(),n) ||
       upload(host.mDiffuseOneWayContactCount,counts.data(),n) ||
       upload(host.mDiffuseOneWayContactInfos,contacts.data(),4*n) ||
       upload(host.mNumDiffuseParticles,&active,1) || upload(systems,&zero,1) ||
       upload(system,&host,1)) return 5;
    ps_diffuseParticleOneWayCollision<<<(n+127)/128,128>>>(system,systems,1);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(predicted.data(),host.mDiffuseSortedPos_LifeTime,n*sizeof(float4),cudaMemcpyDeviceToHost));
    GPU(cudaFree(system));
    GPU(cudaFree(systems));
    GPU(cudaFree(host.mDiffuseSortedPos_LifeTime));
    GPU(cudaFree(host.mDiffuseOneWayContactCount));
    GPU(cudaFree(host.mDiffuseOneWayContactInfos));
    GPU(cudaFree(host.mNumDiffuseParticles));
    // Feed the unchanged controller kernel consecutive non-empty ranges.
    // Empty rows retain the density from earlier mesh or height-field passes.
    std::vector<PxgParticlePrimitiveContact> pairs;
    std::vector<PxU32> begin,end;
    std::vector<float> density(n);
    for(unsigned m=0;m<4;++m) for(unsigned i=0;i<batch;++i)
    {
        const unsigned id=m*batch+i,mode=(m&1)+4*(m>>1);
        density[id]=float(i%11)*.03125f;
        const PxU32 start=PxU32(pairs.size());
        for(unsigned k=0;k<4;++k)
        {
            const Record& r=data[(8*k+mode)*batch+i];
            if(r.scale.w)
            {
                PxgParticlePrimitiveContact c={};
                c.normal_pen=PxVec4(r.contact.x,r.contact.y,r.contact.z,r.contact.w);
                c.particleId=PxEncodeParticleIndex(0,id);
                pairs.push_back(c);
            }
        }
        if(start!=pairs.size()) { begin.push_back(start); end.push_back(PxU32(pairs.size())); }
    }
    PxgParticlePrimitiveContact* gpuPairs=nullptr;
    PxU32 ranges=PxU32(begin.size()),*starts=nullptr,*ends=nullptr,*num=nullptr;
    PxgParticleSystem primary={};
    primary.mData.mRestDensityBoundary=1.25f;
    primary.mData.mSpiky1=.71875f;
    primary.mData.mFluidRestOffset=.078125f;
    primary.mCommonData.mParticleContactDistanceInv=4.f;
    if(upload(primary.mStaticDensity,density.data(),n) || upload(gpuPairs,pairs.data(),pairs.size()) ||
       upload(num,&ranges,1) || upload(starts,begin.data(),ranges) || upload(ends,end.data(),ranges) ||
       upload(system,&primary,1)) return 5;
    ps_accumulateRigidDensity<<<(ranges+255)/256,256>>>(system,gpuPairs,num,starts,ends);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(density.data(),primary.mStaticDensity,n*sizeof(float),cudaMemcpyDeviceToHost));
    GPU(cudaFree(system));
    GPU(cudaFree(primary.mStaticDensity));
    GPU(cudaFree(gpuPairs));
    GPU(cudaFree(num));
    GPU(cudaFree(starts));
    GPU(cudaFree(ends));
    FILE* f=std::fopen(argv[1],"wb"); if(!f) return 3;
    constexpr char header[]="PhysX-4f5f4773/Primitives/2";
    if(std::fwrite(header,1,sizeof(header),f)!=sizeof(header) ||
       std::fwrite(data.data(),1,bytes,f)!=bytes ||
       std::fwrite(predicted.data(),sizeof(float4),n,f)!=n ||
       std::fwrite(density.data(),sizeof(float),n,f)!=n || std::fclose(f)) return 4;
    std::printf("Particle primitive CUDA reference: %zu queries and %u corrected positions, %u rigid density ranges\n",data.size(),n,ranges);
}
