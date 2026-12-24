// SPDX-License-Identifier: Apache-2.0
// Two executables link to distinct SDKs. The CUDA executable only creates a
// new reference. The Vulkan executable reads it and checks every sample.
#include "PxPhysicsAPI.h"
#include "PxSDFBuilder.h"
#ifdef TEST_CUDA
#include "gpu/PxGpu.h"
#include "gpu/PxPhysicsGpu.h"
#else
#include "PxVulkanSDFBuilder.h"
#include "RegressionDevice.h"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
namespace {
#ifdef TEST_CUDA
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
#endif
struct Errors : PxErrorCallback
{
    bool unexpected=false;
    bool expectInvalid=false;
    void reportError(PxErrorCode::Enum code,const char* message,const char*,int) override
    {
        if(expectInvalid && code==PxErrorCode::eINVALID_PARAMETER && std::strstr(message,"Vulkan SDF builder"))
        {
            expectInvalid=false;
            return;
        }
        unexpected=true;
        std::fprintf(stderr,"%s\n",message);
    }
};

struct Compare
{
    FILE* file;
    PxU32 failures=0;
    size_t samples=0;
    bool exact(const PxU32* data,PxU32 count)
    {
#ifdef TEST_CUDA
        return std::fwrite(data,sizeof(PxU32),count,file)==count;
#else
        std::vector<PxU32> raw(count);
        return std::fread(raw.data(),sizeof(PxU32),count,file)==count &&
            std::memcmp(data,raw.data(),4ull*count)==0;
#endif
    }
    bool check(PxU32 mode,PxU32 x,PxU32 y,PxU32 z,const float* values,double ms)
    {
        const PxU32 header[]={mode,x,y,z};
        const size_t n=size_t(x)*y*z;
        for(size_t i=0;i<n;++i) if(!std::isfinite(values[i])) return false;
#ifdef TEST_CUDA
        if(std::fwrite(header,sizeof(header),1,file)!=1 || std::fwrite(values,sizeof(float),n,file)!=n) return false;
        std::printf("CUDA case %u %zu samples %.3f ms\n",mode,n,ms);
#else
        PxU32 actual[4];
        std::vector<float> raw(n);
        if(std::fread(actual,sizeof(actual),1,file)!=1 || std::memcmp(header,actual,sizeof(header)) ||
           std::fread(raw.data(),sizeof(float),n,file)!=n) return false;
        float peak=0;
        size_t count=0,first=n;
        for(size_t i=0;i<n;++i)
        {
            if(!std::isfinite(raw[i])) return false;
            const float error=PxAbs(values[i]-raw[i]);
            peak=PxMax(peak,error);
            if(error>1.e-5f)
            {
                if(first==n) first=i;
                ++count;
            }
        }
        if(count)
        {
            ++failures;
            std::printf("First mismatch cell %zu CUDA %.9g Vulkan %.9g\n",first,raw[first],values[first]);
        }
        std::printf("Vulkan case %u %zu/%zu above 1e-5 max %.9g %.3f ms\n",mode,count,n,peak,ms);
#endif
        samples+=n;
        return true;
    }
};

bool run(PxPhysics& sdk,PxSDFBuilder& builder,Compare& comparison,Errors& errors)
{
    using Clock=std::chrono::steady_clock;
    for(PxU32 mode=0;mode<21;++mode)
    {
        PxVec3 vertices[8];
        PxU32 faces[]={0,2,3,0,3,1,4,5,7,4,7,6,0,1,5,0,5,4,
                      2,6,7,2,7,3,0,4,6,0,6,2,1,3,7,1,7,5};
        for(PxU32 i=0;i<8;++i)
        {
            auto& v=vertices[i];
            v=PxVec3(i&1?1.f:-1.f,i&2?.75f:-.75f,i&4?.5f:-.5f);
            if(mode==2 || mode==3 || mode==9 || mode>=13)
            {
                v.x+=.23f*v.y-.125f*v.z+.097f;
                v.y+=.16f*v.z-.043f;
                v.z+=.133f;
            }
        }
        if(mode==4) vertices[7]=PxVec3(.2f,.1f,-.15f);
        if(mode==6) for(PxU32 i=0;i<36;i+=3) std::swap(faces[i],faces[i+1]);
        PxU32 width=mode==7?64:31,height=mode==7?48:23,depth=mode==7?32:19;
        const PxVec3 lo(-1.5f,-1.25f,-1),hi(1.5f,1.25f,1);
        auto elapsed=[](Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();};
        if(mode<8)
        {
            std::vector<float> data(size_t(width)*height*depth);
#ifndef TEST_CUDA
            if(mode==0)
            {
                PxU32 bad[]={0,1,8};
                float sentinel=17.f;
                auto reject=[&](const PxU32* indices,PxU32 n,CUstream s){
                    errors.expectInvalid=true;
                    return !builder.buildSDF(vertices,8,indices,3,n,1,2,lo,hi,true,&sentinel,s)
                        && !errors.expectInvalid && sentinel==17.f;
                };
                if(!reject(bad,1,nullptr) || !reject(faces,0,nullptr) || !reject(faces,PX_MAX_U32,nullptr)
                   || !reject(faces,1,reinterpret_cast<CUstream>(size_t(1)))) return false;
            }
#else
            PX_UNUSED(errors);
#endif
            const bool centered=(mode&1)==0;
            const auto start=Clock::now();
            if(!builder.buildSDF(vertices,8,faces,mode==5?30u:36u,width,height,depth,lo,hi,centered,data.data())) return false;
            if(!comparison.check(mode,width,height,depth,data.data(),elapsed(start))) return false;
            if(mode==0 || mode==1 || mode==7)
            {
                const PxVec3 delta=hi-lo;
                const float bias=centered?.5f:0.f;
                float peak=0;
                for(PxU32 i=0;i<data.size();++i)
                {
                    const PxVec3 x=lo+PxVec3(delta.x*(float(i%width)+bias)/width,
                        delta.y*(float((i/width)%height)+bias)/height,delta.z*(float(i/(width*height))+bias)/depth);
                    const PxVec3 q=x.abs()-PxVec3(1,.75f,.5f);
                    float exact=q.maximum(PxVec3(0.f)).magnitude()+PxMin(q.maxElement(),0.f);
                    peak=PxMax(peak,PxAbs(exact-data[i]));
                }
                std::printf("Independent box %u peak %.9g\n",mode,peak);
                if(peak>1.e-5f) ++comparison.failures;
            }
        }
        else if((mode>=10 && mode<=15) || mode==19 || mode==20)
        {
            const PxU32 bytes=1u<<((mode-10)%3);
            const PxU32 size=mode<13?4u:mode==19?2u:5u;
            const PxU32 w=mode==19?33u:mode==20?3u:mode<13?8u:10u;
            const PxU32 h=mode==19?25u:mode==20?3u:6u,d=mode==19?22u:mode==20?2u:5u;
            const PxU32 widthFine=w*size,heightFine=h*size,depthFine=d*size;
            PxArray<float> coarse;
            PxArray<PxU32> slots;
            PxArray<PxU8> atlas;
            float low=0,high=0;
            PxU32 nx=0,ny=0,nz=0;
#ifndef TEST_CUDA
            if(mode==10)
            {
                errors.expectInvalid=true;
                if(builder.buildSparseSDF(vertices,8,faces,36,widthFine-1,heightFine,depthFine,lo,hi,.12f,size,
                    PxSdfBitsPerSubgridPixel::Enum(bytes),coarse,slots,atlas,low,high,nx,ny,nz) ||
                   errors.expectInvalid || coarse.size() || slots.size() || atlas.size() || nx || ny || nz || low || high)
                    return false;
            }
#endif
            const auto start=Clock::now();
            if(!builder.buildSparseSDF(vertices,8,faces,36,widthFine,heightFine,depthFine,lo,hi,.12f,size,
                PxSdfBitsPerSubgridPixel::Enum(bytes),coarse,slots,atlas,low,high,nx,ny,nz)) return false;
            const double ms=elapsed(start);
            const PxU32 n=size+1;
            if(!nx || !ny || !nz || slots.size()!=w*h*d || coarse.size()!=(w+1)*(h+1)*(d+1) ||
               atlas.size()!=PxU64(nx)*ny*nz*n*n*n*bytes || !PxIsFinite(low) || !PxIsFinite(high)) return false;
            const PxU32 header[]={nx,ny,nz,bytes,atlas.size()};
            if(!comparison.exact(header,5) || !comparison.exact(slots.begin(),slots.size())) return false;
            std::vector<float> payload(coarse.begin(),coarse.end());
            payload.push_back(low);
            payload.push_back(high);
            PxU32 active=0;
            // CUDA leaves unused texture padding uninitialized. Read every
            // addressed texel and check exact slot order and dimensions.
            for(PxU32 slot:slots)
            {
                if(slot==PX_MAX_U32) continue;
                const PxU32 x=slot&1023,y=(slot>>10)&1023,z=slot>>20;
                if(x>=nx || y>=ny || z>=nz || x+nx*(y+ny*z)!=active++) return false;
                for(PxU32 k=0;k<n*n*n;++k)
                {
                    const PxU32 i=x*n+k%n+nx*n*(y*n+k/n%n+ny*n*(z*n+k/(n*n)));
                    if(bytes==4)
                    {
                        float f;
                        std::memcpy(&f,atlas.begin()+i*4,4);
                        payload.push_back(f);
                    }
                    else payload.push_back(float(bytes==1?atlas[i]:atlas[2*i]+256u*atlas[2*i+1]));
                }
            }
            std::printf("Sparse %u active %u/%u layout %u x %u x %u range %.9g %.9g\n",
                         mode,active,w*h*d,nx,ny,nz,low,high);
            if(!comparison.check(mode,PxU32(payload.size()),1,1,payload.data(),ms)) return false;
        }
        else
        {
            PxSDFDesc field;
            field.spacing=mode==8?.0625f:.073f;
            field.subgridSize=mode>=16?4u:0u;
            if(mode>=16) field.bitsPerSubgridPixel=PxSdfBitsPerSubgridPixel::Enum(1u<<(mode-16));
            field.sdfBuilder=&builder;
            PxTriangleMeshDesc desc;
            desc.points={vertices,sizeof(PxVec3),8};
            desc.triangles={faces,3*sizeof(PxU32),12};
            desc.sdfDesc=&field;
            PxCookingParams params(sdk.getTolerancesScale());
            params.buildGPUData=true;
            const auto start=Clock::now();
            auto* mesh=PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
            if(!mesh) return false;
            mesh->getSDFDimensions(width,height,depth);
            if(mode>=16)
            {
                if(!width || !height || !depth || width%4 || height%4 || depth%4) { mesh->release(); return false; }
                width=width/4+1; height=height/4+1; depth=depth/4+1;
            }
            bool ok=mesh->getSDF() && width && height && depth &&
                comparison.check(mode,width,height,depth,mesh->getSDF(),elapsed(start));
            mesh->release();
            if(!ok) return false;
        }
    }
    for(PxU32 mode=21;mode<=22;++mode)
    {
        const PxU32 m=mode==21?16:48,n=mode==21?12:32;
        std::vector<PxVec3> points;
        std::vector<PxU32> indices;
        for(PxU32 j=0;j<m;++j) for(PxU32 i=0;i<n;++i)
        {
            float phi=PxTwoPi*float(i)/n,theta=PxTwoPi*float(j)/m;
            float r=.75f+.24f*PxCos(phi);
            points.emplace_back(r*PxCos(theta),r*PxSin(theta),.24f*PxSin(phi));
            PxU32 a=i+n*j,b=i+n*((j+1)%m),c=(i+1)%n+n*j,d=(i+1)%n+n*((j+1)%m);
            indices.insert(indices.end(),{a,b,c,c,b,d});
        }
        const auto start=Clock::now();
        const PxU32 width=33,height=33,depth=19;
        std::vector<float> samples(width*height*depth);
        if(!builder.buildSDF(points.data(),PxU32(points.size()),indices.data(),PxU32(indices.size()),width,height,depth,
                             PxVec3(-1.2f,-1.2f,-.5f),PxVec3(1.2f,1.2f,.5f),true,samples.data())) return false;
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(!comparison.check(mode,width,height,depth,samples.data(),ms)) return false;
        // The center of the hole is exterior, the centerline of the tube is interior.
        if(samples[16+33*(16+33*9)]<=0 || samples[26+33*(16+33*9)]>=0) ++comparison.failures;
    }
    return true;
}
}
int main(int argc,char** argv)
{
#ifdef TEST_CUDA
    if(argc!=2) return 1;
#else
    if(!regressionDevice::parse(argc,argv,2)) return 1;
#endif
    PxDefaultAllocator allocator;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    auto* api=context && context->contextIsValid()?PxGetPhysicsGpu():nullptr;
    auto* builder=api?api->createSDFBuilder(context):nullptr;
    const char* mode="wbx";
#else
    regressionDevice::config.enableValidation=true;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    if(context) regressionDevice::report(*context);
    auto* builder=context?PxCreateVulkanSDFBuilder(*context):nullptr;
    PX_RELEASE(context);
    const char* mode="rb";
#endif
    Compare comparison={nullptr};
    bool ok=sdk && builder && !fopen_s(&comparison.file,argv[1],mode);
    if(ok) ok=run(*sdk,*builder,comparison,errors);
#ifndef TEST_CUDA
    if(ok) ok=std::fgetc(comparison.file)==EOF && !std::ferror(comparison.file);
#endif
    if(comparison.file && std::fclose(comparison.file)) ok=false;
    PX_RELEASE(builder);
    PX_RELEASE(context);
    PX_RELEASE(sdk);
    foundation->release();
    std::printf("SDF builder %zu samples %u failed checks\n",comparison.samples,comparison.failures);
    if(!ok || errors.unexpected || comparison.samples!=483248) return 1;
    return comparison.failures?2:0;
}
