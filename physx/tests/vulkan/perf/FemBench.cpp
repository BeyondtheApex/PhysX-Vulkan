// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <extensions/PxDeformableVolumeExt.h>
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#else
#include <PxVulkanDeformableSurface.h>
#include <PxVulkanDeformableVolume.h>
#include <PxVulkanDevice.h>
#include "RegressionDevice.h"
#endif
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
using namespace physx;
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505) // Unselected reference scenarios
#endif
#include "VolumePartners.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif
#include "Bench.h"

namespace {
#ifdef TEST_CUDA
using Gpu = PxCudaContextManager;
#else
using Gpu = PxVulkanContext;
#endif
struct Errors final : PxDefaultErrorCallback
{
    bool failed=false;
    void reportError(PxErrorCode::Enum code,const char* message,const char* path,int line) override
    {
        if(code!=PxErrorCode::eDEBUG_INFO) failed=true;
        PxDefaultErrorCallback::reportError(code,message,path,line);
    }
};
struct World
{
    PxScene* scene=nullptr;
    PxRigidStatic* ground=nullptr;
    PxDeformableSurface* sheet=nullptr;
    ~World() { PX_RELEASE(sheet); PX_RELEASE(ground); PX_RELEASE(scene); }
};
struct Volume
{
    PxDeformableVolumeMesh* mesh=nullptr;
    PxDeformableVolume* body=nullptr;
    PxVec4 *p=nullptr,*v=nullptr,*c=nullptr,*r=nullptr;
    PxCudaContextManager* manager=nullptr;
    ~Volume()
    {
#ifdef TEST_CUDA
        if(manager)
        {
            auto& gpu=*manager;
            if(p) { PX_EXT_PINNED_MEMORY_FREE(gpu,p); }
            if(v) { PX_EXT_PINNED_MEMORY_FREE(gpu,v); }
            if(c) { PX_EXT_PINNED_MEMORY_FREE(gpu,c); }
            if(r) { PX_EXT_PINNED_MEMORY_FREE(gpu,r); }
        }
#else
        PxFreeVulkanVolumeHostMirror(p,v,c,r);
#endif
        PX_RELEASE(body);
        PX_RELEASE(mesh);
    }
    bool init(PxPhysics& sdk,World& w,Gpu& gpu,PxU32 mode,bool dense,PxU32 index)
    {
#ifdef TEST_CUDA
        manager=&gpu;
        body=sdk.createDeformableVolume(gpu);
#else
        body=PxCreateVulkanDeformableVolume(sdk,gpu);
#endif
        if(!body || !attachPartner(sdk,*w.scene,*body,0,mode,mesh,dense)) return false;
        using Ext=PxDeformableVolumeExt;
        Ext::allocateAndInitializeHostMirror(*body,manager,p,v,c,r);
        if(!p || !v || !c || !r) return false;
        if(!dense) initializeFloorBody(*body,mode,p,v,c,r);
        else
        {
            // Same six-tet cells and material as the interior regression. A
            // small initial shear drives elasticity immediately above a plane.
            Ext::transform(*body,PxTransform(PxVec3(.01171875f,2,float(index)*1.5f)),1.f,p,v,c,r);
            Ext::updateMass(*body,100.f,50.f,p);
            for(PxU32 i=0;i<729;++i) v[i].y=(p[i].x-.5f)*.5f;
            Ext::copyToDevice(*body,PxDeformableVolumeDataFlag::eALL,p,v,c,r);
        }
        return true;
    }
    bool read(PxU32 n)
    {
#ifdef TEST_CUDA
        manager->acquireContext();
        const auto copy=[&](PxVec4* dst,PxVec4* src) {
            return !manager->getCudaContext()->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),16*n);
        };
        const bool ok=copy(p,body->getSimPositionInvMassBufferD()) && copy(v,body->getSimVelocityBufferD()) &&
                      copy(c,body->getPositionInvMassBufferD()) && copy(r,body->getRestPositionBufferD());
        manager->releaseContext();
        if(!ok) return false;
#else
        const PxVulkanVolumeHostData view={p,v,c,r,n,n};
        if(!PxDownloadVulkanVolumeData(*body,view,PxDeformableVolumeDataFlag::eALL)) return false;
#endif
        for(PxU32 i=0;i<n;++i)
            if(!p[i].isFinite() || !v[i].isFinite() || !c[i].isFinite() || !r[i].isFinite()) return false;
        const auto b=body->getWorldBounds(1.f);
        return !b.isEmpty() && b.isValid() && PxIsFinite(body->getWakeCounter());
    }
};

// Check only solid triangles under projected vertices. Same diagonal convention
// as Gu::HeightField::getTriangleIndex2. This does not bound edge penetration.
bool gap(const PxHeightFieldGeometry& g,const PxVec3& q,float& penetration)
{
    const auto& h=*g.heightField;
    const float x=q.x/g.rowScale,z=q.z/g.columnScale;
    if(x<0 || z<0 || x>=float(h.getNbRows()-1) || z>=float(h.getNbColumns()-1)) return false;
    const PxU32 row=PxU32(x),col=PxU32(z);
    const float u=x-float(row),v=z-float(col);
    const bool second=h.getSample(row,col).tessFlag()?v>u:u+v>1;
    const PxU32 tri=2*(row*h.getNbColumns()+col)+PxU32(second);
    if(h.getTriangleMaterialIndex(tri)==PxHeightFieldMaterial::eHOLE) return false;
    penetration=PxMax(penetration,g.heightScale*h.getHeight(x,z)-q.y);
    return true;
}
bool trace(PxU32 frame,const Volume& a,PxShape& terrain)
{
    const auto pose=terrain.getLocalPose(); // static actor has identity pose
    const auto& g=static_cast<const PxHeightFieldGeometry&>(terrain.getGeometry());
    float row[72];
    std::memcpy(row,a.p,64);
    std::memcpy(row+16,a.v,64);
    std::memcpy(row+32,a.c,64);
    std::memcpy(row+48,a.r,64);
    const auto b=a.body->getWorldBounds(1.f);
    std::memcpy(row+64,&b,24);
    row[70]=a.body->getWakeCounter();
    row[71]=float(a.body->isSleeping());
    double kinetic=0,potential=0;
    float penetration=0;
    PxU32 tested=0;
    const auto xyz=[&](int i){ return a.p[i].getXYZ(); };
    // The reference tetrahedron is unit, positively oriented in input order.
    const float jacobian=(xyz(1)-xyz(0)).dot((xyz(2)-xyz(0)).cross(xyz(3)-xyz(0)));
    for(int i=0;i<4;++i)
    {
        if(!(a.p[i].w>0)) return false;
        kinetic+=.5*double(a.v[i].getXYZ().magnitudeSquared())/a.p[i].w;
        potential+=9.8125*double(a.p[i].x)/a.p[i].w;
        tested+=gap(g,pose.transformInv(a.c[i].getXYZ()),penetration);
    }
    std::printf("TRACE %u",frame);
    for(float x:row) std::printf(" %.9g",x);
    std::printf(" %.17g %.17g %.9g %.9g %u\n",kinetic,potential,jacobian,penetration,tested);
    return std::isfinite(kinetic) && std::isfinite(potential) && PxIsFinite(jacobian) && jacobian>0;
}

bool clothIO(Gpu& gpu,PxDeformableSurface& actor,PxU32 n,PxVec4* state,bool upload)
{
    const auto all=PxDeformableSurfaceDataFlag::eALL;
#ifdef TEST_CUDA
    gpu.acquireContext();
    auto* ctx=gpu.getCudaContext();
    PxVec4* fields[]={actor.getPositionInvMassBufferD(),actor.getVelocityBufferD(),actor.getRestPositionBufferD()};
    bool ok=true;
    for(PxU32 i=0;i<3;++i)
    {
        const auto device=reinterpret_cast<CUdeviceptr>(fields[i]);
        auto* host=state+i*n;
        ok&=(upload?ctx->memcpyHtoD(device,host,16*n):ctx->memcpyDtoH(host,device,16*n))==0;
    }
    gpu.releaseContext();
    if(upload && ok) actor.markDirty(all);
    return ok;
#else
    PX_UNUSED(gpu);
    PxVulkanSurfaceHostData data={state,state+n,state+2*n,n};
    return upload?PxUploadVulkanSurfaceData(actor,data,all):PxDownloadVulkanSurfaceData(actor,data,all);
#endif
}
bool cloth(PxPhysics& sdk,World& w,Gpu& gpu,PxU32 n,bool self,bool edges,std::vector<PxVec4>& state)
{
    const PxU32 width=edges?256:PxU32(std::sqrt(double(n)));
    if(width<4 || width>1024 || (edges?n!=131072:width*width!=n) || (self && width%2)) return false;
    const PxU32 height=edges?512:self?width/2:width;
    std::vector<PxVec3> points(n);
    std::vector<PxU32> indices;
    state.resize(3*n);
    // Two separate panels of one actor for self contact. Cook them apart,
    // then move the second into contact, keeping its rest coordinates apart.
    // The edges case uses the same vertex permutation as FemEdges.cpp.
    const auto id=[&](PxU32 j) {
        if(!edges) return j;
        const PxU32 order[]={2,0,1,3};
        return (order[j%4]*height+j/width)*(width/4)+j%width/4;
    };
    for(PxU32 j=0;j<n;++j)
    {
        const PxU32 i=id(j);
        const bool back=i>=height*width;
        const PxU32 x=j%width,y=j/width%height;
        points[i]=PxVec3((float(x)+(back?.25f:0))*.125f,float(y)*.125f,back?.5f:0);
        if(x+1<width && y+1<height)
            indices.insert(indices.end(),{i,id(j+1),id(j+width),id(j+1),id(j+width+1),id(j+width)});
        const bool pin=y+1==height && !back;
        state[i]=PxVec4(points[i],pin?0.f:1.f);
        if(back) state[i].z=.0234375f;
        state[n+i]=PxVec4(0,0,pin?0.f:back?-.125f:.125f,0);
        state[2*n+i]=PxVec4(points[i],0);
    }
    PxTriangleMeshDesc d;
    d.points={points.data(),sizeof(PxVec3),n};
    d.triangles={indices.data(),3*sizeof(PxU32),PxU32(indices.size()/3)};
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* mesh=PxCreateTriangleMesh(params,d,sdk.getPhysicsInsertionCallback());
    auto* mat=sdk.createDeformableSurfaceMaterial(1024.f,.25f,.25f,.03125f);
    auto* shape=mesh && mat && mesh->getNbVertices()==n?sdk.createShape(PxTriangleMeshGeometry(mesh),&mat,1,true,
                      PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE):nullptr;
    PX_RELEASE(mesh);
    PX_RELEASE(mat);
#ifdef TEST_CUDA
    w.sheet=sdk.createDeformableSurface(gpu);
#else
    w.sheet=PxCreateVulkanDeformableSurface(sdk,gpu);
#endif
    const bool ok=shape && w.sheet && w.sheet->attachShape(*shape);
    PX_RELEASE(shape);
    if(!ok || !w.scene->addActor(*w.sheet)) return false;
    w.sheet->getShape()->setContactOffset(.03125f);
    w.sheet->getShape()->setRestOffset(.015625f);
    w.sheet->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,!self);
    w.sheet->setSelfCollisionFilterDistance(.0625f);
    w.sheet->setSolverIterationCounts(4,1);
    return clothIO(gpu,*w.sheet,n,state.data(),true);
}
bool run(PxPhysics& sdk,Gpu& gpu,PxCpuDispatcher& cpu,const bench::Options& o)
{
    const bool field=!std::strcmp(o.scene,"field"),solid=!std::strcmp(o.scene,"solid");
    const bool self=!std::strcmp(o.scene,"self"),edges=!std::strcmp(o.scene,"edges");
    if((field && (o.count>=48 || bool(o.count&1)!=o.tgs)) || (solid && o.count>128) ||
       (!field && !solid && !self && !edges && std::strcmp(o.scene,"cloth"))) return false;
    World w;
    PxSceneDesc d(sdk.getTolerancesScale());
    d.gravity=(field || solid)?PxVec3(-9.8125f,0,0):PxVec3(0,-9.8125f,0);
    d.cpuDispatcher=&cpu;
    d.filterShader=PxDefaultSimulationFilterShader;
    d.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    d.solverType=o.tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    d.broadPhaseType=PxBroadPhaseType::eGPU;
#ifdef TEST_CUDA
    d.cudaContextManager=&gpu;
    w.scene=sdk.createScene(d);
#else
    w.scene=PxCreateVulkanScene(sdk,d,gpu);
#endif
    if(!w.scene) return false;
    std::vector<Volume> actors(field?1:solid?o.count:0);
    std::vector<PxVec4> state;
    PxShape* terrain=nullptr;
    if(field || solid)
    {
        const PxU32 mode=field?o.count:PxU32(o.tgs);
        w.ground=volumeGround(sdk,*w.scene,mode,field?VolumePartner::Field:VolumePartner::Plane);
        if(!w.ground || w.ground->getShapes(&terrain,1)!=1) return false;
        for(PxU32 i=0;i<actors.size();++i)
            if(!actors[i].init(sdk,w,gpu,mode,solid,i)) return false;
    }
    else if(!cloth(sdk,w,gpu,o.count,self,edges,state)) return false;
    bench::Timer timer(o);
    double sum=0;
    float vmax=0;
    const bool verbose=field && (o.diag || o.check);
    if(verbose) std::printf("FIELD mode=%u frames=%u\n",o.count,o.warmup+o.frames);
    for(PxU32 f=0;f<o.warmup+o.frames;++f)
    {
        PxU32 status=0;
        timer.begin(gpu);
        if(!w.scene->simulate(1.f/128.f) || !w.scene->fetchResults(true,&status) || status) return false;
        timer.end();
        if(f+1==o.warmup+o.frames) timer.report(gpu,o);
        if(verbose || f+1==o.warmup+o.frames)
        {
            sum=0;
            vmax=0;
            auto record=[&](const PxVec4& p,const PxVec4& v){
                sum+=double(p.x)+2.*p.y+3.*p.z;
                vmax=PxMax(vmax,v.getXYZ().magnitude());
            };
            if(w.sheet)
            {
                if(!clothIO(gpu,*w.sheet,o.count,state.data(),false)) return false;
                for(const auto& q:state) if(!q.isFinite()) return false;
                for(PxU32 j=0;j<o.count;++j)
                {
                    if(!state[j].w && (state[j].getXYZ()-state[j+2*o.count].getXYZ()).magnitude()>1.e-5f) return false;
                    record(state[j],state[j+o.count]);
                }
            }
            for(auto& a:actors)
            {
                const PxU32 n=solid?729:4;
                if(!a.read(n) || (verbose && !trace(f,a,*terrain))) return false;
                for(PxU32 j=0;j<n;++j) record(a.p[j],a.v[j]);
            }
        }
    }
    std::printf("STATE checksum=%.17g vmax=%.9g traced=%u\n",sum,vmax,verbose?o.frames+o.warmup:0);
    return PxIsFinite(vmax) && std::isfinite(sum);
}
}

int main(int argc,char** argv)
{
    bench::Options o;
    if(!o.parse(argc,argv)) return 2;
    PxDefaultAllocator alloc;
    Errors errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,alloc,errors);
    if(!foundation) return 1;
#ifdef TEST_CUDA
    struct Hook final : PxGpuLoadHook {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } hook;
    PxSetPhysXGpuLoadHook(&hook);
#endif
    auto* sdk=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
#ifdef TEST_CUDA
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    bool ok=context && context->contextIsValid();
#else
    regressionDevice::config.enableValidation=o.check;
    auto* context=PxCreateVulkanContext(*foundation,regressionDevice::config);
    bool ok=context!=nullptr;
    if(ok) regressionDevice::report(*context);
    if(ok && (o.diag || o.check)) PxSetVulkanComputeStatisticsEnabled(*context,true);
#endif
    ok=ok && sdk && cpu && run(*sdk,*context,*cpu,o);
#ifndef TEST_CUDA
    if(context && (o.diag || o.check))
    {
        const auto stats=PxGetVulkanComputeStatistics(*context);
        PxSetVulkanComputeStatisticsEnabled(*context,false);
        std::printf("Released device_B=%llu mapped_B=%llu\n",
                   (unsigned long long)stats.deviceBytes,(unsigned long long)stats.mappedBytes);
        if(stats.deviceBytes || stats.mappedBytes) ok=false;
    }
#endif
    PX_RELEASE(cpu);
    PX_RELEASE(context);
    PX_RELEASE(sdk);
    foundation->release();
    return ok && !errors.failed?0:1;
}
