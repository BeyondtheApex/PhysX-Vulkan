// SPDX-License-Identifier: Apache-2.0
#include <PxPhysicsAPI.h>
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#include <extensions/PxCudaHelpersExt.h>
#include <extensions/PxDeformableVolumeExt.h>
#include <vector>
#include <cstdio>
#include <cstring>

using namespace physx;
#include "VolumeCook.h"
namespace {
struct Hook : PxGpuLoadHook
{
    const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
};
bool run(PxPhysics& sdk,PxCudaContextManager& gpu,PxCpuDispatcher& dispatch,PxU32 mode,FILE* out,FILE* reports,bool sleep,bool targets,bool stress)
{
    const bool vox=(mode&1)!=0, tgs=(mode&2)!=0, strain=(mode&4)!=0;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.gravity=sleep?PxVec3(0):PxVec3(0,-9.8125f,0);
    desc.cpuDispatcher=&dispatch;
    desc.cudaContextManager=&gpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    auto* scene=sdk.createScene(desc);
    if(!scene) return false;
    const PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 triangles[]={0,2,1,0,1,3,0,3,2,1,2,3};
    PxSimpleTriangleMesh surface;
    surface.points={};
    surface.points.count=4;
    surface.points.stride=sizeof(PxVec3);
    surface.points.data=points;
    surface.triangles.count=4;
    surface.triangles.stride=3*sizeof(PxU32);
    surface.triangles.data=triangles;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    using ExtVolume=PxDeformableVolumeExt;
    const bool self=mode>=32;
    auto* asset=self?cookSelfVolume(params,insert):mode>=24?cookDenseVolume(params,insert):mode>=8?cookSix(params,surface,insert,vox?8:4,mode>=16):
                    vox?ExtVolume::createDeformableVolumeMesh(params,surface,4,insert):
                    ExtVolume::createDeformableVolumeMeshNoVoxels(params,surface,insert);
    if(!asset) return false;
    auto* body=sdk.createDeformableVolume(gpu);
    auto* mat=sdk.createDeformableVolumeMaterial(200000.f,.3f,.1f);
    if(!body || !mat) return false;
    auto* sim=asset->getSimulationMesh();
    auto* coll=asset->getCollisionMesh();
    auto* shape=sdk.createShape(PxTetrahedronMeshGeometry(coll),&mat,1,true,
                                PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE);
    if(!shape || !body->attachShape(*shape) ||
       !body->attachSimulationMesh(*sim,*asset->getDeformableVolumeAuxData()) || !scene->addActor(*body)) return false;
    PxVec4 *pos=nullptr,*vel=nullptr,*vertices=nullptr,*rest=nullptr;
    ExtVolume::allocateAndInitializeHostMirror(*body,&gpu,pos,vel,vertices,rest);
    if(!pos || !vel || !vertices || !rest) return false;
    ExtVolume::transform(*body,PxTransform(PxVec3(0,2,0)),1.f,pos,vel,vertices,rest);
    ExtVolume::updateMass(*body,100.f,50.f,pos);
    const PxU32 n=sim->getNbVertices(),m=coll->getNbVertices();
    if(!n || !m) return false;
    if(self) placeSelfVolume(*body,mode,pos,vel);
    else if(strain && !targets)
        for(PxU32 i=0;i<n;++i) vel[i].x=sleep?.015625f:(pos[i].y-2.f)*.75f;
    ExtVolume::copyToDevice(*body,PxDeformableVolumeDataFlag::eALL,pos,vel,vertices,rest);
    body->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,!self);
    if(stress) body->setDeformableVolumeFlag(PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR,true);
    body->setSolverIterationCounts(8,1);
    const PxU32 frames=sleep?96u:32u;
    const PxU32 header[]={mode,n,m,sim->getNbTetrahedrons(),coll->getNbTetrahedrons(),frames};
    if(std::fwrite(header,sizeof(header),1,out)!=1) return false;
    auto copy=[&](PxVec4* dst,PxVec4* src,PxU32 count)
    {
        if(!src) return false;
        const size_t size=count*sizeof(PxVec4);
        gpu.acquireContext();
        const bool ok=gpu.getCudaContext()->memcpyDtoH(dst,reinterpret_cast<CUdeviceptr>(src),size)==0;
        gpu.releaseContext();
        if(!ok) return false;
        for(PxU32 i=0;i<count;++i)
            if(!dst[i].isFinite()) return false;
        return std::fwrite(dst,size,1,out)==1;
    };
    PxVec4* target=targets?PX_EXT_DEVICE_MEMORY_ALLOC(PxVec4,gpu,n):nullptr;
    if(targets && !target) return false;
    std::vector<PxVec4> original(pos,pos+n);
    auto* filter=mode>=40?createSelfFilter(sdk,*body,(mode&4)!=0):nullptr;
    if(mode>=40 && !filter) return false;
    for(PxU32 frame=0;frame<=frames;++frame)
    {
        if(frame==5) PX_RELEASE(filter);
        if(targets && frame)
        {
            if(frame==1)
            {
                if(strain) body->setDeformableVolumeFlag(PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC,true);
                else body->setDeformableBodyFlag(PxDeformableBodyFlag::eKINEMATIC,true);
            }
            for(PxU32 j=0;j<n;++j)
                pos[j]=PxVec4(original[j].getXYZ()+PxVec3(frame/1024.f,0,0),strain && j%2?1.f:0.f);
            Ext::PxCudaHelpersExt::copyHToD(gpu,target,pos,n);
            if(frame==1 || frame==17) body->setKinematicTargetBufferD(target);
            if(frame==13 || frame==29) body->setKinematicTargetBufferD(nullptr);
        }
        if(sleep && frame==64) body->setWakeCounter(.125f);
        if(sleep && frame==84)
        {
            scene->setGravity(PxVec3(0,-9.8125f,0));
            body->setWakeCounter(.4f);
        }
        PxU32 status=0;
        if(frame && (!scene->simulate(1.f/128.f) || !scene->fetchResults(true,&status) || status)) return false;
        if(frame && reports)
        {
            const auto b=body->getWorldBounds(1.f);
            const float metadata[]={b.minimum.x,b.minimum.y,b.minimum.z,b.maximum.x,b.maximum.y,b.maximum.z,
                                    body->getWakeCounter(),body->isSleeping()?1.f:0.f};
            if(!b.isValid() || b.isEmpty() || !PxIsFinite(metadata[6]) ||
               std::fwrite(metadata,sizeof(metadata),1,reports)!=1) return false;
        }
        if(!copy(pos,body->getSimPositionInvMassBufferD(),n) ||
           !copy(vel,body->getSimVelocityBufferD(),n) ||
           !copy(vertices,body->getPositionInvMassBufferD(),m) ||
           !copy(rest,body->getRestPositionBufferD(),m)) return false;
    }
    std::printf("mode %u sim %u/%u collision %u/%u vy %.9g\n",mode,n,header[3],m,header[4],vel[0].y);
    PX_EXT_PINNED_MEMORY_FREE(gpu,pos);
    PX_EXT_PINNED_MEMORY_FREE(gpu,vel);
    PX_EXT_PINNED_MEMORY_FREE(gpu,vertices);
    PX_EXT_PINNED_MEMORY_FREE(gpu,rest);
    body->release();
    if(target) PX_EXT_DEVICE_MEMORY_FREE(gpu,target);
    shape->release();
    mat->release();
    asset->release();
    scene->release();
    return true;
}
}
int main(int argc,char** argv)
{
    const bool grid=argc==4 && (std::strcmp(argv[2],"--grid")==0 || std::strcmp(argv[2],"--grid-stress")==0);
    const bool stress=argc==4 && (std::strcmp(argv[2],"--stress")==0 || std::strcmp(argv[2],"--grid-stress")==0);
    const bool extended=stress || ((argc==3 || argc==4) && std::strcmp(argv[2],"--extended")==0);
    const bool sleep=argc==3 && std::strcmp(argv[2],"--sleep")==0;
    const bool targets=argc==3 && std::strcmp(argv[2],"--targets")==0;
    const bool filters=argc==4 && std::strcmp(argv[2],"--filters")==0;
    const bool self=argc==4 && std::strcmp(argv[2],"--self")==0;
    if(argc!=2 && !filters && !self && !grid && !extended && !sleep && !targets) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback error;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,error);
    if(!foundation) return 1;
    Hook hook;
    PxSetPhysXGpuLoadHook(&hook);
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    FILE* out=nullptr;
    bool ok=physics && context && context->contextIsValid() && cpu && !fopen_s(&out,argv[1],"wb");
    FILE* reports=nullptr;
    if(argc==4 && fopen_s(&reports,argv[3],"wb")) ok=false;
    if(filters)
    {
        for(PxU32 i=40;ok && i<=46;i+=2) ok=run(*physics,*context,*cpu,i,out,reports,false,false,false);
    }
    else if(self)
    {
        for(PxU32 i=32;ok && i<=38;i+=2) ok=run(*physics,*context,*cpu,i,out,reports,false,false,false);
    }
    else if(grid)
    {
        for(PxU32 i=28;ok && i<=30;i+=2) ok=run(*physics,*context,*cpu,i,out,reports,false,false,stress);
    }
    else for(PxU32 i=0;ok && i<(extended?24u:8u);++i)
        ok=run(*physics,*context,*cpu,i,out,sleep || targets?out:reports,sleep,targets,stress);
    if(reports && std::fclose(reports)) ok=false;
    if(out && std::fclose(out)) ok=false;
    if(cpu) cpu->release();
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}
