// SPDX-License-Identifier: Apache-2.0
#include "FemLinkShared.h"
#ifndef TEST_CUDA
#include <PxVulkanDeformableSurface.h>
#endif

namespace {
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    return PxFilterFlag::eSUPPRESS;
}

struct World
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    PxArticulationLink *root=nullptr,*child=nullptr;
    PxRigidDynamic* rigid=nullptr;
    PxDeformableAttachment *anchor=nullptr,*second=nullptr;
    PxDeformableSurface* surface=nullptr;
    PxTriangleMesh* asset=nullptr;
    PxDeformableSurfaceMaterial* material=nullptr;
    PxShape* shape=nullptr;
    ~World()
    {
        PX_RELEASE(second);
        PX_RELEASE(anchor);
        PX_RELEASE(rigid);
        PX_RELEASE(tree);
        PX_RELEASE(surface);
        PX_RELEASE(shape);
        PX_RELEASE(material);
        PX_RELEASE(asset);
        PX_RELEASE(scene);
    }
};
using V=PxDeformableSurfaceDataFlag;
struct Snapshot
{
    PxVec4 surface[9],reports[2];
    bool transfer(Context& ctx,World& w,bool upload)
    {
#ifdef TEST_CUDA
        PxScopedCudaLock lock(ctx);
        auto copy=[&](PxVec4* device,PxVec4* host,PxU32 n)
        {
            const auto addr=reinterpret_cast<CUdeviceptr>(device);
            auto* driver=ctx.getCudaContext();
            return device && !(upload?driver->memcpyHtoD(addr,host,n*16):driver->memcpyDtoH(host,addr,n*16));
        };
        if(!copy(w.surface->getPositionInvMassBufferD(),surface,3) ||
           !copy(w.surface->getVelocityBufferD(),surface+3,3) ||
           !copy(w.surface->getRestPositionBufferD(),surface+6,3)) return false;
        if(upload) w.surface->markDirty(V::eALL);
        return true;
#else
        PX_UNUSED(ctx);
        PxVulkanSurfaceHostData v={surface,surface+3,surface+6,3};
        if(upload) return PxUploadVulkanSurfaceData(*w.surface,v,V::eALL);
        return PxDownloadVulkanSurfaceData(*w.surface,v,V::eALL);
#endif
    }
    bool report(World& w)
    {
        const auto b=w.surface->getWorldBounds(1.f);
        if(!b.isValid() || b.isEmpty()) return false;
        reports[0]=PxVec4(b.minimum,w.surface->getWakeCounter());
        reports[1]=PxVec4(b.maximum,w.surface->isSleeping()?1.f:0.f);
        return true;
    }
};
static_assert(sizeof(Snapshot)==11*16,"Canonical body state");

bool setup(PxPhysics& sdk,World& w,Snapshot& s,PxU32 mode)
{
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    const PxVec3 p[]={{0,0,0},{1,0,0},{0,1,0}};
    const PxU32 ids[]={0,1,2};
    PxTriangleMeshDesc t;
    t.points.data=p; t.points.stride=sizeof(PxVec3); t.points.count=3;
    t.triangles.data=ids; t.triangles.stride=12; t.triangles.count=1;
    params.meshPreprocessParams|=PxMeshPreprocessingFlag::eENABLE_VERT_MAPPING;
    auto* asset=w.asset=PxCreateTriangleMesh(params,t,insert);
    auto* sm=w.material=sdk.createDeformableSurfaceMaterial(1024.f,.25f,0,.03125f);
    const auto flags=PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE;
    auto* shape=w.shape=asset && sm?sdk.createShape(PxTriangleMeshGeometry(asset),&sm,1,true,flags):nullptr;
    if(!shape || !w.surface->attachShape(*shape)) return false;
    w.surface->setLinearDamping(0);

    if(!w.scene->addActor(*w.surface)) return false;
    w.surface->setSolverIterationCounts(4,1);
    w.surface->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,true);
    if(!makeAttachmentTree(sdk,w,mode)) return false;
    for(PxU32 i=0;i<3;++i)
    {
        s.surface[i]=PxVec4(p[i],1);
        s.surface[i+3]=PxVec4(PxZero);
        s.surface[i+6]=PxVec4(p[i],0);
    }
    return true;
}

PxDeformableAttachment* attach(PxPhysics& sdk,World& w,PxRigidActor* actor,bool triangle,bool reverse,PxU32 vertex)
{
    const PxU32 a=reverse?1u:0u,b=1-a;
    const PxVec4 weights(.5f,.25f,.25f,0);
    const PxVec3 point=triangle?PxVec3(.25f,.25f,0):vertex?PxVec3(1,0,0):PxVec3(PxZero);
    const PxVec4 local(actor->getGlobalPose().transformInv(point),0);
    PxDeformableAttachmentData d;
    d.actor[a]=w.surface;
    d.actor[b]=actor;
    d.type[a]=triangle?PxDeformableAttachmentTargetType::eTRIANGLE:PxDeformableAttachmentTargetType::eVERTEX;
    d.type[b]=PxDeformableAttachmentTargetType::eRIGID;
    d.indices[a]={&vertex,4,1};
    if(triangle) d.coords[a]={&weights,16,1};
    d.coords[b]={&local,16,1};
    return sdk.createDeformableAttachment(d);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.surface=sdk.createDeformableSurface(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.surface=PxCreateVulkanDeformableSurface(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.surface || !setup(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
    return exerciseAnchors(sdk,w,w.surface,mode,attach,[&](PxU32 frame){
        auto* target=mode&4?w.child:w.root;
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,w,false) || !s.report(w)) return false;
        if(!frame)
        {
            std::printf("Mode %u first vy link %.9g surface %.9g\n",mode,target->getLinearVelocity().y,s.surface[3].y);
            if((mode&2) && !(s.surface[3].y>0.f)) return false;
        }
        if(!trace.compare(s.surface,9,frame,"surface") || !trace.compare(s.reports,2,frame,"reports")) return false;
        return compareLinkBodies(w,trace,frame);
    });
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={0,1,2,3,6,7,14,15,30,31,46,47};
    return linkMain(argc,argv,"SurfaceLink",modes,run);
}
