// SPDX-License-Identifier: Apache-2.0
#include "SurfaceLinkCases.h"

namespace {
static PxDeformableElementFilter* makeMask(PxPhysics& sdk,PxDeformableSurface& cloth,PxRigidActor& rigid,PxU32 side)
{
    PxDeformableElementFilterData d;
    d.actor[side]=&cloth;
    d.actor[1-side]=&rigid;
    const PxU32 index[]={0,0},size[]={1,0};
    d.groupElementCounts[side]={size,8,1};
    d.groupElementIndices[side]={index,8,1};
    return sdk.createDeformableElementFilter(d);
}

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    setupPinnedSurfaceScene(desc,mode,6);
    if(mode&1024) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.surface=sdk.createDeformableSurface(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.surface=PxCreateVulkanDeformableSurface(sdk,ctx);
#endif
    Snapshot s,other;
    if(!w.scene || !w.surface || !setup(sdk,w,s,mode) || !s.transfer(ctx,*w.surface,true)) return false;
    if(mode&SecondSurface)
    {
#ifdef TEST_CUDA
        w.other=sdk.createDeformableSurface(ctx);
#else
        w.other=PxCreateVulkanDeformableSurface(sdk,ctx);
#endif
        // Compare identical uploaded positions with and without the same
        // translation baked into the mesh used to seed the initial bounds.
#ifdef TEST_SURFACE_LINK_UPLOAD
        if(!w.other || !setupPinnedSurface(sdk,*w.other,*w.scene,0,other.surface,6)) return false;
        for(PxU32 i=0;i<3;++i)
        {
            other.surface[i].x+=1.5f;
            other.surface[i+6].x+=1.5f;
        }
#else
        if(!w.other || !setupPinnedSurface(sdk,*w.other,*w.scene,0,other.surface,6,1.5f)) return false;
#endif
        if(!other.transfer(ctx,*w.other,true)) return false;
    }
    const auto start=w.rigid?w.rigid->getGlobalPose():PxTransform(PxIdentity);
    auto* target=(mode&4)?w.child:w.root;
#ifdef TEST_FEM_LINK_MULTI_HIT
    if(!addSecondHit(sdk,*target,*w.contact)) return false;
#endif
    if(mode&2048)
    {
        w.mask=makeMask(sdk,*w.surface,*target,mode&1);
        if(!w.mask) return false;
        if(mode&4096)
        {
            w.duplicate=makeMask(sdk,*w.surface,*target,1-(mode&1));
            if(!w.duplicate) return false;
        }
#ifdef TEST_VULKAN_REBIND
        w.scene->removeArticulation(*w.tree);
        w.scene->removeActor(*w.surface);
        if((mode&1) && !w.scene->addActor(*w.surface)) return false;
        if(!w.scene->addArticulation(*w.tree)) return false;
        w.tree->setRootLinearVelocity(PxVec3(0,0,.25f));
        if(!(mode&1) && !w.scene->addActor(*w.surface)) return false;
#endif
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==1) PX_RELEASE(w.duplicate);
        if(frame==2) PX_RELEASE(w.mask);
        if(mode&Kinematic)
        {
            const float offset=float(frame<8?frame+1:15-frame)*.001953125f;
            w.rigid->setKinematicTarget(PxTransform(start.p+PxVec3(0,0,offset)));
        }
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,*w.surface,false) || !s.report(*w.surface)) return false;
        if(!frame)
            std::printf("Mode %u first vz link %.9g surface %.9g\n",mode,target->getLinearVelocity().z,s.surface[3].z);
        if(!trace.compare(s.surface,9,frame,"surface") || !trace.compare(s.reports,2,frame,"reports") ||
           !compareLinkBodies(w,trace,frame)) return false;
        if(w.other)
        {
            if(!other.transfer(ctx,*w.other,false) || !other.report(*w.other) ||
               !trace.compare(other.surface,9,frame,"other") || !trace.compare(other.reports,2,frame,"other reports")) return false;
            if(!frame) std::printf("Second surface first vz %.9g\n",other.surface[3].z);
        }
        if(w.tip)
        {
            const auto pose=w.tip->getGlobalPose();
            const PxVec4 values[]={PxVec4(pose.p,0),PxVec4(pose.q.x,pose.q.y,pose.q.z,pose.q.w),
                                   PxVec4(w.tip->getLinearVelocity(),0),PxVec4(w.tip->getAngularVelocity(),0)};
            if(!trace.compare(values,4,frame,"tip")) return false;
            if(!frame) std::printf("Third link first vz %.9g\n",w.tip->getLinearVelocity().z);
        }
    }
#ifdef TEST_VULKAN_REBIND
    if(mode&2048)
    {
        w.mask=makeMask(sdk,*w.surface,*target,mode&1);
        if(!w.mask) return false;
        auto matches=[&](PxActor* body)
        {
            PxActor *a=nullptr,*b=nullptr;
            w.mask->getActors(a,b);
            return (mode&1?b:a)==w.surface && (mode&1?a:b)==body;
        };
        if(!matches(target)) return false;
        if(mode&1)
        {
            PX_RELEASE(w.surface);
            if(!matches(target)) return false;
        }
        PX_RELEASE(w.tree);
        if(!matches(nullptr)) return false;
        PX_RELEASE(w.surface);
        if(!matches(nullptr)) return false;
    }
#endif
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_FEM_LINK_MULTI_HIT
    const PxU32 modes[]={2,3,6,7,2050,2051,2054,2055};
    return sceneTraceMain(argc,argv,"SurfaceLinkMultiHit",modes,run);
#elif defined(TEST_SURFACE_LINK_MULTI)
    const PxU32 modes[]={SharedVertex|130,SharedVertex|131,SharedVertex|2178,SharedVertex|2179,
                         SharedVertex|2182,SharedVertex|2183,SecondSurface|2,SecondSurface|3,
                         SecondSurface|10,SecondSurface|11,SecondSurface|2050,SecondSurface|2051,
                         Kinematic|274,Kinematic|275,Kinematic|82,Kinematic|83,
                         ThirdLink|DisableSelf|130,ThirdLink|DisableSelf|131,ThirdLink|130,ThirdLink|131};
    return sceneTraceMain(argc,argv,"SurfaceLinkMulti",modes,run);
#else
    const PxU32 modes[]={0,1,2,3,6,7,14,15,38,39,46,47,18,19,82,83,130,131,274,275,518,519,642,643,
                         1031,1039,2050,2051,2054,2055,2178,2179,2182,2183,6150,6151};
    return sceneTraceMain(argc,argv,"SurfaceLinkContact",modes,run);
#endif
}
