// SPDX-License-Identifier: Apache-2.0
#include "SurfaceLinkCases.h"
#include "SurfaceLinkAnchor.h"
#include "FemParticleLinkShared.h"

namespace {
struct Pins
{
    PxDeformableAttachment *link=nullptr,*body=nullptr;
    ~Pins() { PX_RELEASE(body); PX_RELEASE(link); }
};

// Bit 1 enables particle contacts. The cloth remains in contact with the
// tree in both controls. Bit 6 adds a second system. Bits 11 and 12 select
// a live attachment and triangle coordinates. A dynamic sphere also pins
// vertex 1 when attachments are enabled.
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
    Snapshot s;
    const PxU32 contactMode=(mode&~64u)|2u;
    if(!w.scene || !w.surface || !setup(sdk,w,s,contactMode) || !s.transfer(ctx,*w.surface,true)) return false;
    Cloud particles[2];
    const PxU32 systems=(mode&64)?2:1;
    for(PxU32 i=0;i<systems;++i)
        if(!particles[i].init(sdk,*w.scene,ctx,mode,i,true)) return false;
    Pins pins;
    if(mode&2048)
    {
        auto* target=mode&4?w.child:w.root;
        pins.link=attachSurfaceLink(sdk,w,target,(mode&4096)!=0,(mode&4)!=0,0);
        if(!pins.link) return false;
        if(w.rigid)
        {
            pins.body=attachSurfaceLink(sdk,w,w.rigid,false,false,1);
            if(!pins.body) return false;
        }
    }
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==4 && pins.link) pins.link->updatePose(PxTransform(PxVec3(.0078125f,0,0)));
        if(frame==12) PX_RELEASE(pins.link);
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status ||
           !s.transfer(ctx,*w.surface,false) || !s.report(*w.surface)) return false;
        w.scene->fetchResultsParticleSystem();
        if(!trace.compare(s.surface,9,frame,"surface") || !trace.compare(s.reports,2,frame,"reports") ||
           !compareLinkBodies(w,trace,frame)) return false;
        if(!frame)
            std::printf("Mode %u first vz root %.9g child %.9g cloth %.9g\n",mode,w.root->getLinearVelocity().z,
                        w.child->getLinearVelocity().z,s.surface[3].z);
        for(PxU32 i=0;i<systems;++i)
        {
            auto& cloud=particles[i];
            auto& data=cloud.data;
            if(!transfer(ctx,*cloud.buffer,data,false) ||
               !trace.compare(data.position,count,frame,"position") ||
               !trace.compare(data.velocity,count,frame,"velocity")) return false;
            if(!frame)
                std::printf("System %u particle vz %.9g %.9g\n",i,data.velocity[0].z,data.velocity[1].z);
        }
    }
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_PARTICLE_GRID
    const PxU32 modes[]={2,3,66,67,274,275,338,339};
#else
    const PxU32 modes[]={0,1,2,3,6,7,14,15,38,39,70,71,274,275,342,343,130,131,
                         2050,2051,2054,2055,6150,6151,6422,6423,6486,6487};
#endif
    return sceneTraceMain(argc,argv,"SurfaceParticleLink",modes,run);
}
