// SPDX-License-Identifier: Apache-2.0
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable:4505)
#endif
#include "VolumeLinkShared.h"

#ifndef TEST_CUDA
#include <PxVulkanDeformableSurface.h>
#endif
#include "SurfacePinCases.h"
#include "FemParticleLinkShared.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

namespace {
enum Kind { VolumeParticle, SurfaceParticle, Surfaces, SurfaceVolume, SurfaceStatic, SurfaceDynamic };
enum Policy { Enable, Disable, Kill, Untracked };
struct Filter final : PxSimulationFilterCallback
{
    PxU64 id=0;
    PxU32 policy=0,found=0,lost=0,removed=0,changes=0,calls=0;
    const PxActor* actors[2]={};
    const PxShape* shapes[2]={};
    bool valid=true,pending=false;
    static PxFilterFlags shader(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                                PxPairFlags& flags,const void*,PxU32)
    {
        flags=PxPairFlag::eCONTACT_DEFAULT;
        return PxFilterFlag::eCALLBACK;
    }
    PxFilterFlags pairFound(PxU64 pairID,PxFilterObjectAttributes a,PxFilterData,const PxActor* x,const PxShape* s,
                            PxFilterObjectAttributes b,PxFilterData,const PxActor* y,const PxShape* t,
                            PxPairFlags& flags) override
    {
        const unsigned i=(x==actors[0])?0:1;
        valid&=x==actors[i] && y==actors[1-i] && s==shapes[i] && t==shapes[1-i] &&
               PxU32(PxGetFilterObjectType(a))==PxU32(x->getType()) &&
               PxU32(PxGetFilterObjectType(b))==PxU32(y->getType()) &&
               flags==PxPairFlag::eCONTACT_DEFAULT;
        ++found;
        id=pairID;
        std::printf("Found %llu attributes %u %u shapes %u %u valid %u\n",id,a,b,unsigned(s!=nullptr),
                    unsigned(t!=nullptr),unsigned(valid));
        if(policy==Kill) return PxFilterFlag::eNOTIFY|PxFilterFlag::eKILL;
        if(policy==Untracked) return PxFilterFlag::eDEFAULT;
        if(policy==Enable) return PxFilterFlag::eNOTIFY|PxFilterFlag::eSUPPRESS;
        return PxFilterFlag::eNOTIFY;
    }
    void pairLost(PxU64 pairID,PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,PxFilterData,
                  bool objectRemoved) override
    {
        valid&=pairID==id;
        ++lost;
        removed+=objectRemoved;
    }
    bool statusChange(PxU64& pairID,PxPairFlags& flags,PxFilterFlags& filter) override
    {
        ++calls;
        if(!pending || !found || lost) return false;
        pending=false;
        ++changes;
        pairID=id;
        flags=PxPairFlag::eCONTACT_DEFAULT;
        filter=PxFilterFlag::eNOTIFY;
        if(policy==Disable) filter|=PxFilterFlag::eSUPPRESS;
        return true;
    }
    bool finish() const
    {
        std::printf("Events found %u lost %u removed %u changed %u status %u\n",found,lost,removed,changes,calls);
        return valid && found==1 && lost==PxU32(policy!=Untracked) && changes==PxU32(policy<=Disable) &&
               (policy!=Kill || removed==0) && calls==4+changes;
    }
};

struct Cloth
{
    PxDeformableSurface* actor=nullptr;
    PxVec4 state[9];
    ~Cloth() { PX_RELEASE(actor); }
};
bool transfer(Context& context,PxDeformableSurface& actor,PxVec4* state,bool upload)
{
    const auto all=PxDeformableSurfaceDataFlag::eALL;
#ifdef TEST_CUDA
    context.acquireContext();
    auto* cuda=context.getCudaContext();
    PxVec4* fields[]={actor.getPositionInvMassBufferD(),actor.getVelocityBufferD(),actor.getRestPositionBufferD()};
    bool ok=true;
    for(PxU32 i=0;i<3;++i)
    {
        const auto device=reinterpret_cast<CUdeviceptr>(fields[i]);
        auto* host=state+3*i;
        ok&=(upload?cuda->memcpyHtoD(device,host,48):cuda->memcpyDtoH(host,device,48))==0;
    }
    context.releaseContext();
    if(upload && ok) actor.markDirty(all);
    return ok;
#else
    PX_UNUSED(context);
    PxVulkanSurfaceHostData data={state,state+3,state+6,3};
    return upload?PxUploadVulkanSurfaceData(actor,data,all):PxDownloadVulkanSurfaceData(actor,data,all);
#endif
}


bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    const PxU32 kind=(mode%32)/4;
    Filter cb;
    cb.policy=mode%4;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.filterShader=Filter::shader;
    desc.filterCallback=&cb;
    desc.gravity=PxVec3(0.f);
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=(mode&32)?PxSolverType::ePGS:PxSolverType::eTGS;
    World w;
    struct Rigid
    {
        PxRigidActor* actor=nullptr;
        ~Rigid() { PX_RELEASE(actor); }
    } rigid;
    Cloth cloth[2];
    Snapshot snapshot;
    Cloud cloud;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
#endif
    if(!w.scene) return false;
    const bool volume=kind==VolumeParticle || kind==SurfaceVolume;
    const bool particle=kind==VolumeParticle || kind==SurfaceParticle;
    const PxU32 surfaces=kind==Surfaces?2u:kind==VolumeParticle?0u:1u;
    if(volume)
    {
#ifdef TEST_CUDA
        w.volume=sdk.createDeformableVolume(ctx);
#else
        w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
        if(!w.volume || !makeVolume(sdk,w,snapshot,0) || !snapshot.transfer(ctx,w,true)) return false;
        cb.actors[0]=w.volume;
        cb.shapes[0]=w.volume->getShape();
    }
    for(PxU32 i=0;i<surfaces;++i)
    {
        auto& c=cloth[i];
#ifdef TEST_CUDA
        c.actor=sdk.createDeformableSurface(ctx);
#else
        c.actor=PxCreateVulkanDeformableSurface(sdk,ctx);
#endif
        if(!c.actor || !setupPinnedSurface(sdk,*c.actor,*w.scene,0,c.state,6)) return false;
        if(mode&64) c.actor->setNbCollisionPairUpdatesPerTimestep(1);
        if(i || volume) for(PxU32 j=0;j<3;++j)
        {
            c.state[j].x+=.25f;
            c.state[j].y+=.25f;
            c.state[j].z=-.03125f;
            c.state[3+j].z=.125f;
        }
        if(!transfer(ctx,*c.actor,c.state,true)) return false;
        cb.actors[i+unsigned(volume)]=c.actor;
        cb.shapes[i+unsigned(volume)]=c.actor->getShape();
    }
    if(particle)
    {
        if(!cloud.init(sdk,*w.scene,ctx,2,0,!volume)) return false;
        cb.actors[1]=cloud.system;
    }
    if(kind==SurfaceStatic || kind==SurfaceDynamic)
    {
        w.contact=sdk.createMaterial(0,0,0);
        const PxTransform pose(PxVec3(.25f,.25f,-.125f));
        if(kind==SurfaceStatic) rigid.actor=sdk.createRigidStatic(pose);
        else rigid.actor=sdk.createRigidDynamic(pose);
        if(!rigid.actor || !w.contact) return false;
        cb.actors[1]=rigid.actor;
        cb.shapes[1]=PxRigidActorExt::createExclusiveShape(*rigid.actor,PxSphereGeometry(.125f),*w.contact);
        if(!cb.shapes[1] || !w.scene->addActor(*rigid.actor)) return false;
    }
    for(PxU32 frame=0;frame<4;++frame)
    {
        cb.pending=frame==1 && cb.policy<=Disable;
        PxU32 status=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true,&status) || status) return false;
        if(particle) w.scene->fetchResultsParticleSystem();
        if(volume && (!snapshot.transfer(ctx,w,false) || !snapshot.report(w) ||
           !trace.compare(snapshot.volume,16,frame,"volume") || !trace.compare(snapshot.reports,2,frame,"reports"))) return false;
        for(PxU32 i=0;i<surfaces;++i)
            if(!transfer(ctx,*cloth[i].actor,cloth[i].state,false) ||
               !trace.compare(cloth[i].state,9,frame,"surface")) return false;
        if(particle && (!transfer(ctx,*cloud.buffer,cloud.data,false) ||
           !trace.compare(cloud.data.position,count,frame,"position") ||
           !trace.compare(cloud.data.velocity,count,frame,"velocity"))) return false;
        if(kind==SurfaceDynamic)
        {
            auto& body=*static_cast<PxRigidDynamic*>(rigid.actor);
            const PxVec4 motion[]={PxVec4(body.getGlobalPose().p,0),PxVec4(body.getLinearVelocity(),0)};
            if(!trace.compare(motion,2,frame,"dynamic")) return false;
        }
        const PxVec4 events(float(cb.found),float(cb.lost),float(cb.changes),float(cb.calls));
        if(!trace.compare(&events,1,frame,"events")) return false;
    }
    if(particle) w.scene->removeActor(*cloud.system);
    else w.scene->removeActor(*cloth[0].actor);
    const PxVec4 events(float(cb.found),float(cb.lost),float(cb.changes),float(cb.removed));
    return trace.compare(&events,1,4,"removed") && cb.finish();
}
}

int main(int argc,char** argv)
{
#ifdef TEST_FEM_FILTER_UPDATES
    // The same four callback policies on two surfaces in PGS and TGS,
    // with adaptive updates and one forced pair refresh per step.
    const PxU32 modes[]={8,9,10,11,40,41,42,43,72,73,74,75,104,105,106,107};
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23};
#endif
    return sceneTraceMain(argc,argv,"FemFilterCallback",modes,run);
}
