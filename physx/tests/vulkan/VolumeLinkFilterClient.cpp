// SPDX-License-Identifier: Apache-2.0
#include "VolumeLinkContactShared.h"

namespace {
enum : PxU32 { Root=2048, Child=4096, Dynamic=8192, Duplicate=16384 };

struct Mask
{
    PxDeformableElementFilter* value=nullptr;
    PxU32 side=0;
    ~Mask() { PX_RELEASE(value); }
    bool matches(PxDeformableVolume* volume,PxRigidActor* body) const
    {
        PxActor *a=nullptr,*b=nullptr;
        value->getActors(a,b);
        return (side?b:a)==volume && (side?a:b)==body;
    }
    bool create(PxPhysics& sdk,World& w,PxRigidActor* body,PxU32 order)
    {
        if(!body) return false;
        side=order;
        PxDeformableElementFilterData d;
        d.actor[side]=w.volume;
        d.actor[1-side]=body;
        const PxU32 size[]={1,0},index[]={0,0};
        d.groupElementCounts[side]={size,8,1};
        d.groupElementIndices[side]={index,8,1};
        value=sdk.createDeformableElementFilter(d);
        return value && matches(w.volume,body);
    }
};

bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=contactFilter;
    desc.gravity=PxVec3(0,-1,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    World w;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    w.scene=sdk.createScene(desc);
    w.volume=sdk.createDeformableVolume(ctx);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,ctx);
    w.volume=PxCreateVulkanDeformableVolume(sdk,ctx);
#endif
    Snapshot s;
    if(!w.scene || !w.volume || !setupContacts(sdk,w,s,mode) || !s.transfer(ctx,w,true)) return false;
#ifdef TEST_FEM_LINK_MULTI_HIT
    if(!addSecondHit(sdk,*(mode&4?w.child:w.root),*w.contact)) return false;
#endif
    PxRigidActor* bodies[]={w.root,w.child,w.rigid};
    Mask mask[3],duplicate[3];
    for(PxU32 i=0;i<3;++i)
    {
        if(!(mode&(Root<<i))) continue;
        if(!mask[i].create(sdk,w,bodies[i],mode&1)) return false;
        if((mode&Duplicate) && !duplicate[i].create(sdk,w,bodies[i],1-(mode&1))) return false;
    }
#ifdef TEST_VULKAN_REBIND
    w.scene->removeArticulation(*w.tree);
    if(w.rigid) w.scene->removeActor(*w.rigid);
    w.scene->removeActor(*w.volume);
    if((mode&1) && !w.scene->addActor(*w.volume)) return false;
    if(w.rigid && !w.scene->addActor(*w.rigid)) return false;
    if(!w.scene->addArticulation(*w.tree)) return false;
    w.tree->setRootLinearVelocity(PxVec3(0,.25f,0));
    if(!(mode&1) && !w.scene->addActor(*w.volume)) return false;
#endif
    // An unmasked sibling or dynamic must still hit the tetrahedron.
    const PxU32 hits=((mode&128)?Root|Child:(mode&4)?Child:Root)|((mode&256)?Dynamic:0);
    // The separate dynamic may already rebound during TGS. Its impact
    // produces a nonuniform velocity even when all vertices fall.
    const auto check=(mode&hits)==hits?ContactCheck::UniformFall:ContactCheck::LocalImpact;
    for(PxU32 frame=0;frame<16;++frame)
    {
        if(frame==1) for(auto& item:duplicate) PX_RELEASE(item.value);
        if(frame==2) for(auto& item:mask) PX_RELEASE(item.value);
        if(!simulate(w,ctx,s,trace,frame,mode,check)) return false;
    }
#ifdef TEST_VULKAN_REBIND
    for(PxU32 i=0;i<3;++i)
        if(bodies[i] && !mask[i].create(sdk,w,bodies[i],mode&1)) return false;
    if(mode&1)
    {
        PX_RELEASE(w.volume);
        for(PxU32 i=0;i<3;++i)
            if(bodies[i] && !mask[i].matches(nullptr,bodies[i])) return false;
    }
    PX_RELEASE(w.tree);
    if(!mask[0].matches(w.volume,nullptr) || !mask[1].matches(w.volume,nullptr)) return false;
    if(w.rigid)
    {
        if(!mask[2].matches(w.volume,w.rigid)) return false;
        PX_RELEASE(w.rigid);
        if(!mask[2].matches(w.volume,nullptr)) return false;
    }
    PX_RELEASE(w.volume);
    for(auto& item:mask)
        if(item.value && !item.matches(nullptr,nullptr)) return false;
#endif
    return true;
}
}

int main(int argc,char** argv)
{
#ifdef TEST_FEM_LINK_MULTI_HIT
    const PxU32 modes[]={2,3,6,7,2|Root,3|Root,6|Child,7|Child};
    return sceneTraceMain(argc,argv,"VolumeLinkMultiHit",modes,run);
#else
    const PxU32 modes[]={
        2|Root,3|Root,6|Child,7|Child,6|Root,7|Root,
        130|Root,131|Root,130|Child,131|Child,130|Child|Root,131|Child|Root,
        278|Dynamic,279|Dynamic,278|Child,279|Child,278|Child|Dynamic,279|Child|Dynamic,
        6|Child|Duplicate,7|Child|Duplicate,278|Child|Dynamic|Duplicate,279|Child|Dynamic|Duplicate
    };
    return sceneTraceMain(argc,argv,"VolumeLinkFilter",modes,run);
#endif
}
