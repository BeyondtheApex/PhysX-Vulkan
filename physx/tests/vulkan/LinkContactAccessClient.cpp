// SPDX-License-Identifier: Apache-2.0
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include "RegressionAllocation.h"
#endif

namespace {
using Pair=PxGpuContactPair;
constexpr PxU32 capacity=8;
struct Data
{
#ifdef TEST_CUDA
    using C=Ext::PxCudaHelpersExt;
    Context* ctx=nullptr;
    PxU32* size=nullptr;
    Pair* pairs=nullptr;
    ~Data()
    {
        if(pairs) C::freeDeviceBuffer(*ctx,pairs);
        if(size) C::freeDeviceBuffer(*ctx,size);
    }
#else
    RegressionAllocation io,indices;
#endif
    bool init(Context& gpu)
    {
#ifdef TEST_CUDA
        ctx=&gpu;
        size=C::allocDeviceBuffer<PxU32>(gpu,1);
        pairs=C::allocDeviceBuffer<Pair>(gpu,capacity);
        return size && pairs;
#else
        return io.init(PxGetVulkanDevice(gpu),8192,true) && indices.init(PxGetVulkanDevice(gpu),4,true);
#endif
    }
    bool pose(PxScene& scene,Context& gpu,PxU32 tree,PxTransform* links)
    {
#ifdef TEST_CUDA
        C::copyHToD(gpu,size,&tree,1);
        {
            PxScopedCudaLock lock(gpu);
            if(gpu.getCudaContext()->streamSynchronize(nullptr)) return false;
        }
        if(!scene.getDirectGPUAPI().getArticulationData(pairs,size,PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE,1))
            return false;
        C::copyDToH(gpu,links,reinterpret_cast<PxTransform*>(pairs),2);
#else
        std::memcpy(indices.mapped,&tree,4);
        PxVulkanArticulationRead r;
        r.indices=indices.buffer;
        r.indexBytes=4;
        r.data=io.buffer;
        r.dataBytes=8192;
        r.count=1;
        r.type=PxArticulationGPUAPIReadType::eLINK_GLOBAL_POSE;
        if(!PxGetVulkanArticulationData(scene,gpu,r)) return false;
        std::memcpy(links,io.mapped,2*sizeof(PxTransform));
#endif
        return true;
    }
    bool read(PxScene& scene,Context& gpu,PxU32& count,Pair* out,bool include)
    {
#ifdef TEST_CUDA
        PX_UNUSED(include);
        // 5.9.1 only initializes the output count when GPU managers
        // exist. An all-callback scene has no GPU narrow-phase pairs.
        PxU32 initial=0;
        C::copyHToD(gpu,size,&initial,1);
        if(!scene.getDirectGPUAPI().copyContactData(pairs,size,capacity)) return false;
        C::copyDToH(gpu,&count,size,1);
        if(count>capacity) return false;
        if(count) C::copyDToH(gpu,out,pairs,count);
#else
        PxVulkanContactRead r;
        r.data=io.buffer;
        r.dataBytes=8192;
        r.maxPairs=capacity;
        r.includeModified=include;
        if(!PxCopyVulkanContactData(scene,gpu,r)) return false;
        const auto* h=static_cast<const PxVulkanContactHeader*>(io.mapped);
        count=h->pairCount;
        if(h->status || count>capacity || h->requiredBytes>r.dataBytes) return false;
        const auto* in=reinterpret_cast<const PxVulkanContactPair*>(h+1);
        for(PxU32 i=0;i<count;++i)
        {
            out[i].nodeIndex0=PxNodeIndex(in[i].nodeIndex0);
            out[i].nodeIndex1=PxNodeIndex(in[i].nodeIndex1);
            out[i].actor0=reinterpret_cast<PxActor*>(size_t(in[i].actor0));
            out[i].actor1=reinterpret_cast<PxActor*>(size_t(in[i].actor1));
            out[i].nbContacts=in[i].nbContacts;
            out[i].nbPatches=in[i].nbPatches;
            out[i].transformCacheRef0=in[i].transformCacheRef0;
            out[i].transformCacheRef1=in[i].transformCacheRef1;
        }
#endif
        return true;
    }
};
PxFilterFlags filter(PxFilterObjectAttributes,PxFilterData a,PxFilterObjectAttributes,PxFilterData b,
                     PxPairFlags& flags,const void*,PxU32)
{
    flags=PxPairFlag::eCONTACT_DEFAULT;
    if(a.word0 || b.word0) flags|=PxPairFlag::eMODIFY_CONTACTS;
    return {};
}
struct World:PxContactModifyCallback
{
    PxScene* scene=nullptr;
    PxArticulationReducedCoordinate* tree=nullptr;
    PxArticulationReducedCoordinate* second=nullptr;
    PxRigidDynamic* pad=nullptr;
    PxRigidActor* other=nullptr;
    PxArticulationLink* link=nullptr;
    PxShape* s=nullptr;
    PxShape* side=nullptr;
    PxU32 calls=0;
    bool valid=true;
    float impulse=0;
    PxVec4 observed[3];
    ~World()
    {
        if(second) second->release();
        else PX_RELEASE(other);
        PX_RELEASE(tree); PX_RELEASE(pad); PX_RELEASE(scene);
    }
    void onContactModify(PxContactModifyPair* pairs,PxU32 n) override
    {
        for(PxU32 i=0;i<n;++i)
        {
            const auto& p=pairs[i];
            ++calls;
            if(!p.contacts.size()) { valid=false; continue; }
            impulse=p.contacts.getMaxImpulse(0);
            const PxU32 j=p.shape[0]==s?0:1;
            observed[0]=PxVec4(p.contacts.getPoint(0),p.contacts.getSeparation(0));
            observed[1]=PxVec4(j?-p.contacts.getNormal(0):p.contacts.getNormal(0),float(p.contacts.size()));
            observed[2]=PxVec4(p.transform[j].p-p.transform[1-j].p,p.contacts.getRestitution(0));
            if(p.shape[j]!=s || p.shape[1-j]!=side || p.actor[j]!=link || p.actor[1-j]!=other)
                valid=false;
        }
    }
};
bool run(PxPhysics& sdk,Context& gpu,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
{
    World w;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS|PxSceneFlag::eDISABLE_SLEEPING;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=mode&1?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.cpuDispatcher=&cpu;
    desc.filterShader=filter;
    desc.contactModifyCallback=&w;
    desc.gravity=PxVec3(0);
#ifdef TEST_CUDA
#ifndef TEST_LINK_CONTACT_HOST
    desc.flags|=PxSceneFlag::eENABLE_DIRECT_GPU_API;
#endif
    desc.cudaContextManager=&gpu;
    w.scene=sdk.createScene(desc);
#else
    w.scene=PxCreateVulkanScene(sdk,desc,gpu);
#endif
    if(!w.scene) return false;
    w.pad=sdk.createRigidDynamic(PxTransform(-8.f,0,0));
    if(!w.pad || !w.scene->addActor(*w.pad)) return false;
    auto* tree=w.tree=sdk.createArticulationReducedCoordinate();
    if(!tree) return false;
    auto* root=tree->createLink(nullptr,PxTransform(PxIdentity));
    auto* tip=root?tree->createLink(root,PxTransform(2.f,0,0)):nullptr;
    if(!tip) return false;
    auto* joint=tip->getInboundJoint();
    joint->setJointType(PxArticulationJointType::ePRISMATIC);
    joint->setMotion(PxArticulationAxis::eY,PxArticulationMotion::eFREE);
    joint->setParentPose(PxTransform(2.f,0,0));
    w.link=mode&2?root:tip;
    w.link->setMaxContactImpulse(.375f);
    const PxTransform pose(mode&2?0.f:2.f,-.4921875f,0);
    if(mode&16)
    {
        w.second=sdk.createArticulationReducedCoordinate();
        if(!w.second) return false;
        w.other=w.second->createLink(nullptr,pose);
    }
    else if(mode&4) w.other=sdk.createRigidDynamic(pose);
    else w.other=sdk.createRigidStatic(pose);
    auto* mat=sdk.createMaterial(0,0,0);
    if(!mat || !w.other) return false;
    w.s=PxRigidActorExt::createExclusiveShape(*w.link,PxSphereGeometry(.25f),*mat);
    w.side=PxRigidActorExt::createExclusiveShape(*w.other,PxSphereGeometry(.25f),*mat);
    mat->release();
    if(!w.s || !w.side) return false;
    if(mode&8) w.s->setSimulationFilterData(PxFilterData(1,0,0,0));
    auto addPeer=[&](){return w.second?w.scene->addArticulation(*w.second):w.scene->addActor(*w.other);};
    if(mode&1)
    {
        if(!addPeer() || !w.scene->addArticulation(*tree)) return false;
    }
    else if(!w.scene->addArticulation(*tree) || !addPeer()) return false;
    Data api;
    if(!api.init(gpu)) return false;
    for(PxU32 frame=0;frame<2;++frame)
    {
        w.calls=0;
        if(!w.scene->simulate(1.f/64.f) || !w.scene->fetchResults(true)) return false;
        Pair pairs[capacity];
        PxU32 n=0;
#if !defined(TEST_CUDA) || !defined(TEST_LINK_CONTACT_HOST)
        if(!api.read(*w.scene,gpu,n,pairs,false)) return false;
#endif
        const bool modified=(mode&8)!=0;
        if(n!=PxU32(!modified) || w.calls!=PxU32(modified) || !w.valid ||
           (modified && w.impulse!=.375f)) return false;
        PxVec4 values[4]={PxVec4(float(n),float(w.calls),float(w.valid),w.impulse),
                          PxVec4(0.f),PxVec4(0.f),PxVec4(0.f)};
        if(modified) std::memcpy(values+1,w.observed,sizeof(w.observed));
#ifndef TEST_CUDA
        // CUDA excludes callback pairs. Vulkan can additionally expose
        // their edited contacts. Inspect their complete identities too.
        if(modified && (!api.read(*w.scene,gpu,n,pairs,true) || n!=1)) return false;
#endif
        if(n)
        {
            const auto& p=pairs[0];
            const bool first=p.actor1==w.other;
            const auto* link=first?p.actor0:p.actor1;
            const auto* peer=first?p.actor1:p.actor0;
            const auto a=first?p.nodeIndex0:p.nodeIndex1,b=first?p.nodeIndex1:p.nodeIndex0;
            const auto ref0=first?p.transformCacheRef0:p.transformCacheRef1;
            const auto ref1=first?p.transformCacheRef1:p.transformCacheRef0;
            if(link!=w.link || peer!=w.other || !a.isArticulation() || !a.isValid() ||
               a.articulationLinkId()!=w.link->getLinkIndex() || ref0!=w.s->getGPUIndex() || ref1!=w.side->getGPUIndex() ||
               !p.nbContacts || !p.nbPatches) return false;
            if(w.second)
            {
                if(!b.isArticulation() || !b.isValid() || b.index()==a.index() || b.articulationLinkId()) return false;
            }
            else if(mode&4)
            {
                if(b.isArticulation() || b.index()!=static_cast<PxRigidDynamic*>(w.other)->getGPUIndex()) return false;
            }
            else if(!b.isStaticBody()) return false;
            if(!modified)
            {
                values[1]=PxVec4(float(a.index()),float(a.linkData()),b.isStaticBody()?-1.f:float(b.index()),float(b.linkData()));
                values[2]=PxVec4(float(p.nbContacts),float(p.nbPatches),float(ref0),float(ref1));
                values[3]=PxVec4(float(link==w.link),float(peer==w.other),float(a.isArticulation()),float(b.isArticulation()));
            }
        }
        PxTransform links[2];
#ifdef TEST_LINK_CONTACT_HOST
        links[0]=root->getGlobalPose();
        links[1]=tip->getGlobalPose();
#else
        if(!api.pose(*w.scene,gpu,w.tree->getGPUIndex(),links)) return false;
#endif
        PxVec4 state[4];
        for(PxU32 j=0;j<2;++j)
        {
            state[2*j]=PxVec4(links[j].p,0.f);
            state[2*j+1]=PxVec4(links[j].q.x,links[j].q.y,links[j].q.z,links[j].q.w);
        }
        if(modified)
            std::printf("mode=%u frame=%u linkY=%.9g separation=%.9g\n",
                        mode,frame,links[w.link->getLinkIndex()].p.y,values[1].w);
        if(!trace.compare(values,4,frame,"pair") || !trace.compare(state,4,frame,"state")) return false;
    }
    return true;
}
}
int main(int argc,char** argv)
{
    // Root/tip against static, dynamic and other tree. Include callback
    // pairs. TGS cases also reverse which actor enters the scene first.
#ifdef TEST_LINK_CONTACT_HOST
    // Keep this control separate. CUDA Direct scenes disable GPU-to-host
    // pose updates while modified contacts are processed on the host.
    const PxU32 modes[]={8,9,10,11,12,13,14,15,24,25,26,27};
#else
    const PxU32 modes[]={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,24,25,26,27};
#endif
    return sceneTraceMain(argc,argv,"Link contact access",modes,run);
}
