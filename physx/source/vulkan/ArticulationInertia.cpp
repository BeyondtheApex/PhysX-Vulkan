// SPDX-License-Identifier: Apache-2.0
#include "ArticulationInertia.h"
#include "TgsBodies.h"
#include "TgsJointData.h"
#include "PxConstraintDesc.h"

namespace physx { namespace vk {
// Expose independent trees to multiple compute units even in small
// batches. Limit divergence on long, heterogeneous depth-first walks.
// The group has 64 lanes, independent of hardware subgroup width.
static PxU32 solveLanes(PxU32 trees)
{
    return PxClamp(trees/256,1u,64u);
}

bool ArticulationInertia::init()
{
    static_assert(sizeof(Params)==128,"Inertia constants");
    static const PxU32 code[]={
#include "ArticulationInertia.inl"
    };
    static const PxU32 reverse[]={
#include "ArticulationPropagation.inl"
    };
    static const PxU32 responseCode[]={
#include "ArticulationResponse.inl"
    };
    static const PxU32 selfCode[]={
#include "ArticulationSelfResponse.inl"
    };
    static const PxU32 stepCode[]={
#include "ArticulationStep.inl"
    };
    static const PxU32 frameCode[]={
#include "ArticulationFrame.inl"
    };
    static const PxU32 publishCode[]={
#include "ArticulationPublish.inl"
    };
    static const PxU32 advanceCode[]={
#include "ArticulationAdvance.inl"
    };
    static const PxU32 velocityCode[]={
#include "ArticulationVelocity.inl"
    };
    static const PxU32 tendonCode[]={
#include "ArticulationTendon.inl"
    };
    static const PxU32 mimicCode[]={
#include "ArticulationMimic.inl"
    };
    static const PxU32 contactCode[]={
#include "ArticulationContactPrep.inl"
    };
    static_assert(sizeof(RigidParams)==56,"Rigid pool constants");
    static const PxU32 rigidCode[]={
#include "ArticulationRigid.inl"
    };
    static const PxU32 contactSolveCode[]={
#include "ArticulationContactSolve.inl"
    };
    static const PxU32 externalCode[]={
#include "ArticulationImpulses.inl"
    };
    static const PxU32 solveCode[]={
#include "ArticulationSolve.inl"
    };
    static const PxU32 jointCode[]={
#include "ArticulationJoints.inl"
    };
    static const PxU32 forward[]={
#include "ArticulationAcceleration.inl"
    };
    return create(code,sizeof(code),sizeof(Params),4) &&
           propagation.create(reverse,sizeof(reverse),sizeof(Params),4) &&
           response.create(responseCode,sizeof(responseCode),sizeof(Params),4) &&
           selfResponse.create(selfCode,sizeof(selfCode),sizeof(Params),4) &&
           step.create(stepCode,sizeof(stepCode),sizeof(Params),4) &&
           frame.create(frameCode,sizeof(frameCode),sizeof(Params),4) &&
           publish.create(publishCode,sizeof(publishCode),sizeof(Params),4) &&
           advance.create(advanceCode,sizeof(advanceCode),sizeof(Params),4) &&
           velocity.create(velocityCode,sizeof(velocityCode),sizeof(Params),4) &&
           tendon.create(tendonCode,sizeof(tendonCode),sizeof(Params),4) &&
           mimic.create(mimicCode,sizeof(mimicCode),sizeof(Params),4) &&
           contactPrep.create(contactCode,sizeof(contactCode),sizeof(Params),4) &&
           rigid.create(rigidCode,sizeof(rigidCode),sizeof(RigidParams),4) && rigidAverage.init() &&
           contactSolve.create(contactSolveCode,sizeof(contactSolveCode),sizeof(Params),4,&activitySet) &&
           external.create(externalCode,sizeof(externalCode),sizeof(Params),4) &&
           solver.create(solveCode,sizeof(solveCode),sizeof(Params),4) &&
           joints.create(jointCode,sizeof(jointCode),sizeof(Params),4) &&
           acceleration.create(forward,sizeof(forward),sizeof(Params),4);
}

bool ArticulationInertia::prepare(PxU32 trees,PxU32 links,PxU32 dofs,articulation::Vec g,bool substeps,bool local,
                                  const Buffer& ranges,const Buffer& input,const Buffer& motion,const Buffer& scratch,
                                  const Buffer* requests,PxU32 pairs,PxU32 pathCapacity,const JointSetup* setup)
{
    output=VK_NULL_HANDLE;
    sharedPool=generateSlots=false;
    routesPrepared=hasState=false;
    ends.clear();
    hasContactWork=velocityPublished=false;
    const PxU32 mimics=setup?setup->mimics:0;
    const PxU32 tendons=setup?setup->tendons:0,attachments=setup?setup->attachments:0;
    const ContactSetup* contacts=setup?setup->contacts:nullptr;
    const PxU32 bodies=contacts?contacts->bodies:0,patches=contacts?contacts->patches:0,points=contacts?contacts->points:0;
    if(contacts && (!setup->solve || !patches || !bodies || !PxIsFinite(contacts->bounce) ||
                    !PxIsFinite(contacts->bias) || contacts->bias<0.f)) return false;
    const LinkContactReports* reports=contacts?contacts->reports:nullptr;
    hasReports=reports!=nullptr;
    const ContactHistory* history=contacts?contacts->history:nullptr;
    hasHistory=history!=nullptr;
    const JointStream* ext=contacts?contacts->joints:nullptr;
    linkJobs=linkRows=0;
    d6p={};
    if(ext)
    {
        if(!hasHistory || !setup->integrate || !contacts->pointStride || !ext->joints || ext->joints>patches ||
           ext->frames.handle!=contacts->input.handle || ext->dt!=g.w || ext->invStep!=1.f/setup->stepDt ||
           !PxIsFinite(ext->bias) || ext->bias<0 || !PxIsFinite(ext->lengthScale) || ext->lengthScale<=0 ||
           ext->d6>ext->joints || PxU64(ext->d6)*20>ext->rows || ext->rows>PxU64(ext->joints)*20) return false;
        linkJobs=ext->joints;
        linkRows=ext->rows;
        jointBias=ext->bias;
        lengthScale=ext->lengthScale;
    }
    const PxU64 reportClaims=reports?reports->claimBytes():0;
    const PxU64 claims=reportClaims+(history?history->claimBytes():0);
    fixedPointSlots=contacts && contacts->pointStride!=0;
    if(fixedPointSlots && PxU64(contacts->pointStride)*patches!=points) return false;
    staticCount=contacts?contacts->staticCount:0;
    selfCount=contacts?contacts->selfCount:0;
    if(staticCount>patches || selfCount>patches-staticCount) return false;
    dynamicCount=patches-staticCount-selfCount;
    const PxU32 groups=contacts?contacts->groups:0;
    if((groups && !dynamicCount) || (contacts && ((groups!=0)!=(contacts->active!=nullptr) || (groups && !contacts->work)))) return false;
    const RigidPool* packed=contacts?contacts->pool:nullptr;
    if(packed)
    {
        const AverageParams& poolLayout=packed->layout;
        // Removing a pair need not renumber any surviving island edge.
        // Scene plans preserve empty partitions, including between trees
        // when there are no dynamic rigid endpoints to scatter.
        const bool sparse=packed->mixed || (!poolLayout.bodies && packed->generateSlots);
        if(!groups || !poolLayout.start || poolLayout.start>bodies || (!poolLayout.bodies && packed->mixed) ||
           poolLayout.bodies!=bodies-poolLayout.start ||
           poolLayout.articulations!=trees || poolLayout.slabs!=groups ||
           poolLayout.averageBase%96 || (!packed->mixed && poolLayout.bodies && poolLayout.averageBase<192*((PxU64(dynamicCount)+31)/32)) ||
           !packed->ring || packed->ring>32 || (packed->ring&(packed->ring-1)) ||
           !packed->ends || !packed->partitions ||
           (sparse?!setup->slabs:packed->partitions>dynamicCount) ||
           !ends.resize(packed->partitions)) return false;
        generateSlots=packed->generateSlots;
        if(generateSlots && PxU64(trees)*groups!=setup->slabs) return false;
        PxU32 first=0;
        for(PxU32 i=0;i<ends.size();++i)
        {
            ends[i]=packed->ends[i];
            if(ends[i]<first || (ends[i]==first && !sparse) || ends[i]>dynamicCount) return false;
            first=ends[i];
        }
        if(first!=dynamicCount) return false;
    }
    const PxU32 slabs=setup?setup->slabs:0;
    if(setup && ((setup->externalImpulses!=nullptr)!=(slabs!=0) || (slabs && !setup->solve))) return false;
    if((!tendons && attachments) || attachments<tendons) return false;
    if(setup && (setup->state || mimics || tendons) && !setup->integrate) return false;
    if(!trees || links<trees || !(g.w>0) || !PxIsFinite(g.w) || !PxIsFinite(1.f/g.w) ||
       !PxIsFinite(g.x) || !PxIsFinite(g.y) || !PxIsFinite(g.z)) return false;
    if((requests!=NULL)!=(pairs!=0) || (!pairs && pathCapacity)) return false;
    if(setup && setup->integrate && (!local || !setup->solve)) return false;
    if(setup && (!PxIsFinite(setup->stepDt) || !(setup->stepDt>0) || !PxIsFinite(1.f/setup->stepDt) || setup->stepDt>g.w ||
                 (!setup->tgs && setup->stepDt!=g.w))) return false;
    const Buffer* buffers[]={&ranges,&input,&motion,&scratch,requests,setup?&setup->input:NULL,setup?setup->state:NULL,
                            setup?setup->externalImpulses:NULL,contacts?&contacts->input:NULL,contacts?contacts->work:NULL,
                            contacts?contacts->active:NULL,packed?&packed->velocities:NULL,packed?&packed->references:NULL,
                            history?&history->cache:NULL,ext?&ext->source:NULL};
    const PxU64 sizes[]={PxU64(trees)*sizeof(articulation::Tree),PxU64(links)*sizeof(articulation::Link),
        PxU64(PxMax(1u,dofs))*sizeof(articulation::Dof),bytes(trees,links,dofs,local,pairs,pathCapacity,setup!=NULL,setup && setup->solve,setup && setup->integrate,mimics,attachments)
            +contactBytes(patches,points,staticCount?links:0,selfCount?trees:0,linkRows)+claims,
        PxU64(pairs)*sizeof(articulation::SelfImpulse),
        inputBytes(trees,links,dofs,mimics,tendons,attachments),stateBytes(trees,links),
        PxU64(trees)*sizeof(articulation::ImpulseRange)+PxU64(slabs)*sizeof(articulation::ImpulseSlab),
        contactInputBytes(links,bodies,patches,points)+(reports?PxU64(patches)*sizeof(LinkContactOrigin):0)+
            (history?history->indexBytes():0),
        contactWorkBytes(bodies,patches,slabs,groups?trees:0,packed!=nullptr),
        contactActiveBytes(bodies,trees,groups),
        packed?(PxU64(packed->layout.outputBase)+3*PxU64(bodies))*16:0,
        packed?PxU64(packed->layout.bodies)*groups*4:0,history?history->bytes(patches):0,
        PxU64(linkJobs)*sizeof(TgsJointInput)+PxU64(linkRows)*sizeof(Px1DConstraint)+(ext?PxU64(ext->d6)*sizeof(TgsD6Input):0)};
    for(PxU32 i=0;i<15;++i)
    {
        if(!buffers[i]) continue;
        if(!buffers[i]->handle || buffers[i]->size<sizes[i] ||
           buffers[i]->size>ctx.properties.limits.maxStorageBufferRange) return false;
        for(PxU32 j=0;j<i;++j) if(buffers[j] && buffers[j]->handle==buffers[i]->handle) return false;
    }
    const PxU32 headerBase=PxU32((sizes[3]-claims-contactBytes(patches,points,staticCount?links:0,selfCount?trees:0,linkRows))/16);
    if(history)
    {
        static_assert(sizeof(articulation::Link)==176 && offsetof(articulation::Link,position)==32 &&
                      offsetof(articulation::Link,rotation)==48,"Link pose ABI");
        const auto& h=*history;
        if((reports && h.forceCount!=reports->forceCount) ||
           !PxIsFinite(h.offset) || !PxIsFinite(h.correlation) || h.correlation<0 ||
           (h.previousCount && h.previousBase<PxU64(h.currentBase)+patches &&
            h.currentBase<PxU64(h.previousBase)+h.previousCount)) return false;
        if(!frictionPass.pipeline)
        {
            static const PxU32 code[]={
#include "LinkFriction.inl"
            };
            if(!frictionPass.create(code,sizeof(code),sizeof(FrictionParams),4)) return false;
        }
        const Buffer* bindings[]={&contacts->input,&h.cache,&input,&scratch};
        frictionPass.updateBindings(bindings,4);
        fp={bodies,links,patches,points,h.indices,PxU32((sizes[8]-h.indexBytes())/16),
            h.previousBase,h.previousCount,h.currentBase,h.forceCount,h.reportCount,PxU32(h.reportOffset(patches)/16),
            PxU32((sizes[3]-claims)/16),headerBase,0,0,h.offset,h.correlation};
    }
    if(reports && !gather.prepareLinks(*reports,contacts->input,scratch,bodies,links,patches,
                                       contacts->pointStride,sizes[3]-reportClaims,buffers,15,history?&history->cache:nullptr,fp.reportBase)) return false;
    if(packed)
    {
        const AverageParams& poolLayout=packed->layout;
        if(packed->mixed)
        {
            sharedPool=true;
            sharedScratch=scratch;
            sharedRefs=packed->references;
            for(PxU32 i=0;i<15;++i) sharedHandles[i]=buffers[i]?buffers[i]->handle:VK_NULL_HANDLE;
        }
        if(!rigidAverage.prepare(packed->velocities,packed->references,*contacts->active,poolLayout,&scratch)) return false;
        rp={bodies,poolLayout.start,groups,patches,headerBase,
            PxU32(contactWorkBytes(bodies,patches,slabs,trees)/16),poolLayout.averageBase,poolLayout.outputBase,
            0,0,0,0,packed->ring,PxU32(setup->tgs)};
        const Buffer* bindings[]={contacts->work,&scratch,&packed->velocities,&packed->references};
        rigid.updateBindings(bindings,4);
    }
    updateBindings(buffers,4);
    propagation.updateBindings(buffers,4);
    response.updateBindings(buffers,4);
    acceleration.updateBindings(buffers,4);
    if(pairs)
    {
        buffers[0]=requests;
        selfResponse.updateBindings(buffers,4);
    }
    if(setup)
    {
        buffers[0]=&setup->input;
        joints.updateBindings(buffers,4);
        if(setup->solve)
        {
            if(contacts)
            {
                buffers[0]=&contacts->input;
                if(ext && ext->d6)
                {
                    static const PxU32 code[]={
#include "LinkD6.inl"
                    };
                    if(!linkD6.pipeline && !linkD6.create(code,sizeof(code),sizeof(D6Params),4)) return false;
                    const Buffer* d6Buffers[]={&ext->source,&contacts->input,&scratch,&input};
                    linkD6.updateBindings(d6Buffers,4);
                    d6p={ext->d6,linkJobs,linkRows,bodies,links,0,patches};
                }
                if(ext) buffers[2]=&ext->source;
                contactPrep.updateBindings(buffers,4);
                buffers[2]=&motion;
                if(contacts->work)
                {
                    const Buffer* solveBuffers[]={contacts->work,&input,slabs?setup->externalImpulses:&contacts->input,&scratch};
                    contactSolve.updateBindings(solveBuffers,4);
                    if(groups)
                    {
                        solveBuffers[2]=contacts->active;
                        contactSolve.updateBindings(solveBuffers,4,activitySet);
                    }
                    hasContactWork=true;
                }
                buffers[0]=&setup->input;
            }
            if(slabs)
            {
                buffers[0]=setup->externalImpulses;
                external.updateBindings(buffers,4);
                buffers[0]=&setup->input;
            }
            solver.updateBindings(buffers,4);
            if(staticCount)
            {
                static const PxU32 code[]={
#include "ArticulationStatic.inl"
                };
                if(!staticSolver.pipeline && !staticSolver.create(code,sizeof(code),sizeof(Params),4)) return false;
                staticSolver.updateBindings(buffers,4);
            }
            if(selfCount)
            {
                static const PxU32 code[]={
#include "ArticulationSelfContacts.inl"
                };
                if(!selfSolver.pipeline && !selfSolver.create(code,sizeof(code),sizeof(Params),4)) return false;
                selfSolver.updateBindings(buffers,4);
            }
            if(tendons) tendon.updateBindings(buffers,4);
            if(mimics) mimic.updateBindings(buffers,4);
            velocity.updateBindings(buffers,4);
            if(setup->integrate)
            {
                step.updateBindings(buffers,4);
                frame.updateBindings(buffers,4);
                if(setup->state)
                {
                    advance.updateBindings(buffers,4);
                    buffers[2]=setup->state;
                    publish.updateBindings(buffers,4);
                    hasState=true;
                }
            }
        }
    }
    p={g,trees,links,dofs,substeps?1u:0u,0,0,local?1u:0u,pairs,pathCapacity,
       setup?setup->stepDt:0.f,setup && setup->tgs?1u:0u,setup?(setup->integrate?3u:setup->solve?2u:1u):0u,
       0.f,0.f,setup?1.f/setup->stepDt:0.f,0,mimics,tendons,attachments,slabs,
       bodies,patches,points,contacts?contacts->bounce:0.f,contacts?contacts->bias:0.f,0,0,groups};
    output=scratch.handle;
    return true;
}

bool ArticulationInertia::recordScene(VkCommandBuffer target)
{
    if(!target || !output || !hasState) return false;
    if(p.dofs && !recordSolver(target,advance,23,0)) return false;
    record(target);
    return true;
}

static void contactDependency(VkCommandBuffer target);
void ArticulationInertia::record(VkCommandBuffer target)
{
    PX_ASSERT(output);
    // A previous recording may still be checking the status or exporting
    // results. Order the transfer before it resets the same status words.
    VkBufferMemoryBarrier reset={};
    reset.sType=VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    reset.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    reset.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
    reset.srcQueueFamilyIndex=reset.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    reset.buffer=output;
    reset.size=16;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,NULL,1,&reset,0,NULL);
    vkCmdFillBuffer(target,output,0,16,0);
    recordPreparation(target,false);
}
bool ArticulationInertia::recordNextFrame(VkCommandBuffer target)
{
    if(!target || !output || !hasState) return false;
    // Validate every tree before changing any input. Keep the status
    // latched across submissions until a caller explicitly starts over.
    if(generateSlots && !recordSolver(target,contactSolve,40,1)) return false;
    if(!recordSolver(target,advance,21,0) || !recordSolver(target,advance,22,0)) return false;
    recordPreparation(target,true);
    return true;
}
void ArticulationInertia::recordPreparation(VkCommandBuffer target,bool continuing)
{
    // Configuration, motion, isolated inertia, COM, reverse propagation,
    // basis responses, acceleration, then optional pair validation, pair solve and joint setup.
    ComputePass* const stages[]={this,this,this,this,&propagation,&response,&acceleration,&selfResponse,&selfResponse,&joints,&solver};
    ComputePass* current=NULL;
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT;
    for(p.phase=p.local?0u:2u;p.phase<11;++p.phase)
    {
        const bool pair=p.phase==7 || p.phase==8;
        if((p.phase==10 && p.setup<2) || (pair && !p.pairs) || (p.phase==9 && (!p.setup || !p.dofs))) continue;
        b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,NULL,0,NULL);
        // Response uses a whole group per tree, one invocation per spatial axis.
        const bool columns=p.phase==5;
        const PxU32 items=pair?p.pairs:(p.phase==2 || p.phase==9)?p.links:p.trees;
        const PxU32 lanes=p.phase==10?solveLanes(p.trees):128u;
        if(p.phase==10) p.flags=(lanes<<8)|PxU32(continuing);
        const PxU32 groups=columns?items:(items+lanes-1)/lanes;
        const PxU32 rows=(groups+65534)/65535;
        const PxU32 width=(groups+rows-1)/rows;
        p.rowSize=columns?width:width*lanes;
        ComputePass& stage=*stages[p.phase];
        if(current!=&stage)
        {
            stage.bind(target);
            current=&stage;
        }
        vkCmdPushConstants(target,stage.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,rows,1);
    }
    velocityPublished=false;
    if(p.patches)
    {
        if(hasReports) gather.gatherLinks(target);
        if(d6p.count)
        {
            const PxU32 n=(d6p.count+63)/64,y=(n+65534)/65535,x=(n+y-1)/y;
            d6p.width=x*64;
            contactDependency(target);
            linkD6.bind(target);
            vkCmdPushConstants(target,linkD6.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(d6p),&d6p);
            vkCmdDispatch(target,x,y,1);
        }
        // Keep the shared push block within Vulkan's 128 byte minimum.
        // During preparation no solver slab or elapsed-time state is live.
        const Params saved=p;
        p.substeps=linkJobs;
        p.slabs=linkRows;
        p.bias=jointBias;
        p.elapsed=lengthScale;
        // The push block is shared by preparation and partition kernels.
        // Count the static suffix for validation and the dynamic prefix
        // for external ownership and mass splitting.
        p.firstPatch=dynamicCount;
        p.patchCount=staticCount;
        recordSolver(target,contactPrep,30,PxU32(fixedPointSlots)|(hasHistory?2u:0u));
        if(hasHistory)
        {
            if(fp.forceCount || fp.reportCount)
            {
                b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&b,0,NULL,0,NULL);
                vkCmdFillBuffer(target,output,16ull*fp.claimBase,16ull*((fp.forceCount+fp.reportCount+127)/128),0);
            }
            dispatchFriction(target,0);
            dispatchFriction(target,1);
            recordSolver(target,contactPrep,30,PxU32(fixedPointSlots));
        }
        recordSolver(target,contactPrep,31,0);
        if(staticCount || selfCount) recordSolver(target,contactPrep,43,0);
        p=saved;
        p.patchCount=dynamicCount;
        if(generateSlots) recordSolver(target,contactSolve,42,0);
        if(sharedPool)
        {
            // A fresh preparation can change slab ownership even when
            // all buffer handles and partition counts are unchanged.
            ++routeGeneration;
            routesPrepared=true;
        }
        else if(!ends.empty() && rp.start==rp.bodies) routesPrepared=true;
        else if(!ends.empty())
        {
            recordRigid(target,Clear,0,(rp.bodies-rp.start)*rp.groups);
            for(PxU32 j=ends.size();j>0;--j)
            {
                const PxU32 first=j>1?ends[j-2]:0;
                recordRigid(target,Link,first,ends[j-1]-first);
            }
            recordRigid(target,Close,0,dynamicCount);
            routesPrepared=true;
        }
    }
    if(p.tendons) recordSolver(target,tendon,26,0);
    if(p.mimics) recordSolver(target,mimic,24,0);
}
bool ArticulationInertia::recordIteration(VkCommandBuffer target,const articulation::Iteration& it,bool friction)
{
    if(!target || !output || p.setup<2 || !PxIsFinite(it.elapsed) || it.elapsed<0 ||
       !PxIsFinite(it.bias) || it.bias<0 || it.order>articulation::AfterContacts || ((staticCount || selfCount) && p.tgs && !friction)) return false;
    p.elapsed=it.elapsed;
    p.bias=it.bias;
    const PxU32 flags=PxU32(it.order)|(it.velocity?4u:0u);
    if(selfCount && it.order!=articulation::BeforeContacts)
    {
        p.firstPatch=dynamicCount;
        p.patchCount=staticCount;
        if(!recordSolver(target,selfSolver,44,flags|(friction?0u:8u))) return false;
    }
    if(p.tendons && it.order!=articulation::AfterContacts && !recordSolver(target,tendon,27,flags)) return false;
    if(p.mimics && it.order!=articulation::AfterContacts && !recordSolver(target,mimic,25,flags)) return false;
    velocityPublished=false;
    return recordSolver(target,staticCount?staticSolver:solver,11,flags|(friction?0u:8u));
}
bool ArticulationInertia::recordContactReferences(VkCommandBuffer target,float elapsed,bool velocityPass,bool clear)
{
    if(!target || !output || !p.groups || !velocityPublished || !PxIsFinite(elapsed) || elapsed<0.f) return false;
    p.elapsed=elapsed;
    const PxU32 flags=PxU32(velocityPass)|(clear?0u:2u);
    p.patchCount=dynamicCount;
    // Validate the complete batch before changing the shared mask.
    if(!recordSolver(target,contactSolve,35,flags)) return false;
    if(clear && !recordSolver(target,contactSolve,36,flags)) return false;
    return recordSolver(target,contactSolve,37,flags) && recordSolver(target,contactSolve,38,flags) &&
           recordSolver(target,contactSolve,39,flags);
}
static void contactDependency(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&b,0,NULL,0,NULL);
}
void ArticulationInertia::dispatchFriction(VkCommandBuffer target,PxU32 stage)
{
    const PxU32 groups=(p.patches+127)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    fp.rowSize=128*width;
    fp.stage=stage;
    contactDependency(target);
    frictionPass.bind(target);
    vkCmdPushConstants(target,frictionPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(fp),&fp);
    vkCmdDispatch(target,width,rows,1);
}

bool ArticulationInertia::recordContactReports(VkCommandBuffer target)
{
    if(!target || !output || !hasHistory) return false;
    dispatchFriction(target,2);
    contactDependency(target);
    if(hasReports && gather.mesh.count) gather.dispatchSdf(target,ContactGather::WriteSdf);
    return true;
}

void ArticulationInertia::recordRigid(VkCommandBuffer target,RigidStage stage,PxU32 first,PxU32 count)
{
    if(!count) return;
    rp.first=first;
    rp.count=count;
    rp.stage=stage;
    const PxU32 groups=(count+63)/64,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    rp.rowSize=width*64;
    contactDependency(target);
    rigid.bind(target);
    vkCmdPushConstants(target,rigid.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(rp),&rp);
    vkCmdDispatch(target,width,rows,1);
}
bool ArticulationInertia::recordRigidContacts(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction,bool route)
{
    return recordPool(target,elapsed,velocityPass,friction,route,false);
}
bool ArticulationInertia::recordCoupledContacts(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction)
{
    return recordPool(target,elapsed,velocityPass,friction,true,true);
}
bool ArticulationInertia::recordPool(VkCommandBuffer target,float elapsed,bool velocityPass,bool friction,bool route,bool coupled,TgsBodies* scene)
{
    if(sharedPool!=(scene!=nullptr)) return false;
    if(!target || !output || !routesPrepared || ends.empty() || !velocityPublished || !PxIsFinite(elapsed) || elapsed<0 ||
       (route && !p.slabs) || (p.tgs && !friction)) return false;
    const PxU32 slots=(rp.bodies-rp.start)*rp.groups;
    if(coupled && !recordSolver(target,contactSolve,40,1)) return false;
    recordRigid(target,Snapshot,0,rp.bodies);
    recordRigid(target,Scatter,0,slots);
    if(scene)
    {
        if(!recordSolver(target,contactSolve,36,0)) return false;
        scene->mergeStage(TgsBodies::Sync,1);
        scene->markContacts(elapsed,velocityPass?0.f:-PX_MAX_F32);
    }
    if(!recordContactReferences(target,elapsed,velocityPass,!scene)) return false;
    PxU32 first=0;
    const PxU32 count=scene?PxMax(ends.size(),scene->rigidPartitions()):ends.size();
    for(PxU32 i=0;i<count;++i)
    {
        const PxU32 end=i<ends.size()?ends[i]:first;
        if(coupled && first && end>first)
        {
            p.firstPatch=first;
            p.patchCount=end-first;
            if(!recordSolver(target,contactSolve,40,0) || !recordSolver(target,contactSolve,41,0) ||
               !recordPartitionVelocities(target)) return false;
        }
        if(scene) scene->solveRigidPartition(i);
        if(first==end) continue;
        if(slots) recordRigid(target,scene?GatherShared:Gather,first,end-first);
        if(!solvePartition(target,first,end-first,elapsed,velocityPass,friction,route,true)) return false;
        if(slots) recordRigid(target,scene?ForwardShared:Forward,first,end-first);
        first=end;
    }
    if(coupled && (!recordSolver(target,contactSolve,40,0) || !recordExternalImpulses(target))) return false;
    if(scene) scene->mergeStage(TgsBodies::Sync,1);
    contactDependency(target);
    rigidAverage.record(target);
    contactDependency(target);
    return true;
}
bool ArticulationInertia::recordContactIteration(VkCommandBuffer target,PxU32 first,PxU32 count,float elapsed,
                                                 bool velocityPass,bool friction,bool route)
{
    return solvePartition(target,first,count,elapsed,velocityPass,friction,route,false);
}
bool ArticulationInertia::solvePartition(VkCommandBuffer target,PxU32 first,PxU32 count,float elapsed,
                                        bool velocityPass,bool friction,bool route,bool packed)
{
    if(!target || !output || !hasContactWork || !velocityPublished || !count || first>=dynamicCount ||
       count>dynamicCount-first || !PxIsFinite(elapsed) || elapsed<0.f || (route && !p.slabs) ||
       (p.tgs && !friction)) return false;
    p.firstPatch=first;
    p.patchCount=count;
    p.elapsed=elapsed;
    const PxU32 flags=PxU32(velocityPass)|(friction?2u:0u)|(route?4u:0u)|(packed?8u:0u);
    // No slot can be recycled within a packed sweep. Clear owners once
    // for the whole stream instead of once for every partition.
    if(route && (!packed || first==0) && !recordSolver(target,contactSolve,32,flags)) return false;
    return recordSolver(target,contactSolve,33,flags) && recordSolver(target,contactSolve,34,flags);
}
bool ArticulationInertia::recordPartitionVelocities(VkCommandBuffer target)
{
    if(!target || !output || !p.slabs) return false;
    return recordSolver(target,external,28,1) && recordSolver(target,external,29,1);
}
bool ArticulationInertia::recordExternalImpulses(VkCommandBuffer target)
{
    if(!target || !output || !p.slabs) return false;
    velocityPublished=false;
    // Complete validation across all trees before consuming any slot.
    return recordSolver(target,external,28,0) && recordSolver(target,external,29,0);
}
bool ArticulationInertia::recordSubstepForces(VkCommandBuffer target)
{
    if(!target || !output || p.setup<2 || !p.tgs || !p.substeps) return false;
    velocityPublished=false;
    return recordSolver(target,velocity,13,0);
}
bool ArticulationInertia::recordSaveVelocity(VkCommandBuffer target)
{
    if(!target || !output || p.setup<2 || p.tgs) return false;
    velocityPublished=false;
    return recordSolver(target,velocity,14,0);
}
bool ArticulationInertia::recordStep(VkCommandBuffer target)
{
    if(!target || !output || p.setup!=3 || !p.tgs) return false;
    velocityPublished=false;
    return recordSolver(target,velocity,15,0) && recordSolver(target,step,16,0);
}
bool ArticulationInertia::recordFinalize(VkCommandBuffer target)
{
    if(!target || !output || p.setup!=3) return false;
    velocityPublished=false;
    // Freeze the position solution before applying deferred velocity impulses.
    return recordSolver(target,step,17,0) && recordSolver(target,velocity,15,0) &&
           recordSolver(target,frame,18,0);
}
bool ArticulationInertia::recordPublish(VkCommandBuffer target,bool secondBank,bool disableSleep)
{
    if(!target || !output || !hasState) return false;
    const PxU32 flags=(secondBank?1u:0u)|(disableSleep?2u:0u);
    return recordSolver(target,publish,19,flags) && recordSolver(target,publish,20,flags);
}
bool ArticulationInertia::recordOutputVelocity(VkCommandBuffer target)
{
    if(!target || !output || p.setup<2) return false;
    velocityPublished=true;
    return recordSolver(target,velocity,12,0);
}
bool ArticulationInertia::recordSolver(VkCommandBuffer target,ComputePass& stage,PxU32 phase,PxU32 flags)
{
    p.phase=phase;
    const bool perLink=phase==19 || phase==22 || phase==23;
    const bool perPatch=phase>=30 && phase<=43;
    const PxU32 lanes=perLink || perPatch?64u:solveLanes(p.trees);
    p.flags=flags|(lanes<<8);
    PxU32 items=perPatch?p.patches:perLink?p.links:p.trees;
    if(phase==43) items=staticCount?p.links:p.trees;
    if(phase==42) items=PxMax(p.slabs,p.patchCount);
    if(phase==32 || phase==40) items=p.slabs;
    if(phase==33 || phase==34 || phase==41) items=p.patchCount;
    if(phase==35) items=PxMax(p.patchCount,p.bodies+p.trees);
    if(phase==37) items=p.patchCount;
    if(phase==36) items=PxU32(contactActiveBytes(p.bodies,p.trees,p.groups)/sizeof(PxU32));
    if(phase==38) items=p.bodies+p.trees;
    if(phase==39) items=PxMax(p.patchCount,p.trees);
    const PxU32 groups=(items+lanes-1)/lanes;
    const PxU32 rows=(groups+65534)/65535;
    const PxU32 width=(groups+rows-1)/rows;
    p.rowSize=width*lanes;
    contactDependency(target);
    stage.bind(target,phase>=35 && phase<=38?activitySet:VK_NULL_HANDLE);
    vkCmdPushConstants(target,stage.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(target,width,rows,1);
    return true;
}
} }
