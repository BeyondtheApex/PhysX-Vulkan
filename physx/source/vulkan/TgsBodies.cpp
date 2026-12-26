// SPDX-License-Identifier: Apache-2.0
#include "TgsBodies.h"
#include "ArticulationInertia.h"
#include "SDFContacts.h"

namespace physx { namespace vk {
namespace {
void dependency(VkCommandBuffer cmd, VkPipelineStageFlags stage, VkAccessFlags writes)
{
    VkMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = writes;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,stage,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&barrier,0,NULL,0,NULL);
}
}

bool TgsBodies::init()
{
    static_assert(sizeof(Params)==60, "TGS body constants");
    static const PxU32 code[] = {
#include "TgsBodies.inl"
    };
    static_assert(sizeof(MergeParams)==52,"Mixed route constants");
    static const PxU32 mixedCode[] = {
#include "TgsMixed.inl"
    };
    return merge.create(mixedCode,sizeof(mixedCode),sizeof(MergeParams),4,&rotationSet) &&
           create(code,sizeof(code),sizeof(Params),4) && average.init() && contacts.init() && routing.init() && prep.init() && frame.init();
}

bool TgsBodies::initialize(const AverageParams& p, const Buffer& velocities, const Buffer& refs, const Buffer& active,
                           const Buffer& bodies, const Buffer& status, TgsVector gravityStepDt, float invDt,
                           const ContactStream* stream, const PrepStream* raw,const FrameStream* input,ArticulationInertia* shared,bool gatherLinks)
{
    if(gatherLinks && (!input || !shared)) return false;
    coupled=nullptr;
    hasFrame = hasContacts = hasPrep = false;
    const PxU64 total = PxU64(p.start)+p.bodies;
    // A conflicting status/velocity binding would let the preflight clear live
    // solver state. Reject aliases before recording any transfer or dispatch.
    const Buffer* all[14] = {&velocities,&refs,&active,&bodies,&status};
    PxU32 count=5;
    if(stream) all[count++]=&stream->data;
    if(raw)
    {
        if(!stream) return false;
        all[count++]=&raw->source;
        all[count++]=&raw->cache;
        if(raw->sdf) all[count++]=&raw->sdf->contacts.result();
        if(raw->primitives)
        {
            all[count++]=&raw->primitives->contacts;
            all[count++]=&raw->primitives->status;
        }
    }
    if(input)
    {
        if(input->freePgs && (!input->pgs || !input->compactNodes || stream || shared ||
                             input->directState || p.averageBase || p.start!=1 || p.articulations)) return false;
        if(input->pgs && (input->substepForces || input->dt!=gravityStepDt.w || (stream && !raw))) return false;
        if(raw && (input->frames.handle!=raw->source.handle || input->dt!=raw->dt)) return false;
        if(!stream && p.averageBase!=0) return false;
        all[count++]=&input->scene;
        if(input->directState)
        {
            if(input->directState->size<sizeof(PxU32)) return false;
            all[count++]=input->directState;
        }
        if(!raw) all[count++]=&input->frames;
    }
    const JointStream* jointInput=stream ? stream->jointInput : NULL;
    if(raw && stream->joints && !jointInput) return false;
    if(jointInput)
    {
        if(!stream->joints || jointInput->frames.size<total*sizeof(TgsPrepBody) ||
           (raw && (jointInput->frames.handle!=raw->source.handle || jointInput->dt!=raw->dt ||
                    jointInput->invStep!=raw->invStep)) ||
           (input && (jointInput->frames.handle!=input->frames.handle || jointInput->dt!=input->dt))) return false;
        all[count++]=&jointInput->source;
        if(!input && !raw) all[count++]=&jointInput->frames;
    }
    for(PxU32 i=0;i<count;++i)
    {
        if(!all[i] || !all[i]->handle || !all[i]->size || all[i]->size>ctx.properties.limits.maxStorageBufferRange)
        {
            PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS storage buffer %u",i);
            return false;
        }
        for(PxU32 j=0;j<i;++j)
            if(all[i]->handle==all[j]->handle)
            {
                PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"TGS storage buffers %u and %u alias",i,j);
                return false;
            }
    }
    if(!p.start || !p.slabs || p.averageBase%96 || p.averageBase>p.outputBase ||
       p.outputBase+3*total>velocities.size/16 || total>bodies.size/sizeof(TgsBodyData) ||
       statusBytes(p,stream,raw)>status.size || !PxIsFinite(gravityStepDt.x) || !PxIsFinite(gravityStepDt.y) ||
       !PxIsFinite(gravityStepDt.z) || !PxIsFinite(gravityStepDt.w) || !PxIsFinite(invDt) ||
       gravityStepDt.w<=0 || invDt<=0)
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS body layout or time step");
        return false;
    }
    if(shared)
    {
        const auto& r=shared->rp;
        if(&shared->ctx!=&ctx || !shared->sharedPool || (!gatherLinks && !shared->routesPrepared) || !shared->output ||
           (!stream && !input) || mixedBytes(p)>status.size || shared->p.stepDt!=gravityStepDt.w || p.start!=r.start || total!=r.bodies ||
           p.slabs!=r.groups || p.articulations!=shared->p.trees || p.averageBase!=r.averageBase ||
           p.outputBase!=r.outputBase || (input && input->pgs==bool(r.tgs)) ||
           shared->sharedHandles[10]!=active.handle || shared->sharedHandles[11]!=velocities.handle) return false;
        for(PxU32 i=0;i<count;++i)
        {
            if(all[i]==&active || all[i]==&velocities) continue;
            if(gatherLinks && raw && all[i]==&raw->cache && raw->cache.handle==shared->sharedHandles[13]) continue;
            for(VkBuffer handle:shared->sharedHandles)
                if(handle==all[i]->handle) return false;
        }
    }
    if(!average.prepare(velocities,refs,active,p,&status)) return false;
    const PxU32 frameStatus = raw ? PxU32(statusBytes(p,stream)/sizeof(PxU32)+primitiveWords(raw)) : 0;
    if(input && !frame.prepare(*input,p,velocities,bodies,status,gravityStepDt,frameStatus))
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS scene storage or frame duration");
        return false;
    }
    if(stream && ((stream->staticCount && (!raw || !raw->plan)) ||
                  !contacts.prepare(p,*stream,velocities,active,status)))
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS contact stream");
        return false;
    }
    const TgsPartitionPlan* plan = raw ? raw->plan : NULL;
    if(jointInput && jointInput->d6 && (!plan || !input || !stream->reportJoints)) return false;
    if(jointInput && !contacts.prepareJoints(*stream,status,gravityStepDt.w,invDt)) return false;
    const VkDeviceSize clearBytes = statusBytes(p,stream,raw)-(plan ? plan->tableBytes() : 0);
    const PxU32 routeBase = plan ? PxU32(rowCountOffset(p,*stream,*raw)/4)+1 : 0;
    if(stream && stream->reportJoints)
    {
        if(!plan || !jointInput || stream->reportJoints!=jointInput->joints ||
           PxU64(plan->count())+stream->staticCount<stream->reportJoints) return false;
        contacts.params.routeBase=routeBase;
        contacts.params.firstJoint=plan->count()+stream->staticCount-stream->reportJoints;
    }
    if(raw && !prep.prepare(*raw,*stream,p,status,frameStatus+1,routeBase,gravityStepDt.w,invDt))
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS preparation input or cache span");
        return false;
    }
    // The packed route producer already validates 1..6 normals. Friction
    // contributes either two axes per anchor (at most two anchors), or two
    // axes and twist for a single anchor. Keep the logical scan and claims.
    // Physical allocation includes padding of both partition and final tiles.
    if(raw && raw->primitives && raw->primitives->packedRoutes &&
       raw->primitives->pointLimit==6 && !shared && !stream->joints &&
       contacts.params.batchCount>=128 && 10ull*((stream->patches(p)+31)&~31ull)<=stream->rows)
        contacts.params.fieldPitch=prep.params.fieldPitch=32;
    const PxU32 width = plan ? plan->maxPartitions() : stream ? stream->partitions : 1;
    const bool useRing=(raw || jointInput) && p.slabs>1;
    if(useRing && (!width || width>32 || (width&(width-1)))) return false;
    const PxU32 ring = useRing ? 32/width : 1;
    if(shared && useRing && shared->rp.ring!=ring) return false;
    params = {PxU32(total),p.start,p.slabs,p.outputBase,p.averageBase,0,0,invDt,gravityStepDt,ring,
              stream && stream->joints ? PxU32(stream->jointBase(p)) : 0u,PxU32(input?input->pgs:shared && !shared->rp.tgs)};
    frictionEveryIteration=input && input->frictionEveryIteration;
    contacts.params.pgs=contacts.prepParams.pgs=prep.params.pgs=params.pgs;
    const Buffer* buffers[] = {&velocities,&refs,&bodies,&status};
    updateBindings(buffers,4);
    if(plan && !routing.prepare(cmd,*plan,p,*stream,raw->source,refs,status,routeBase))
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Invalid TGS partition plan");
        return false;
    }
    if(input && input->directState)
    {
        // DirectRigid makes its status visible to transfer reads. Keep it
        // intact until the frame's validation and integration finish.
        const VkBufferCopy word={0,0,sizeof(PxU32)};
        vkCmdCopyBuffer(cmd,input->directState->handle,status.handle,1,&word);
        if(clearBytes>word.size) vkCmdFillBuffer(cmd,status.handle,word.size,clearBytes-word.size,0);
    }
    else vkCmdFillBuffer(cmd,status.handle,0,clearBytes,0);
    dependency(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
    hasFrame=input!=NULL;
    if(hasFrame)
    {
        island={input->scene,input->frames,bodies,velocities,status,input->capacity,input->dt};
        frame.gather(cmd);
    }
    if(gatherLinks)
    {
        // Copy the actual device-generated velocities, inertia and clamps
        // before either solver starts. Kinematics occupy the same prefix.
        VkMemoryBarrier barrier={};
        barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,0,1,&barrier,0,nullptr,0,nullptr);
        const VkBufferCopy copy={0,0,total*sizeof(TgsPrepBody)};
        vkCmdCopyBuffer(cmd,input->frames.handle,shared->sharedHandles[8],1,&copy);
        if(!shared->recordScene(cmd) || !shared->routesPrepared) return false;
    }
    if(jointInput && jointInput->d6)
    {
        contacts.d6Prep.record(cmd,contacts.params.firstJoint);
        dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
    }
    if(raw && raw->sdf)
    {
        prep.dispatchSdf(cmd,TgsPrep::ValidateSdf);
        if(raw->sdf->count!=raw->sdf->patches) prep.dispatchSdf(cmd,TgsPrep::CheckSdfSpan);
    }
    if(raw && raw->primitives) prep.gatherPrimitives(cmd);
    if(raw && raw->sdf) prep.dispatchSdf(cmd,TgsPrep::GatherSdf);
    if(plan) routing.record(cmd,*plan);
    if(stream)
    {
        hasContacts = true;
        hasPrep = raw!=NULL;
        dispatch(ClaimInputs);
        if(hasPrep) prep.dispatch(cmd,TgsPrep::Headers);
        if(plan) routing.allocateRows(cmd);
        contacts.validate(cmd);
        dispatch(CheckOutputs);
        if(jointInput) contacts.generateJoints(cmd);
        // Row counts depend on friction correlation. Validate all ranges and
        // ownership on the device before any row writes or velocity updates.
        if(hasPrep) prep.dispatch(cmd,TgsPrep::Rows);
    }
    else dispatch(Validate);
    if(shared)
    {
        const Buffer* bindings[]={stream?&stream->data:&input->frames,&shared->sharedScratch,&shared->sharedRefs,&status};
        merge.updateBindings(bindings,4);
        if(shared->linkJobs && shared->p.tgs)
        {
            bindings[0]=&bodies;
            merge.updateBindings(bindings,4,rotationSet);
        }
        coupled=shared;
        routeGeneration=shared->routeGeneration;
        mp={PxU32(total),p.start,p.slabs,shared->rp.headers,p.averageBase,shared->rp.ring,0,0,0,0,0,0,0};
        contacts.params.inPlace=1;
        mergeRoutes();
    }
    dispatch(Initialize);
    if(!coupled) dispatch(Scatter);
    return true;
}

void TgsBodies::mergeStage(MergeStage phase,PxU32 count)
{
    if(!count) return;
    const PxU32 groups=(count+63)/64,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    mp.phase=phase;
    mp.rowSize=width*64;
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
    merge.bind(cmd,phase==Rotations?rotationSet:VK_NULL_HANDLE);
    vkCmdPushConstants(cmd,merge.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(mp),&mp);
    vkCmdDispatch(cmd,width,rows,1);
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
}
void TgsBodies::mergeRoutes()
{
    const PxU32 slots=(mp.total-mp.start)*mp.slabs;
    mergeStage(Reset,slots);
    const auto& ends=coupled->ends;
    const PxU32 count=PxMax(ends.size(),rigidPartitions());
    for(PxU32 i=0;i<count;++i)
    {
        mp.partition=i;
        mp.rigidCount=i<rigidPartitions()?contacts.ends[i]*32-mp.rigidFirst:0;
        mp.extCount=i<ends.size()?ends[i]-mp.extFirst:0;
        mergeStage(Claim,mp.rigidCount+mp.extCount);
        mp.rigidFirst+=mp.rigidCount;
        mp.extFirst+=mp.extCount;
    }
    mergeStage(Remap,slots);
    mergeStage(Publish,slots);
    mergeStage(Sync,1);
}
void TgsBodies::solveRigidPartition(PxU32 i)
{
    if(i>=rigidPartitions()) return;
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
    contacts.dispatch(cmd,TgsContacts::Solve,i?contacts.ends[i-1]:0,contacts.ends[i]);
}
bool TgsBodies::solveMixedContacts(float elapsed,bool velocityIteration,bool friction,bool deferStatic)
{
    if(!coupled || !coupled->sharedPool || !coupled->velocityPublished || routeGeneration!=coupled->routeGeneration) return false;
    contacts.params.skipFriction=PxU32(!friction);
    if(coupled->linkJobs && coupled->p.tgs) mergeStage(Rotations,coupled->dynamicCount);
    if(!coupled->recordPool(cmd,elapsed,velocityIteration,friction,true,true,this)) return false;
    if(hasContacts && !deferStatic) contacts.solveStatic(cmd);
    return true;
}

void TgsBodies::dispatch(Stage stage)
{
    if(hasFrame && frame.freePgs && (stage==Initialize || stage==Scatter || stage==WriteBack))
        return;
    // Separate scatter from integration so inertia and rotation are evaluated
    // once per body, even when there are many more slabs than subgroup lanes.
    const PxU32 slots = (params.total-params.start)*params.slabs;
    PxU32 count = params.total;
    if(stage==Validate || stage==Scatter || stage==ClaimInputs || stage==CheckOutputs) count = slots;
    // Mixed slots are seeded from the accelerated global planes at
    // solve time, including bodies seen only by extended constraints.
    if(stage==Accelerate && !coupled) count += slots;
    if(!count) return;
    const PxU32 groups = (count+127)/128;
    const PxU32 rows = (groups+65534)/65535;
    const PxU32 width = (groups+rows-1)/rows;
    params.op = stage==Accelerate && coupled ? AccelerateGlobal : stage;
    params.rowSize = width*128;
    bind();
    vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(params),&params);
    vkCmdDispatch(cmd,width,rows,1);
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
}

void TgsBodies::reduce(bool deferStatic)
{
    if(!hasFrame || !frame.freePgs) average.record(cmd);
    dependency(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT);
    if(hasContacts && !deferStatic) contacts.solveStatic(cmd);
}

void TgsBodies::propagate(bool velocityIteration)
{
    if(!velocityIteration && !params.pgs) dispatch(Integrate);
    if(!coupled) dispatch(Scatter);
}

bool TgsBodies::solveContactIsland(PxU32 positionIterations, PxU32 velocityIterations, bool substepForces,
                                   const ArticulationIterations* articulations,IslandIterations* particles,
                                   bool sceneClearedMask)
{
    if((!hasContacts && !hasFrame) || !positionIterations || (hasFrame && bool(frame.params.substepForces)!=substepForces))
    {
        PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Missing TGS input, zero iterations or inconsistent force mode");
        return false;
    }
    if(hasFrame && frame.freePgs && (articulations || particles)) return false;
    if(articulations && (!articulations->pass || articulations->tgs==bool(params.pgs) ||
                         articulations->substeps!=substepForces)) return false;
    if(coupled && (!articulations || articulations->pass!=coupled || !coupled->sharedPool ||
                   routeGeneration!=coupled->routeGeneration || bool(coupled->p.substeps)!=substepForces ||
                   (coupled->p.tgs && coupled->p.setup!=3))) return false;
    if(!coupled && articulations && articulations->pass->dynamicCount) return false;
    PxU32 iteration=0;
    auto solve=[&](float time,bool velocity,bool friction)
    {
        if(coupled)
        {
            if(!coupled->recordOutputVelocity(cmd)) return false;
            // The first partition reads the unmodified snapshot. Later
            // partitions see both rigid and pending particle impulses.
            if(particles) particles->beforeInternal();
            if(!solveMixedContacts(time,velocity,friction,true)) return false;
        }
        else
        {
            contacts.params.skipFriction=PxU32(!friction);
            // With one slab the only possible bit is bit zero. Both
            // countSlabs() and average use max(1, popcount(mask)), so the
            // mark pass cannot affect either result. This requires a fresh
            // scene mask with no other contributors or external readers.
            if(sceneClearedMask && hasContacts && params.slabs==1 &&
               !contacts.joints && !articulations && !particles)
            {
                contacts.params.elapsed=time;
                contacts.params.minPen=velocity?0.0f:-PX_MAX_F32;
            }
            else markContacts(time,velocity?0.0f:-PX_MAX_F32);
            solveContacts();
            reduce(true);
        }
        if(articulations && !articulations->solveInternal(cmd,time,velocity,friction)) return false;
        if(particles && !particles->iterate(iteration++)) return false;
        if(hasContacts) contacts.solveStatic(cmd);
        return true;
    };
    float elapsed = 0;
    for(PxU32 i=0;i<positionIterations;++i)
    {
        if(substepForces) accelerate();
        if(articulations && !articulations->beforeContacts(cmd,elapsed,false)) return false;
        const bool friction=!params.pgs || frictionEveryIteration || positionIterations-i<=3;
        if(!solve(elapsed,false,friction)) return false;
        if(articulations && !articulations->advance(cmd,false,i+1==positionIterations)) return false;
        propagate(false);
        if(!params.pgs) elapsed += params.gravityDt.w;
    }
    // Motion for CCD must be saved before the velocity-only iterations.
    writeBack();
    for(PxU32 i=0;i<velocityIterations;++i)
    {
        if(articulations && !articulations->beforeContacts(cmd,elapsed,true)) return false;
        if(!solve(elapsed,true,true)) return false;
        if(articulations && !articulations->advance(cmd,true,false)) return false;
        propagate(true);
    }
    if(coupled) mergeStage(Sync,1);
    writeContactReports();
    if(articulations && articulations->pass->hasHistory && !articulations->pass->recordContactReports(cmd)) return false;
    if(particles && !particles->finishIterations()) return false;
    finishFrame();
    return true;
}
} }
