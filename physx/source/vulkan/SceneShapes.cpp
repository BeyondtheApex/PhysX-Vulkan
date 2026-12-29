// SPDX-License-Identifier: Apache-2.0
#include "SceneShapes.h"
#include "SceneBodies.h"
#include "SceneArticulationRead.h"
#include "ScScene.h"
#include "ScArticulationSim.h"
#include "ScArticulationCore.h"
#include "BpAABBManagerBase.h"
#include "SceneDynamics.h"
#include "DyIslandManager.h"
#include "ScBodySim.h"
#include "ScShapeSim.h"
#include "GuBounds.h"
#include "geometry/PxConvexMesh.h"

namespace physx { namespace vk {
namespace {
constexpr PxU32 verticesPerBlock=64;
constexpr VkPipelineStageFlags gpu=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
void order(VkCommandBuffer target,bool host=false)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask=host ? VK_ACCESS_HOST_READ_BIT :
        b.srcAccessMask|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(target,gpu,host ? VK_PIPELINE_STAGE_HOST_BIT : gpu,0,1,&b,0,nullptr,0,nullptr);
}
template<class T> bool append(PxArray<T>& list,const T& value)
{
    if(list.size()==list.capacity() && !list.reserve(PxMax(16u,list.size()*2))) return false;
    list.pushBack(value);
    return true;
}
template<class T> bool cover(PxArray<T>& list,PxU32 index,const T& initial)
{
    return index<list.size() || (index<0x40000000u && list.resize(PxMax(index+1,PxMax(16u,list.size()*2)),initial));
}
}

SceneShapes::~SceneShapes()
{
    saved.destroy(pass.device);
    shapes.destroy(pass.device);
    points.destroy(pass.device);
    previousShapes.destroy(pass.device);
    previousPoints.destroy(pass.device);
}

void SceneShapes::beginWrite()
{
    discardDistances();
    PX_ASSERT(!writing);
    writing=true;
    cache.swap(saved);
    begin();
}

void SceneShapes::finishWrite(bool submitted,bool success)
{
    if(!writing) return;
    if(submitted) publish();
    else
    {
        // The descriptor edits and migrations were never submitted.
        // Rebuild from the SDK on the next collection.
        owners.clear();
        hulls.clear();
        freeBlocks.clear();
        blocks=0;
        previousShapes.destroy(pass.device);
        previousPoints.destroy(pass.device);
    }
    if(!success) cache.swap(saved);
    else
    {
        for(PxU32 i=0;i<cache.active.size();++i)
            if(!cache.result(i).updated) cache.invalidate(cache.active[i]);
    }
    writing=false;
}

void SceneShapes::invalidate(PxU32 id)
{
    discardDistances();
    cache.invalidate(id);
    if(id>=owners.size()) return;
    // The SDK keeps the immutable mesh alive through the attached shape.
    // End this association before releasing its element ID or geometry.
    if(const PxConvexMesh* mesh=owners[id].hull)
    {
        Hull& h=hulls[mesh];
        if(!--h.users)
        {
            freeBlocks.pushBack(h.block);
            hulls.erase(mesh);
        }
    }
    owners[id]=Owner();
}

bool SceneShapes::begin(PxU32 directCount)
{
    boundSlots=false;
    linkState=nullptr;
    linkShapes=trees=links=0;
    const bool retain=directCount && !writing && cache.published && directCount==cache.active.size();
    cache.published=false;
    if(!retain) cache.active.clear();
    descriptors.clear();
    edited.clear();
    newHulls.clear();
    return retain;
}

bool SceneShapes::describe(PxU32 id,PxU32 node,const PxsShapeCore& shape)
{
    const auto& g=shape.mGeometry.getGeometry();
    const auto& t=shape.getTransform();
    const PxBounds3 bounds=Gu::computeBounds(g,PxTransform(PxIdentity));
    RigidShape info={};
    info.rotation={t.q.x,t.q.y,t.q.z,t.q.w};
    PxMemCopy(info.position,&t.p,12);
    PxMemCopy(info.minimum,&bounds.minimum,12);
    PxMemCopy(info.maximum,&bounds.maximum,12);
    info.node=node;
    info.type=PxU32(g.getType());
    Owner& owner=owners[id];
    owner.node=node;
    if(g.getType()==PxGeometryType::eCONVEXMESH)
    {
        const auto& geo=static_cast<const PxConvexMeshGeometry&>(g);
        const PxConvexMesh* mesh=geo.convexMesh;
        if(!mesh) return false;
        if(mesh->isGpuCompatible())
        {
            info.vertices=mesh->getNbVertices();
            if(!info.vertices || info.vertices>verticesPerBlock) return false;
            if(!hulls.find(mesh))
            {
                PxU32 block;
                if(freeBlocks.size()) block=freeBlocks.popBack();
                else
                {
                    if(blocks>=pass.ctx.properties.limits.maxStorageBufferRange/(verticesPerBlock*16) ||
                       (blocks>=freeBlocks.capacity() && !freeBlocks.reserve(PxMax(16u,blocks*2)))) return false;
                    block=blocks++;
                }
                if(!hulls.insert(mesh,{block,0}) || !append(newHulls,mesh)) return false;
            }
            Hull& h=hulls[mesh];
            ++h.users;
            owner.hull=mesh;
            info.first=h.block*verticesPerBlock;
            PxMemCopy(info.scale,&geo.scale.scale,12);
            const PxQuat q=geo.scale.rotation;
            info.scaleRotation={q.x,q.y,q.z,q.w};
        }
    }
    return append(descriptors,info) && append(edited,id);
}

PxU32 SceneShapes::singleElement(const PxsRigidBody& rigid)
{
    // Bulk publication marks each ID in BP. Query-only, off-BP and
    // frozen shapes always use collect() and the original SDK walk.
    return directSingleElement(rigid);
}

PxU32 SceneShapes::directSingleElement(const PxsRigidBody& rigid)
{
    // Direct never downloads freeze/activation bits from the solver. Any
    // host transition or a shape outside BP requires the full SDK walk.
    if(rigid.mInternalFlags&PxsRigidBody::eSLEEPING_FLAGS) return PX_MAX_U32;
    const auto& body=*reinterpret_cast<const Sc::BodySim*>(reinterpret_cast<const PxU8*>(&rigid)-Sc::BodySim::getRigidBodyOffset());
    if(body.getNbElements()!=1) return PX_MAX_U32;
    const auto& shape=*static_cast<const Sc::ShapeSim*>(body.getElements()[0]);
    if(!shape.isInBroadPhase() || !(shape.getFlags()&PxU32(PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eTRIGGER_SHAPE)))
        return PX_MAX_U32;
    return shape.getElementID();
}

bool SceneShapes::collectSingle(PxU32 id,PxU32 node)
{
    if(id>=owners.size() || owners[id].node!=node || id>=cache.indices.size()) return false;
    const PxU32 index=cache.indices[id];
    if(index<cache.active.size() && cache.active[index]==id) return false;
    if(!append(cache.active,id)) return false;
    cache.indices[id]=cache.active.size()-1;
    return true;
}

bool SceneShapes::collect(const PxsRigidBody& rigid,PxU32 node)
{
    const auto& body=*reinterpret_cast<const Sc::BodySim*>(reinterpret_cast<const PxU8*>(&rigid)-Sc::BodySim::getRigidBodyOffset());
    for(PxU32 i=0;i<body.getNbElements();++i)
    {
        const auto& shape=*static_cast<const Sc::ShapeSim*>(body.getElements()[i]);
        if(!(shape.getFlags() & PxU32(PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eTRIGGER_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE))) continue;
        if(!collectShape(shape,node)) return false;
    }
    return true;
}

bool SceneShapes::collectShape(const Sc::ShapeSimBase& shape,PxU32 node)
{
    const PxU32 id=shape.getElementID();
    if(id>=pass.ctx.properties.limits.maxStorageBufferRange/sizeof(RigidShape) ||
       !cover(owners,id,Owner()) || !cover(cache.indices,id,PX_MAX_U32)) return false;
    if(owners[id].node!=node)
    {
        invalidate(id);
        if(!describe(id,node,shape.getCore())) return false;
    }
    const PxU32 index=cache.indices[id];
    if(index<cache.active.size() && cache.active[index]==id) return false;
    cache.indices[id]=cache.active.size();
    return append(cache.active,id);
}

PxU32 SceneShapes::deviceNode(const Sc::BodySim& body,const SceneBodies& bodies,const SceneArticulationRead& registry)
{
    if(body.isKinematic()) return PX_MAX_U32;
    if(!body.isArticulationLink())
    {
        const PxU32 node=body.getNodeIndex().index();
        return bodies.hasBody(node)?node:PX_MAX_U32;
    }
    auto* tree=body.getArticulation();
    if(!tree || !registry.state) return PX_MAX_U32;
    const PxU32 index=tree->getCore().getCore().gpuRemapIndex;
    if(index>=registry.objects.size()) return PX_MAX_U32;
    const auto& entry=registry.objects[index];
    if(entry.owner!=tree || !entry.published) return PX_MAX_U32;
    const PxU32 j=body.getNodeIndex().articulationLinkId();
    if(j>=tree->getArticulationData().getLinkCount() || tree->getBodies()[j]!=&body) return PX_MAX_U32;
    return linkTag|(entry.deviceBase+12*j);
}

bool SceneShapes::editedShape(const Sc::BodySim& body,const SceneBodies& bodies,const SceneArticulationRead& registry)
{
    if(deviceNode(body,bodies,registry)==PX_MAX_U32) return false;
    discardDistances();
    pendingEdits=true;
    return true;
}

// In Direct scenes a local edit must use the last device pose. The SDK
// update task only knows the original host pose. Consume only dirty BP
// elements, after pose writes and automatic link updates have had a chance
// to publish their own bounds and remove the corresponding dirty bits.
bool SceneShapes::refresh(Sc::Scene& scene,const SceneBodies& bodies,const SceneArticulationRead& registry)
{
    if(!pendingEdits) return true;
    auto& dirty=scene.getDirtyShapeSimMap();
    auto& bp=*scene.getAABBManager();
    auto collectDirty=[&](bool link) {
        PxBitMap::Iterator it(dirty);
        PxU32 id;
        while((id=it.getNext())!=PxBitMap::Iterator::DONE)
        {
            const auto* shape=reinterpret_cast<const Sc::ShapeSim*>(bp.getUserData(id));
            const auto* body=shape?shape->getBodySim():nullptr;
            if(!body || !shape->isInBroadPhase() || link!=body->isArticulationLink()) continue;
            const PxU32 node=deviceNode(*body,bodies,registry);
            if(node==PX_MAX_U32) continue;
            if(!writing) beginWrite();
            if(!collectShape(*shape,node)) return false;
        }
        return true;
    };
    bool ok=collectDirty(true);
    if(ok && writing) endLinks(*registry.state,0,PxU32(registry.state->size/16));
    ok=ok && collectDirty(false);
    if(writing)
    {
        // Resident rows are validated by the SDK owner table rather than
        // an active island slot, including shapes on sleeping actors.
        const bool submitted=ok && init() && pass.begin() &&
            record(pass.cmd,bodies.scene(),bodies.nodeCapacity(),PX_MAX_U32,0) && pass.finish();
        ok=submitted && static_cast<const PxU32*>(cache.host.mapped)[cache.active.size()*16]==0;
        if(ok)
        {
            for(PxU32 i=0;i<cache.active.size();++i)
            {
                const PxU32 id=cache.active[i];
                const auto* shape=reinterpret_cast<const Sc::ShapeSim*>(bp.getUserData(id));
                publishWrittenShape(scene,*shape,cache.result(i));
                saved.invalidate(id);
            }
        }
        // Keep all unrelated shapes resident. Only the new bounds and
        // transforms above need a host upload during the next collision.
        finishWrite(submitted,false);
    }
    pendingEdits=!ok;
    return ok;
}

bool SceneShapes::grow(Buffer& buffer,VkDeviceSize bytes,Buffer* previous,bool host)
{
    if(buffer.size>=bytes) return true;
    const VkDeviceSize limit=pass.ctx.properties.limits.maxStorageBufferRange;
    if(bytes>limit) return false;
    Buffer next;
    if(!next.create(pass.ctx,PxMin(limit,PxMax<VkDeviceSize>(256,bytes+bytes/2)),host,false,host))
    {
        next.destroy(pass.device);
        return false;
    }
    if(previous) *previous=buffer;
    else buffer.destroy(pass.device);
    buffer=next;
    return true;
}

// Mirror ScCCD's active maps and frozen/dual-CCD rules. A Direct write
// changes device velocity without updating PxsBodyCore. Read that velocity
// in the shader, even on frames with no other shape edits. The SDK BP/NP
// share one array of distances, so only one float per element returns.
bool SceneShapes::contactDistances(Sc::Scene& scene,const SceneBodies& bodies,const SceneArticulationRead& registry,
                                   const IG::IslandSim& islands,const PxBitMap& rigid,const PxBitMap& treesMap,float dt)
{
    struct Distance
    {
        PxU32 node,mask;
        float offset,dt;
        PxVec3 extents;
        PxU32 id;
        PxVec3 linear;
        PxU32 simulationShape;
        PxVec3 angular;
        float integrated;
    };
    static_assert(sizeof(Distance)==64,"CCD shader input rows");
    PxArray<Distance> work;
    auto collectBody=[&](const Sc::BodySim& sim) {
        const PxsRigidBody& body=sim.getLowLevelBody();
        const auto flags=body.getCore().mFlags;
        if(!(flags&PxRigidBodyFlag::eENABLE_SPECULATIVE_CCD) || (body.mInternalFlags&PxsRigidBody::eFROZEN))
            return true;
        Distance d={};
        d.dt=dt;
        d.node=bodies.deviceMotion()?deviceNode(sim,bodies,registry):PX_MAX_U32;
        if(d.node!=PX_MAX_U32)
        {
            if((d.node&linkTag) || !bodies.needsReset(d.node)) d.mask|=3;
            // Queued writes choose components on device. The first step
            // after a kinematic transition must also supply both defaults.
            else if(bodies.hasWriteMask(d.node)) d.mask|=8;
        }
        if(flags&PxRigidBodyFlag::eENABLE_CCD) d.mask|=4;
        if(!(d.mask&1)) d.linear=body.getLinearVelocity();
        if(!(d.mask&2)) d.angular=body.getAngularVelocity();
        for(PxU32 i=0;i<sim.getNbElements();++i)
        {
            const auto& shape=*static_cast<const Sc::ShapeSim*>(sim.getElements()[i]);
            d.id=shape.getElementID();
            d.offset=shape.getContactOffset();
            d.simulationShape=shape.getFlags()&PxShapeFlag::eSIMULATION_SHAPE;
            d.extents=scene.getBoundsArray().getBounds(d.id).getExtents();
            if(!append(work,d)) return false;
        }
        return true;
    };
    PxBitMap::Iterator rigids(rigid),articulations(treesMap);
    PxU32 node;
    while((node=rigids.getNext())!=PxBitMap::Iterator::DONE)
    {
        const auto* body=getRigidBodyFromIG(islands,PxNodeIndex(node));
        if(!body) return false;
        const auto* sim=reinterpret_cast<const Sc::BodySim*>(reinterpret_cast<const PxU8*>(body)-Sc::BodySim::getRigidBodyOffset());
        if(!collectBody(*sim)) return false;
    }
    while((node=articulations.getNext())!=PxBitMap::Iterator::DONE)
    {
        auto* tree=Sc::getArticulationSim(islands,PxNodeIndex(node));
        if(!tree) return false;
        for(PxU32 i=0;i<tree->getNbBodies();++i)
            if(!collectBody(*tree->getBodies()[i])) return false;
    }
    const PxU32 count=work.size();
    const Distances prior=available;
    discardDistances();
    if(!count) return true;
    // The final shape dispatch can supply this same distance directly.
    // Accept a whole batch only with unchanged owners, bounds and timestep.
    // Edited motion, links, hybrid CCD and uncertain history take the normal
    // velocity gather. A single missing row invalidates the entire shortcut.
    const PxU32 stamp=scene.getTimeStamp();
    const float offset=work[0].offset;
    bool eligible=bodies.deviceMotion() && !pendingEdits && !writing && dt>0.f;
    bool hit=eligible && prior.count==count && prior.stamp+1==stamp &&
             prior.step==dt && prior.offset==offset && cache.published && cache.active.size()==count;
    if(eligible)
    {
        for(auto& d:work)
        {
            eligible=d.offset==offset && !(d.mask&4) && (d.node==PX_MAX_U32 || !(d.node&linkTag));
            if(!eligible) { hit=false; break; }
            if(!hit) continue;
            const PxU32 slot=cache.match(d.id,scene.getBoundsArray().getBounds(d.id));
            hit=d.mask==3 && d.node!=PX_MAX_U32 && d.id<owners.size() && owners[d.id].node==d.node &&
                slot!=PX_MAX_U32 && cache.result(slot).updated;
            if(hit)
                PxMemCopy(&d.integrated,static_cast<const PxU32*>(cache.host.mapped)+count*16+1+slot,4);
        }
        if(eligible) requested={stamp,count,dt,offset};
    }
    auto commit=[&](const float* result) {
        for(PxU32 i=0;i<count;++i)
        {
            const float value=result?result[i]:work[i].integrated;
            if(!PxIsFinite(value) || value<0.f) return false;
        }
        auto& changed=scene.getAABBManager()->getChangedAABBMgActorHandleMap();
        for(PxU32 i=0;i<count;++i)
        {
            const auto& d=work[i];
            scene.updateContactDistance(d.id,result?result[i]:d.integrated);
            if(d.simulationShape) changed.growAndSet(d.id);
        }
        return true;
    };
    if(hit) return commit(nullptr);
    // Reuse the spare write bank without evicting any integrated shapes.
    const VkDeviceSize bytes=VkDeviceSize(count)*sizeof(Distance);
    const VkDeviceSize resultBytes=VkDeviceSize(count)*4;
    if(writing || !init() || !grow(saved.host,bytes,nullptr,true) ||
       !grow(saved.gpu,bytes+((resultBytes+15)&~VkDeviceSize(15))) || !pass.begin()) return false;
    saved.published=false;
    PxMemCopy(saved.host.mapped,work.begin(),size_t(bytes));
    const Buffer* live=registry.state;
    const Buffer* streams[]={bodies.scene().handle?&bodies.scene():&saved.gpu,
                             live && live->handle?live:&saved.gpu,&saved.gpu,&saved.gpu};
    pass.updateBindings(streams,4);
    const VkBufferCopy upload={0,0,bytes},read={bytes,0,resultBytes};
    order(pass.cmd);
    vkCmdCopyBuffer(pass.cmd,saved.host.handle,saved.gpu.handle,1,&upload);
    order(pass.cmd);
    pass.bind();
    const PxU32 groups=(count+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
    const Params p={bodies.nodeCapacity(),count,0,width*128,0,0,0,PxU32(bytes/16),0,count,
                    0,live?PxU32(live->size/16):0u,0.f,0.f};
    vkCmdPushConstants(pass.cmd,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    vkCmdDispatch(pass.cmd,width,height,1);
    order(pass.cmd);
    vkCmdCopyBuffer(pass.cmd,saved.gpu.handle,saved.host.handle,1,&read);
    order(pass.cmd,true);
    if(!pass.finish()) return false;
    const auto* result=static_cast<const float*>(saved.host.mapped);
    return commit(result);
}

bool SceneShapes::init()
{
    if(!pass.pipeline)
    {
        static const PxU32 code[]={
#include "SceneShapes.inl"
        };
        if(!pass.create(code,sizeof(code),sizeof(Params),4,&linkSet)) return false;
    }
    return true;
}

bool SceneShapes::record(VkCommandBuffer target,const Buffer& scene,PxU32 capacity,PxU32 firstDynamic,PxU32 total,
                         VkBuffer writeStatus,bool retainedIds)
{
    if(writing!=(writeStatus!=VK_NULL_HANDLE || firstDynamic==PX_MAX_U32)) return false;
    const PxU32 count=cache.active.size();
    if(!count) return true;
    if(!init()) return false;
    const VkDeviceSize outputBytes=VkDeviceSize(count)*sizeof(RigidShapeResult);
    const VkDeviceSize idBytes=((VkDeviceSize(count)+3)/4)*16;
    const VkDeviceSize descriptorBytes=VkDeviceSize(edited.size())*sizeof(RigidShape);
    VkDeviceSize uploadBytes=idBytes+descriptorBytes;
    for(const auto* hull:newHulls) uploadBytes+=VkDeviceSize(hull->getNbVertices())*sizeof(TgsVector);
    const VkDeviceSize maxShapes=pass.ctx.properties.limits.maxStorageBufferRange/sizeof(RigidShape);
    // Results overwrite [0,outputBytes), never the following ID list.
    // If an allocation or write bank changed, upload the verified IDs.
    retainedIds=retainedIds && !writing && !linkShapes && !edited.size() &&
                cache.gpu.handle && cache.gpu.size>=outputBytes+idBytes+16;
    if(!grow(cache.gpu,outputBytes+idBytes+16) ||
       !grow(cache.host,PxMax(outputBytes+16,uploadBytes),nullptr,true) ||
       !grow(shapes,PxMin<VkDeviceSize>(owners.size(),maxShapes)*sizeof(RigidShape),&previousShapes) ||
       !grow(points,PxMax<VkDeviceSize>(16,VkDeviceSize(blocks)*verticesPerBlock*16),&previousPoints) ||
       !regions.reserve(PxMax(writing ? count : 1u,PxMax(edited.size(),newHulls.size())))) return false;

    // All uploads precede the dense readback into this same host buffer.
    auto* bytes=static_cast<PxU8*>(cache.host.mapped);
    if(!retainedIds) PxMemCopy(bytes,cache.active.begin(),size_t(count)*4);
    order(target);
    if(previousShapes.handle || previousPoints.handle)
    {
        auto migrate=[&](const Buffer& from,const Buffer& to) {
            if(!from.handle) return;
            const VkBufferCopy region={0,0,from.size};
            vkCmdCopyBuffer(target,from.handle,to.handle,1,&region);
        };
        migrate(previousShapes,shapes);
        migrate(previousPoints,points);
        order(target);
    }
    if(edited.size())
    {
        PxMemCopy(bytes+idBytes,descriptors.begin(),size_t(descriptorBytes));
        regions.clear();
        for(PxU32 i=0;i<edited.size();++i)
        {
            const VkDeviceSize dst=VkDeviceSize(edited[i])*sizeof(RigidShape);
            if(i && edited[i]==edited[i-1]+1) regions.back().size+=sizeof(RigidShape);
            else regions.pushBack({idBytes+VkDeviceSize(i)*sizeof(RigidShape),dst,sizeof(RigidShape)});
        }
        vkCmdCopyBuffer(target,cache.host.handle,shapes.handle,regions.size(),regions.begin());
    }
    if(newHulls.size())
    {
        regions.clear();
        VkDeviceSize offset=idBytes+descriptorBytes;
        for(const auto* hull:newHulls)
        {
            auto* dst=reinterpret_cast<TgsVector*>(bytes+offset);
            const auto* vertices=hull->getVertices();
            const PxU32 n=hull->getNbVertices();
            for(PxU32 i=0;i<n;++i) dst[i]={vertices[i].x,vertices[i].y,vertices[i].z,0};
            const auto block=hulls[hull].block;
            regions.pushBack({offset,VkDeviceSize(block)*verticesPerBlock*16,VkDeviceSize(n)*16});
            offset+=VkDeviceSize(n)*16;
        }
        vkCmdCopyBuffer(target,cache.host.handle,points.handle,regions.size(),regions.begin());
    }
    if(writeStatus)
    {
        // Preserve untouched resident shapes, even across several writes
        // before the next step. Empty slots remain explicitly invalid.
        vkCmdFillBuffer(target,cache.gpu.handle,0,outputBytes,0);
        regions.clear();
        for(PxU32 i=0;i<count;++i)
        {
            const PxU32 old=saved.find(cache.active[i]);
            if(old==PX_MAX_U32) continue;
            const VkDeviceSize src=VkDeviceSize(old)*64,dst=VkDeviceSize(i)*64;
            if(regions.size() && regions.back().srcOffset+regions.back().size==src &&
               regions.back().dstOffset+regions.back().size==dst) regions.back().size+=64;
            else regions.pushBack({src,dst,64});
        }
        if(regions.size())
        {
            order(target);
            vkCmdCopyBuffer(target,saved.gpu.handle,cache.gpu.handle,regions.size(),regions.begin());
        }
    }
    // Only use spare capacity. Keep all published shape and status offsets
    // unchanged. The next step consumes the distances once or ignores them.
    available={};
    const bool exportDistances=!writing && !linkShapes && requested.count==count &&
        cache.gpu.size>=outputBytes+2*idBytes+16 && cache.host.size>=outputBytes+4+VkDeviceSize(count)*4;
    if(exportDistances) available=requested;
    requested={};
    const VkBufferCopy ids={0,outputBytes,VkDeviceSize(count)*4};
    if(!retainedIds) vkCmdCopyBuffer(target,cache.host.handle,cache.gpu.handle,1,&ids);
    vkCmdFillBuffer(target,cache.gpu.handle,outputBytes+idBytes,16,0);
    order(target);
    auto dispatch=[&](const Buffer& input,PxU32 first,PxU32 end,VkDescriptorSet set)
    {
        const Buffer* streams[]={&input,&shapes,&points,&cache.gpu};
        pass.updateBindings(streams,4,set);
        pass.bind(target,set);
        const PxU32 groups=(end-first+127)/128,height=(groups+65534)/65535,width=(groups+height-1)/height;
        const Params p={capacity,count,blocks*verticesPerBlock,width*128,firstDynamic,total,
                        PxU32(shapes.size/sizeof(RigidShape)),PxU32((outputBytes+idBytes)/16),
                        first,end,set==linkSet?trees:0u,set==linkSet?links:0u,available.step,available.offset};
        vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
        vkCmdDispatch(target,width,height,1);
        order(target);
    };
    if(linkShapes) dispatch(*linkState,0,linkShapes,linkSet);
    if(count>linkShapes) dispatch(scene,linkShapes,count,pass.set);
    const VkBufferCopy reads[]={{0,0,outputBytes},{outputBytes+idBytes,outputBytes,4},
                                {outputBytes+idBytes+16,outputBytes+4,VkDeviceSize(count)*4}};
    vkCmdCopyBuffer(target,cache.gpu.handle,cache.host.handle,exportDistances?3:2,reads);
    if(writeStatus)
    {
        const VkBufferCopy status={outputBytes+idBytes,4,4};
        vkCmdCopyBuffer(target,cache.gpu.handle,writeStatus,1,&status);
    }
    order(target,true);
    return true;
}

PxU32 SceneShapes::publish()
{
    previousShapes.destroy(pass.device);
    previousPoints.destroy(pass.device);
    if(!cache.active.size()) return 0;
    const auto* status=static_cast<const PxU32*>(cache.host.mapped)+cache.active.size()*16;
    cache.published=*status==0;
    return *status;
}
} }
