// SPDX-License-Identifier: Apache-2.0
#include "SurfacePins.h"
#include "ConvexCoreShape.h"
#include "SceneSurfaces.h"
#include "SceneSDF.h"
#include "NpShape.h"
#include "CmTransformUtils.h"
#include "SurfaceTopology.h"
#include "geometry/PxSphereGeometry.h"
#include "geometry/PxBoxGeometry.h"
#include "geometry/PxHeightFieldGeometry.h"
#include "geometry/PxHeightField.h"
#include "geometry/PxCapsuleGeometry.h"
#include "DyCpuGpuBiasCoefficient.h"
#include "VolumeAnchors.h"
#include "VolumeIsland.h"
#include "NpDeformableSurface.h"
#include "NpFactory.h"
#include "NpActor.h"
#include "NpRigidStatic.h"
#include "PxRigidActor.h"
#include "PxArticulationReducedCoordinate.h"
#include "PxArticulationLink.h"
#include "PxMaterial.h"
#include "foundation/PxInlineArray.h"
#include "ScActorSim.h"
#include "ScBodySim.h"
#include "NpScene.h"
#include "GuTriangleMesh.h"
#include "geometry/PxTriangleMeshGeometry.h"
#include "FemFilter.h"

namespace physx { namespace vk {
namespace {
using Type=PxDeformableAttachmentTargetType;
const Sc::BodyCore& driverCore(const PxRigidActor* body)
{
    return *getBodyCore(body);
}
bool invalid(const char* reason)
{
    PxGetFoundation().error(PxErrorCode::eINVALID_PARAMETER,PX_FL,"Vulkan surface pin: %s",reason);
    return false;
}
struct Pin { PxU32 ids[4]; PxVec4 weights,point,prepared; };
static_assert(sizeof(Pin)==64,"Surface pin layout");
void barrier(VkCommandBuffer target)
{
    VkMemoryBarrier b={};
    b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask=VK_ACCESS_MEMORY_READ_BIT|VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(target,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0,1,&b,0,nullptr,0,nullptr);
}
}

class SurfacePin final : public RigidAnchor
{
public:
    struct Entry { PxU32 index; PxVec4 w; PxVec3 point; };
    PxArray<Entry> entries;
    PxTransform pose=PxTransform(PxIdentity);
    NpDeformableSurface* actor=nullptr;
    PxU32 side=0,driverId=0,edge=PX_MAX_U32;
    bool triangle=false,world=false,bound=false;
    PxTransform endpoint=PxTransform(PxIdentity);
    const PxRigidActor* driver() const
    {
        return getBodyCore(rigid)?rigid:nullptr;
    }
    void refresh() override
    {
        const auto* scene=actor?actor->getNpScene():nullptr;
        bound=scene && (world || (rigid && NpActor::getFromPxActor(*rigid).getNpScene()==scene));
        // The stock SDK binds static points in world space and moving
        // points in the mass frame. Rebind on insertion or updatePose.
        if(!bound || !rigid) return;
        if(const auto* body=driver())
        {
            const auto& core=driverCore(body);
            endpoint=core.getBody2Actor();
            // A scene-query-only dynamic has no simulation node. The
            // transition back to simulation refreshes the attachment.
            if(!core.getSim()) { bound=false; return; }
            if(edge==PX_MAX_U32) edge=actor->vulkan().connect(core.getInternalIslandNodeIndex());
        }
        else endpoint=rigid->getGlobalPose();
    }
    void disconnect() override
    {
        if(bound) actor->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
        if(edge!=PX_MAX_U32) actor->vulkan().disconnect(edge);
        edge=PX_MAX_U32;
        bound=false;
    }
    void getActors(PxActor*& a,PxActor*& b) const override
    {
        (side?b:a)=actor;
        (side?a:b)=rigid;
    }
    bool writable() const
    {
        if(rigid)
        {
            const auto& target=NpActor::getFromPxActor(*rigid);
            NP_WRITE_CHECK(target.getNpScene());
            if(target.isAPIWriteForbidden()) return invalid("Cannot edit a pin during simulation.");
        }
        if(!actor) return true;
        NP_WRITE_CHECK(actor->getNpScene());
        return !actor->isAPIWriteForbidden() || invalid("Cannot edit a pin during simulation.");
    }
    void updatePose(const PxTransform& x) override
    {
        if(!writable()) return;
        if(!x.isValid()) { invalid("Invalid attachment pose."); return; }
        if(bound) actor->setWakeCounter(Sc::ScInternalWakeCounterResetValue);
        pose=x;
        refresh();
    }
    void release() override
    {
        if(!writable()) return;
        disconnect();
        if(rigid) NpActor::getFromPxActor(*rigid).removeConnector(*rigid,NpConnectorType::eAttachment,this,
                                                                 "Missing surface attachment.");
        if(actor)
        {
            actor->vulkan().pins.findAndReplaceWithLast(this);
        }
        NpFactory::getInstance().untrackVulkanAnchor(this);
        PX_DELETE_THIS;
    }
    bool load(const PxDeformableAttachmentData& d)
    {
        const PxU32 other=1-side,count=d.indices[side].count;
        if(!count || !d.pose[other].isValid() || !validAttachmentSpan(d.indices[side],count) ||
           !validAttachmentSpan(d.coords[side],triangle?count:0) || !validAttachmentSpan(d.coords[other],count) ||
           d.indices[other].count || PxU64(count)*sizeof(Pin)>actor->vulkan().ctx.properties.limits.maxStorageBufferRange)
            return invalid("Invalid attachment spans or pose.");
        pose=d.pose[other];
        const auto* shape=actor->getShape();
        const auto* mesh=shape?static_cast<const PxTriangleMeshGeometry&>(shape->getGeometry()).triangleMesh:nullptr;
        for(PxU32 i=0;i<count;++i)
        {
            const Entry e={d.indices[side].at(i),triangle?d.coords[side].at(i):PxVec4(1,0,0,0),d.coords[other].at(i).getXYZ()};
            if(!e.w.isFinite() || !e.point.isFinite() ||
               (mesh && e.index>=(triangle?mesh->getNbTriangles():mesh->getNbVertices())))
                return invalid("Invalid vertex, triangle index, weights or target point.");
            if(!entries.pushBack(e)) return false;
        }
        return true;
    }
};

PxDeformableAttachment* createSurfacePin(const PxDeformableAttachmentData& d)
{
    const PxU32 side=d.actor[0] && d.actor[0]->getConcreteType()==PxConcreteType::eDEFORMABLE_SURFACE?0:1;
    auto* target=d.actor[1-side];
    const bool world=!target && d.type[1-side]==Type::eWORLD;
    const bool moving=target && (target->getConcreteType()==PxConcreteType::eRIGID_DYNAMIC ||
                                 target->getConcreteType()==PxConcreteType::eARTICULATION_LINK);
    const bool rigid=target && d.type[1-side]==Type::eRIGID && (target->getConcreteType()==PxConcreteType::eRIGID_STATIC || moving);
    if(!d.actor[side] || d.actor[side]->getConcreteType()!=PxConcreteType::eDEFORMABLE_SURFACE || (!world && !rigid) ||
       (d.type[side]!=Type::eTRIANGLE && d.type[side]!=Type::eVERTEX))
    {
        invalid("Expected a surface vertex or triangle and a world or rigid actor endpoint.");
        return nullptr;
    }
    auto* pin=PX_NEW(SurfacePin)();
    if(!pin) return nullptr;
    pin->side=side;
    pin->triangle=d.type[side]==Type::eTRIANGLE;
    pin->actor=static_cast<NpDeformableSurface*>(d.actor[side]);
    pin->world=world;
    pin->rigid=static_cast<PxRigidActor*>(target);
    const auto* scene=pin->rigid?NpActor::getFromPxActor(*pin->rigid).getNpScene():nullptr;
    if(scene && pin->actor->getNpScene() && scene!=pin->actor->getNpScene())
    {
        invalid("Attachment endpoints belong to different scenes.");
        PX_DELETE(pin);
        return nullptr;
    }
    if(!pin->writable() || !pin->load(d) || !pin->actor->vulkan().pins.pushBack(pin))
    {
        PX_DELETE(pin);
        return nullptr;
    }
    if(pin->rigid) NpActor::getFromPxActor(*pin->rigid).addConnector(NpConnectorType::eAttachment,pin,
                                                                    "Duplicate surface attachment.");
    pin->refresh();
    NpFactory::getInstance().trackVulkanAnchor(pin);
    return pin;
}
void bindSurfacePins(NpDeformableSurface& actor,bool joined)
{
    for(auto* pin:actor.vulkan().pins) joined?pin->refresh():pin->disconnect();
}
void orphanSurfacePins(NpDeformableSurface& actor)
{
    auto& pins=actor.vulkan().pins;
    for(auto* pin:pins) { pin->disconnect(); pin->actor=nullptr; }
    pins.clear();
}

void SurfacePins::refreshFriction(const PxArray<PxU16>& slots,const PxArray<SurfaceMaterial>& materials)
{
    for(PxU32 i=0;i<faces.size();++i)
    {
        const float mu=materials[slots[i]].friction;
        if(faces[i].mu!=mu) { faces[i].mu=mu; dirty=true; }
    }
}

bool SurfacePins::capture(NpScene& scene,SceneSurfaces& manager,NpDeformableSurface& actor,const PxArray<float>& contact,
                          const PxArray<SurfaceMaterial>& materials)
{
    drivers.clear();
    movingMask.clear();
    const auto type=PxActorTypeFlag::eRIGID_STATIC|PxActorTypeFlag::eRIGID_DYNAMIC;
    const PxU32 n=scene.getNbActors(type),trees=scene.getNbArticulations();
    planes.clear();
    roundShapes.clear();
    boxes.clear();
    cores.clear();
    p.cores=0;
    hulls.clear();
    hullShapes.clear();
    // A recorded but unpublished buffer belongs to an aborted frame.
    // Its transfers may have run, so collect the geometry again on retry.
    if(cache && ((!n && !trees) || cache->ready(ctx))) { PX_DELETE(cache); }
    if(cache) cache->begin();
    surfaces=&manager;
    fields.clear();
    p.fields=p.words=0;
    terrain.clear();
    meshes.clear();
    PxU64 terrainFaces=0;
    p.terrain=p.records=p.hulls=p.hullWords=p.boxes=p.faceShapes=0;
    // Keep immutable face storage reserved while only planes are present.
    p.tris=faces.size();
    p.planes=p.slots=0;
    if(!n && !trees) return true;
    PxInlineArray<PxActor*,8> bodies;
    if(n && (!bodies.resize(n,nullptr) || scene.getActors(type,bodies.begin(),n)!=n)) return false;
    if(trees)
    {
        PxInlineArray<PxArticulationReducedCoordinate*,4> articulations;
        if(!articulations.resize(trees,nullptr) ||
           scene.getArticulations(articulations.begin(),trees)!=trees) return false;
        PxInlineArray<PxArticulationLink*,8> links;
        for(auto* tree:articulations)
        {
            const PxU32 count=tree->getNbLinks();
            if(!links.resize(count,nullptr) || tree->getLinks(links.begin(),count)!=count) return false;
            for(auto* link:links)
                if(!bodies.pushBack(link)) return false;
        }
    }
    auto shader=scene.getFilterShader();
    auto& surface=*actor.getShape();
    for(auto* base:bodies)
    {
        const auto& rigid=static_cast<const PxRigidActor&>(*base);
        if(rigid.getActorFlags()&PxActorFlag::eDISABLE_SIMULATION) continue;
        const auto* body=rigid.getType()==PxActorType::eRIGID_STATIC?nullptr:&rigid;
        PxFilterObjectAttributes attributes=body?PxU32(PxFilterObjectType::eRIGID_DYNAMIC):PxU32(PxFilterObjectType::eRIGID_STATIC);
        if(rigid.getType()==PxActorType::eARTICULATION_LINK) attributes=PxFilterObjectType::eARTICULATION;
        else if(body && (driverCore(body).getFlags()&PxRigidBodyFlag::eKINEMATIC)) attributes|=PxFilterObjectFlag::eKINEMATIC;
        PxU32 driver=0;
        const PxU32 count=rigid.getNbShapes();
        PxInlineArray<PxShape*,8> shapes;
        if(!count) continue;
        if(!shapes.resize(count,nullptr) || rigid.getShapes(shapes.begin(),count)!=count) return false;
        for(auto* shape:shapes)
        {
            if(!(shape->getFlags()&PxShapeFlag::eSIMULATION_SHAPE)) continue;
            const auto& geometry=shape->getGeometry();
            const bool ball=geometry.getType()==PxGeometryType::eSPHERE;
            const bool capsule=geometry.getType()==PxGeometryType::eCAPSULE;
            const bool convexCore=geometry.getType()==PxGeometryType::eCONVEXCORE;
            const bool box=geometry.getType()==PxGeometryType::eBOX;
            const bool hull=geometry.getType()==PxGeometryType::eCONVEXMESH;
            const bool field=geometry.getType()==PxGeometryType::eHEIGHTFIELD;
            const bool triangles=geometry.getType()==PxGeometryType::eTRIANGLEMESH;
            if((!convexCore && !field && !triangles && !hull && !box && !ball && !capsule && geometry.getType()!=PxGeometryType::ePLANE) || !shader) return false;
            PxPairFlags flags;
            if(scene.getFilterCallback())
            {
                const Sc::ActorCore* core=getBodyCore(&rigid);
                if(!core) core=&static_cast<const NpRigidStatic&>(rigid).getCore();
                flags=PxPairFlags(PxU16(femRigidFlags(actor.getCore(),*core,*shape)));
                if(!flags) continue;
            }
            else
            {
                const auto result=shader(attributes,shape->getSimulationFilterData(),
                                         PxFilterObjectType::eDEFORMABLE_SURFACE,surface.getSimulationFilterData(),flags,
                                         scene.getFilterShaderData(),scene.getFilterShaderDataSize());
                if((result & (PxFilterFlag::eKILL | PxFilterFlag::eSUPPRESS)) || !flags) continue;
            }
            if(!useFemContact(PxU32(flags))) continue;
            // Match Sc::ShapeSimBase::getAbsPoseAligned. Converting to actor
            // space first changes the contact point for offset mass frames.
            PX_ALIGN(16, PxTransform) t;
            if(body && !driverCore(body).getCore().hasIdtBody2Actor())
            {
                const auto& local=static_cast<const NpShape*>(shape)->getCore().getShape2Actor();
                Cm::getDynamicGlobalPoseAligned(driverCore(body).getBody2World(),local,driverCore(body).getBody2Actor(),t);
            }
            else if(body) t=driverCore(body).getBody2World()*shape->getLocalPose();
            else t=static_cast<const NpRigidStatic&>(rigid).getCore().getActor2World()*shape->getLocalPose();
            PxMaterial* m=nullptr;
            if(shape->getMaterials(&m,1)!=1 || !m || !t.isValid()) return false;
            // The low two mode bits are PxCombineMode. Index zero denotes static geometry.
            if(body && !driver)
            {
                if(drivers.size()>=0x3fffffffu || !drivers.pushBack(body)) return false;
                driver=drivers.size();
            }
            Primitive entry={PxVec4(t.p,shape->getContactOffset()+surface.getContactOffset()),
                         PxVec4(t.q.x,t.q.y,t.q.z,t.q.w),m->getDynamicFriction(),PxU32(m->getFrictionCombineMode())|(driver<<2),
                         shape->getRestOffset()+surface.getRestOffset(),0,PxVec4(0.f)};
            if(field || triangles)
            {
                PxRefCounted* resource=nullptr;
                PxQuat rotation(PxIdentity);
                if(field)
                {
                    const auto& g=static_cast<const PxHeightFieldGeometry&>(geometry);
                    if(!g.isValid()) return false;
                    entry.dimensions=PxVec4(g.rowScale,g.heightScale,g.columnScale,0);
                    resource=g.heightField;
                    terrainFaces+=2ull*(g.heightField->getNbRows()-1)*(g.heightField->getNbColumns()-1);
                }
                else
                {
                    const auto& g=static_cast<const PxTriangleMeshGeometry&>(geometry);
                    if(!g.isValid()) return false;
                    entry.dimensions=PxVec4(g.scale.scale,0);
                    rotation=g.scale.rotation;
                    if(g.triangleMesh->getSDF())
                    {
                        const PxU32 slot=manager.atlas.indexOf(static_cast<const NpShape*>(shape)->getCore());
                        if(slot==PX_MAX_U32) return invalid("SDF shape is missing from the scene atlas.");
                        PxMemCopy(&entry.dimensions.w,&slot,sizeof(slot));
                        if(!fields.pushBack({entry,rotation})) return false;
                        ++terrainFaces;
                        continue;
                    }
                    resource=g.triangleMesh;
                    terrainFaces+=PxMin(g.triangleMesh->getNbTriangles(),4u);
                }
                if(!cache) cache=PX_NEW(TerrainCache)(ctx);
                if(!cache || !cache->collect(resource) || !terrain.pushBack({entry,rotation}) ||
                   !meshes.pushBack(resource)) return false;
                continue;
            }
            if(convexCore)
            {
                const auto& geo=static_cast<const PxConvexCoreGeometry&>(geometry);
                PxVec3 dimensions;
                if(!coreDimensions(geo,dimensions)) return false;
                entry.dimensions=PxVec4(dimensions,float(geo.getCoreType()));
                entry.radius=geo.getMargin();
                if(!cores.pushBack(entry)) return false;
                continue;
            }
            if(hull)
            {
                const auto& geo=static_cast<const PxConvexMeshGeometry&>(geometry);
                PxU32 offset=0;
                if(!hulls.collect(geo) || !hulls.lookup(geo.convexMesh,offset))
                    return invalid("Expected a GPU-compatible convex mesh.");
                entry.dimensions=PxVec4(geo.scale.scale,0);
                PxMemCopy(&entry.dimensions.w,&offset,sizeof(offset));
                if(!hullShapes.pushBack({entry,geo.scale.rotation})) return false;
                continue;
            }
            if(ball) entry.radius=static_cast<const PxSphereGeometry&>(geometry).radius;
            if(capsule)
            {
                const auto& g=static_cast<const PxCapsuleGeometry&>(geometry);
                entry.radius=g.radius;
                entry.dimensions.x=g.halfHeight;
            }
            if(body && (ball || capsule))
            {
                const PxVec3 local=shape->getLocalPose().p;
                entry.dimensions=PxVec4(entry.dimensions.x,local.x,local.y,local.z);
            }
            if(box) entry.dimensions=PxVec4(static_cast<const PxBoxGeometry&>(geometry).halfExtents,0.f);
            if(!(box?boxes:((ball || capsule)?roundShapes:planes)).pushBack(entry)) return false;
        }
    }
    if(terrain.empty()) { PX_DELETE(cache); }
    else
    {
        if(!cache->prepare()) return invalid("Unsupported terrain geometry or device buffer size.");
        p.terrain=terrain.size();
        p.records=cache->size();
        for(PxU32 i=0;i<p.terrain;++i)
        {
            const PxU32 base=cache->base(meshes[i]);
            PxMemCopy(&terrain[i].shape.dimensions.w,&base,sizeof(base));
        }
    }
    p.fields=fields.size();
    if(PxU64(p.terrain)+p.fields>PX_MAX_U32) return false;
    p.terrain+=p.fields;
    if(planes.empty() && roundShapes.empty() && cores.empty() && boxes.empty() && hullShapes.empty() && !p.terrain) return true;
    const PxU64 previous=filterRevision;
    if(!collectSurfaceFilters(actor,mask,filterRevision,drivers,movingMask)) return false;
    if(previous!=filterRevision) maskDirty=true;
    const PxU32 vertices=actor.vulkan().vertices;
    if(!roundShapes.empty() || !cores.empty() || !boxes.empty() || !hullShapes.empty() || p.terrain)
    {
        if(faces.empty())
        {
            const auto& geo=static_cast<const PxTriangleMeshGeometry&>(surface.getGeometry());
            const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geo.triangleMesh);
            const auto* indices=mesh.getMaterials();
            PxArray<Face> next;
            if(!next.resize(mesh.getNbTriangles())) return false;
            for(PxU32 i=0;i<next.size();++i)
            {
                auto& f=next[i];
                Gu::getVertexRefs(i,f.x,f.y,f.z,mesh.mGRB_triIndices,mesh.has16BitIndices());
                if(indices && (!mesh.mGRB_faceRemap || mesh.mGRB_faceRemap[i]>=next.size())) return false;
                const PxU32 slot=indices?indices[mesh.mGRB_faceRemap[i]]:0;
                if(slot>=materials.size()) return false;
                f.mu=materials[slot].friction;
            }
            faces.swap(next);
            // The mask follows the optional face table in the device buffer.
            dirty=maskDirty=true;
        }
        p.cores=cores.size();
        p.boxes=boxes.size();
        p.hulls=hullShapes.size();
        p.hullWords=hulls.size();
        if(PxU64(p.boxes)+p.hulls+p.cores+roundShapes.size()+p.terrain>PX_MAX_U32) return false;
        p.faceShapes=roundShapes.size()+p.cores+p.boxes+p.hulls+p.terrain;
    }
    p.tris=faces.size();
    // Boxes and convex hulls can select two polygons, each with up to five reduced contacts.
    const PxU64 polyhedra=PxU64(p.boxes)+p.hulls;
    const PxU64 vertexRows=PxU64(vertices)*(planes.size()+polyhedra);
    if(vertexRows>PX_MAX_U32 || contact.size()!=2ull*vertices ||
       (roundShapes.size()+4ull*p.cores+10ull*polyhedra)>(PX_MAX_U32-vertexRows)/PxMax(p.tris,1u)) return false;
    const PxU64 potential=vertexRows+PxU64(p.tris)*(roundShapes.size()+4ull*p.cores+10ull*polyhedra);
    p.planes=planes.size();
    if(PxU64(p.tris)*p.terrain>PX_MAX_U32) return false;
    const PxU32 capacity=scene.getGpuDynamicsConfig().maxDeformableSurfaceContacts;
    const PxU64 maxRows=potential+PxU64(p.tris)*PxMin<PxU64>(capacity,terrainFaces);
    p.slots=PxU32(PxMin<PxU64>(maxRows,capacity));
    p.pen=actor.getCore().getMaxPenetrationBias();
    if(!p.slots) return false;
    if(coefficients.empty())
    {
        if(!coefficients.resize(vertices,0.f)) return false;
        for(PxU32 i=0;i<vertices;++i) coefficients[i]=contact[i*2];
    }
    return true;
}
bool SurfacePins::prepare(VkCommandBuffer target,NpDeformableSurface& actor,const SurfaceTime& time,
                          Buffer& state,Buffer& status,VolumeIsland* island)
{
    const auto& pins=actor.vulkan().pins;
    p.count=0;
    exchangePins=false;
    PxU64 total=0;
    for(auto* pin:pins) if(pin->bound)
    {
        total+=pin->entries.size();
        // A body without contact shapes still drives its pins.
        if(const auto* body=pin->driver())
        {
            if(!driverCore(body).getSim() || pin->edge==PX_MAX_U32) return invalid("Pin target is outside simulation.");
            const auto* it=drivers.find(body);
            if(it==drivers.end())
            {
                if(drivers.size()>=0x3fffffffu || !drivers.pushBack(body)) return false;
                pin->driverId=drivers.size();
            }
            else pin->driverId=1+PxU32(it-drivers.begin());
        }
    }
    if(!total && !p.planes && !p.faceShapes) return true;
    if(total>ctx.properties.limits.maxStorageBufferRange/sizeof(Pin)) return false;
    // Indirect arguments, vertex coefficients, triangle data, attachments, shapes, then contact rows.
    static_assert(sizeof(Primitive)==64,"Primitive layout");
    static_assert(sizeof(HullInstance)==80,"Convex instance layout");
    static_assert(sizeof(SurfaceFilterKey)==8,"Surface filter key layout");
    const PxU64 masksEnd=1ull+(time.n+3)/4+p.tris+(time.n+127)/128;
    const PxU64 first=masksEnd+(movingMask.size()+1ull)/2;
    if(first>ctx.properties.limits.maxStorageBufferRange/16) return false;
    p.first=PxU32(first);
    struct Motion { PxVec3 center; PxU32 locks; PxVec4 linear; PxVec3 angular; PxU32 refs; PxVec4 dx,da; };
    static_assert(sizeof(Motion)==80,"Rigid motion layout");
    bool dynamic=false,updateCenters=false;
    PxInlineArray<Motion,8> motions;
    for(const auto* body:drivers)
    {
        const auto& c=driverCore(body).getCore();
        Motion motion={c.body2World.p,PxU32(c.lockFlags),PxVec4(c.linearVelocity,c.maxPenBias),
                       c.angularVelocity,0,PxVec4(0.f),PxVec4(0.f)};
        if(!(c.mFlags&PxRigidBodyFlag::eKINEMATIC))
        {
            if(driverCore(body).isSleeping())
            {
                motion.linear=PxVec4(0,0,0,c.maxPenBias);
                motion.angular=PxVec3(0.f);
            }
            else
            {
                const auto id=driverCore(body).getInternalIslandNodeIndex();
                const auto node=id.index();
                if(!island || node>=island->nodes() || node>=0x80000000u)
                    return invalid("Awake surface contact body has no rigid solver slot.");
                motion.locks=0x80000000u|node;
                // The island supplies angular velocity for active bodies.
                // The local angular row instead identifies the link within
                // its tree. A plain rigid body always has tag zero.
                const PxU32 tag=id.isArticulation()?id.linkData():0;
                PxMemCopy(&motion.angular.x,&tag,sizeof(tag));
                dynamic=true;
                const auto& previous=driverCore(body).getSim()->getLowLevelBody().getLastCCDTransform();
                if(!(previous==c.body2World))
                {
                    // Initial shape transforms come from ShapeSimBase. Once
                    // integrated, round shape centers follow getAbsPose in
                    // updateCacheAndBound.cuh. Dynamic velocities and deltas
                    // live in the island table, leaving these lanes available.
                    const auto& local=driverCore(body).getBody2Actor();
                    const auto& q=c.body2World.q;
                    motion.linear=PxVec4(local.p,c.maxPenBias);
                    motion.dx=PxVec4(q.x,q.y,q.z,q.w);
                    motion.da=PxVec4(-local.q.x,-local.q.y,-local.q.z,local.q.w);
                    updateCenters=true;
                }
            }
        }
        if(!motions.pushBack(motion)) return false;
    }
    const PxU64 motionBegin=16ull*p.first+total*sizeof(Pin)+sizeof(Primitive)*(PxU64(p.planes)+p.faceShapes)+
                      16ull*(PxU64(p.hulls)+p.hullWords+p.terrain);
    const PxU64 bytes=motionBegin+sizeof(Motion)*motions.size()+
                      ((p.faceShapes?48ull:32ull)+(motions.empty()?0:16))*p.slots;
    if(bytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(data.size<bytes)
    {
        data.destroy(device);
        dirty=maskDirty=true;
        if(!data.create(ctx,bytes,false,true)) return false;
    }
    // Dynamic kernels bind the island table instead of status. Reserve a
    // separate error word for the regular vertex pass to forward.
    // One packed list head per vertex, a displacement and three next
    // links per potential face contact. Since the simulation already
    // needs >=48 B/vertex and face rows >=48 B/slot in separate buffers,
    // this 20 B/vertex + 24 B/slot stream fits the same device range.
    const bool ordered=p.faceShapes && !dynamic;
    const PxU64 heads=ordered?(PxU64(time.n)+3)/4:0;
    const PxU64 rowBlocks=ordered?6*((PxU64(p.slots)+3)/4):0;
    const PxU64 clearBytes=16ull*(PxU64(time.n)+PxU32(dynamic)+heads);
    const PxU64 deltaBytes=clearBytes+16ull*rowBlocks;
    if(deltaBytes>ctx.properties.limits.maxStorageBufferRange) return false;
    if(delta.size<deltaBytes)
    {
        delta.destroy(device);
        if(!delta.create(ctx,deltaBytes,false)) return false;
    }
    const auto& geo=static_cast<const PxTriangleMeshGeometry&>(actor.getShape()->getGeometry());
    const auto& mesh=*static_cast<const Gu::TriangleMesh*>(geo.triangleMesh);
    const auto* map=static_cast<const PxU32*>(mesh.mGRB_faceRemapInverse);
    PxArray<Pin> input;
    PxU32 fixedRefs=0;
    if(total && !input.resize(PxU32(total))) return false;
    for(auto* pin:pins) if(pin->bound) for(auto& e:pin->entries)
    {
        auto& row=input[p.count++];
        if(pin->triangle)
        {
            if(!map || e.index>=mesh.getNbTriangles() || map[e.index]>=mesh.getNbTriangles()) return false;
            Gu::getVertexRefs(map[e.index],row.ids[0],row.ids[1],row.ids[2],mesh.mGRB_triIndices,mesh.has16BitIndices());
        }
        else
        {
            if(e.index>=time.n) return false;
            row.ids[0]=row.ids[1]=row.ids[2]=e.index;
        }
        row.ids[3]=pin->driverId;
        row.weights=e.w;
        if(pin->driverId)
        {
            auto& motion=motions[pin->driverId-1];
            ++motion.refs;
            exchangePins|=(motion.locks&0x80000000u)!=0;
            const auto& q=driverCore(pin->driver()).getCore().body2World.q;
            row.point=PxVec4(pin->endpoint.transformInv(pin->pose.transform(e.point)),
                             pin->rigid->getConcreteType()==PxConcreteType::eARTICULATION_LINK?1.f:0.f);
            row.prepared=PxVec4(q.x,q.y,q.z,q.w);
        }
        else
        {
            ++fixedRefs;
            row.point=PxVec4(pin->pose.transform(pin->endpoint.transform(e.point)),0);
            row.prepared=PxVec4(0.f);
        }
    }
    static const PxU32 code[]={
#include "SurfacePins.inl"
    };
    if(!pipeline && !create(code,sizeof(code),sizeof(Push),4)) return false;
    Dy::BiasCoefficientCollection bias;
    const bool tgs=(time.flags&SurfaceTime::Tgs)!=0;
    const PxU32 steps=tgs?time.steps:1;
    bias.set(true,tgs,steps);
    p={time.n,p.count,0,0,time.dt/float(steps),bias.deformableRigidAttachment,PxU32(tgs),fixedRefs,p.first,p.planes,p.slots,
       p.pen,p.tris,p.faceShapes,p.boxes,p.hulls,p.hullWords,p.terrain,p.records,p.fields,0,motions.size(),
       dynamic?island->nodes():0,dynamic?island->slots():0,movingMask.size(),p.cores};
    const Buffer* bindings[]={&state,&data,&delta,&status};
    updateBindings(bindings,4);
    if(dynamic)
    {
        static const PxU32 dynamicCode[]={
#include "SurfaceDynamic.inl"
        };
        if(!dynamicPass.pipeline && !dynamicPass.create(dynamicCode,sizeof(dynamicCode),sizeof(Push),4)) return false;
        const Buffer* dynamicBindings[]={&state,&data,&delta,&island->buffer()};
        dynamicPass.updateBindings(dynamicBindings,4);
    }
    if(p.cores)
    {
        static const PxU32 coreCode[]={
#include "SurfaceCore.inl"
        };
        if(!corePass.pipeline && !corePass.create(coreCode,sizeof(coreCode),sizeof(Push),4)) return false;
        corePass.updateBindings(bindings,4);
    }
    if(p.boxes)
    {
        static const PxU32 boxCode[]={
#include "SurfaceBox.inl"
        };
        if(!boxPass.pipeline && !boxPass.create(boxCode,sizeof(boxCode),sizeof(Push),4)) return false;
        boxPass.updateBindings(bindings,4);
    }
    if(p.hulls)
    {
        static const PxU32 hullCode[]={
#include "SurfaceHull.inl"
        };
        if(!hullPass.pipeline && !hullPass.create(hullCode,sizeof(hullCode),sizeof(Push),4)) return false;
        hullPass.updateBindings(bindings,4);
    }
    if(p.fields)
    {
        static const PxU32 fieldCode[]={
#include "SurfaceSdf.inl"
        };
        if(!fieldPass.pipeline && !fieldPass.create(fieldCode,sizeof(fieldCode),sizeof(Push),4)) return false;
        if(!surfaces->recordFields(target)) return false;
        const auto& atlas=surfaces->atlas;
        p.words=PxU32(atlas.fields().size/4);
        const Buffer* fieldBindings[]={&state,&data,&atlas.fields(),&status};
        fieldPass.updateBindings(fieldBindings,4);
    }
    if(p.terrain>p.fields)
    {
        static const PxU32 terrainCode[]={
#include "SurfaceTerrain.inl"
        };
        if(!terrainPass.pipeline && !terrainPass.create(terrainCode,sizeof(terrainCode),sizeof(Push),4)) return false;
        if(!cache->record(target)) return false;
        const Buffer* terrainBindings[]={&state,&data,&cache->buffer(),&status};
        terrainPass.updateBindings(terrainBindings,4);
    }
    barrier(target);
    auto upload=[&](PxU64 offset,const void* ptr,PxU64 remaining){
        const auto* src=static_cast<const PxU8*>(ptr);
        while(remaining)
        {
            const auto bytesToCopy=PxMin<PxU64>(65536,remaining);
            vkCmdUpdateBuffer(target,data.handle,offset,bytesToCopy,src);
            remaining-=bytesToCopy;
            offset+=bytesToCopy;
            src+=bytesToCopy;
        }
    };
    if(dirty && (p.planes || p.faceShapes))
    {
        upload(16,coefficients.begin(),4ull*p.n);
        upload(16ull*(1+(p.n+3)/4),faces.begin(),16ull*p.tris);
    }
    if(maskDirty && (p.planes || p.faceShapes))
        upload(16ull*(1+(p.n+3)/4+p.tris),mask.begin(),4ull*mask.size());
    upload(16*masksEnd,movingMask.begin(),sizeof(SurfaceFilterKey)*movingMask.size());
    if(!motions.empty()) upload(motionBegin,motions.begin(),sizeof(Motion)*motions.size());
    upload(16ull*p.first,input.begin(),total*sizeof(Pin));
    if(p.planes || p.faceShapes)
    {
        upload(16ull*p.first+total*sizeof(Pin),planes.begin(),sizeof(Primitive)*p.planes);
        upload(16ull*p.first+total*sizeof(Pin)+sizeof(Primitive)*p.planes,roundShapes.begin(),sizeof(Primitive)*roundShapes.size());
        const PxU64 firstCore=16ull*p.first+total*sizeof(Pin)+sizeof(Primitive)*(p.planes+roundShapes.size());
        upload(firstCore,cores.begin(),sizeof(Primitive)*p.cores);
        upload(firstCore+sizeof(Primitive)*p.cores,boxes.begin(),sizeof(Primitive)*p.boxes);
        if(p.hulls)
        {
            const PxU64 begin=16ull*p.first+total*sizeof(Pin)+sizeof(Primitive)*(p.planes+p.faceShapes-p.hulls-p.terrain);
            upload(begin,hullShapes.begin(),sizeof(HullInstance)*p.hulls);
            upload(begin+sizeof(HullInstance)*p.hulls,hulls.data(),16ull*p.hullWords);
        }
        if(p.terrain)
        {
            const PxU64 begin=16ull*p.first+total*sizeof(Pin)+sizeof(Primitive)*(p.planes+p.faceShapes-p.terrain)
                              +16ull*(p.hulls+p.hullWords);
            const PxU64 bytesTerrain=sizeof(HullInstance)*terrain.size();
            upload(begin,terrain.begin(),bytesTerrain);
            upload(begin+bytesTerrain,fields.begin(),sizeof(HullInstance)*p.fields);
        }
        vkCmdFillBuffer(target,data.handle,0,16,0);
    }
    vkCmdFillBuffer(target,delta.handle,0,clearBytes,0);
    if(p.count) dispatch(target,0,p.count);
    if(updateCenters && !roundShapes.empty()) dispatch(target,9,roundShapes.size());
    if(p.planes || p.faceShapes)
    {
        if(p.boxes)
        {
            // Four independent triangle-box pairs per workgroup.
            const PxU32 groups=(p.tris*p.boxes+3)/4,rows=(groups+65534)/65535;
            p.row=(groups+rows-1)/rows;
            barrier(target);
            boxPass.bind(target);
            vkCmdPushConstants(target,boxPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(target,p.row,rows,1);
        }
        if(p.hulls)
        {
            barrier(target);
            hullPass.bind(target);
            // A whole workgroup cooperates on each polygon. A separate
            // range of workgroups tests single vertices against the hulls.
            const PxU32 groups=p.tris*p.hulls+1+(p.n*p.hulls-1)/128,rows=1+(groups-1)/65535;
            p.row=1+(groups-1)/rows;
            vkCmdPushConstants(target,hullPass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(target,p.row,rows,1);
        }
        if(p.planes || p.boxes || !roundShapes.empty())
            dispatch(target,4,(p.planes+p.boxes)*p.n+p.tris*roundShapes.size());
        auto dispatchMesh=[&](ComputePass& pass,PxU32 shapes) {
            if(!shapes) return;
            barrier(target);
            pass.bind(target);
            const PxU32 groups=1+(p.tris*shapes-1)/64,rows=1+(groups-1)/65535;
            p.row=64*(1+(groups-1)/rows);
            vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
            vkCmdDispatch(target,p.row/64,rows,1);
        };
        dispatchMesh(corePass,p.cores);
        dispatchMesh(terrainPass,p.terrain-p.fields);
        dispatchMesh(fieldPass,p.fields);
        dispatch(target,5,1);
        if(ordered) dispatch(target,10,1);
    }
    return true;
}
void SurfacePins::dispatch(VkCommandBuffer target,PxU32 stage,PxU32 count)
{
    const PxU32 groups=1+(count-1)/128,rows=(groups+65534)/65535,width=(groups+rows-1)/rows;
    p.stage=stage;
    const bool indirect=stage==6 || stage==7 || stage==10;
    p.row=indirect?65535u*128:width*128;
    barrier(target);
    const bool dynamic=(indirect && p.nodes) || (exchangePins && (stage==1 || stage==2));
    ComputePass& pass=dynamic?dynamicPass:*this;
    pass.bind(target);
    vkCmdPushConstants(target,pass.pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),&p);
    if(indirect) vkCmdDispatchIndirect(target,data.handle,4);
    else vkCmdDispatch(target,width,rows,1);
    barrier(target);
}
void SurfacePins::count(VkCommandBuffer target)
{
    if(!p.count && !p.planes && !p.faceShapes) return;
    // Accumulate attachment corrections before rigid contacts, as in PxgFEMClothCore.
    if(p.count) dispatch(target,1,p.count);
    if(p.planes || p.faceShapes) dispatch(target,6,1);
}
bool SurfacePins::attach(VkCommandBuffer target)
{
    if(p.count) dispatch(target,2,p.count);
    return exchangePins;
}
void SurfacePins::apply(VkCommandBuffer target)
{
    if(!p.count && !p.planes && !p.faceShapes) return;
    if(p.planes || p.faceShapes) dispatch(target,7,1);
    dispatch(target,3,p.n);
    if(p.tgs && p.drivers) dispatch(target,8,p.drivers);
}
} }
