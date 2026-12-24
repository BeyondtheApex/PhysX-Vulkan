// SPDX-License-Identifier: Apache-2.0
// Compile once against the pinned CUDA SDK and once against the Vulkan client API.
#ifdef TEST_CUDA
#include <gpu/PxGpu.h>
#include <cudamanager/PxCudaContext.h>
#else
#include <PxVulkanParticleBuffer.h>
#include <PxVulkanDirectGPUAPI.h>
#include <string>
#endif
#include <PxPhysicsAPI.h>
#include <geometry/PxConvexCoreGeometry.h>
#include "SDFCook.h"
#include <cstdio>
#include <cstring>
#include <vector>

using namespace physx;
namespace {
constexpr PxU32 count=1;
#include "InstalledClient/ParticleIO.h"

enum class Filter : PxU32
{
    normal,detect,solve,empty,kill,triggerFlags,suppress,disableBeforeAdd,
    toggle,disableAfterAdd,disableAfterStep,enableAfterStep,none
};

static PxFilterFlags filterPairs(PxFilterObjectAttributes,PxFilterData,PxFilterObjectAttributes,
                                 PxFilterData,PxPairFlags& flags,const void* data,PxU32)
{
    switch(*static_cast<const Filter*>(data))
    {
        case Filter::detect: flags=PxPairFlag::eDETECT_DISCRETE_CONTACT; break;
        case Filter::solve: flags=PxPairFlag::eSOLVE_CONTACT; break;
        case Filter::empty: flags=PxPairFlags(); break;
        case Filter::kill: return PxFilterFlag::eKILL;
        case Filter::triggerFlags: flags=PxPairFlag::eTRIGGER_DEFAULT; break;
        default: flags=PxPairFlag::eCONTACT_DEFAULT; break;
    }
    return PxFilterFlag::eCALLBACK;
}

struct Monitor final : PxSimulationFilterCallback
{
    Filter mode;
    const PxActor *wall=nullptr,*system=nullptr;
    const PxShape* shape=nullptr;
    PxU64 pair=0;
    PxU32 frame=0,found=0,lost=0;
    bool valid=true;
    explicit Monitor(Filter f):mode(f){}
    PxFilterFlags pairFound(PxU64 id,PxFilterObjectAttributes,PxFilterData d,const PxActor* a,const PxShape* s,
                            PxFilterObjectAttributes attr,PxFilterData e,const PxActor* b,const PxShape* t,PxPairFlags&) override
    {
        valid &= found==lost && a==wall && s==shape && b==system && !t && d.word0==111 && e.word0==222 &&
                 PxGetFilterObjectType(attr)==PxFilterObjectType::ePARTICLESYSTEM &&
                 frame==(found?4u:mode==Filter::enableAfterStep?2u:0u);
        pair=id;
        ++found;
        return mode==Filter::suppress?PxFilterFlags(PxFilterFlag::eNOTIFY|PxFilterFlag::eSUPPRESS):
            PxFilterFlags(PxFilterFlag::eNOTIFY);
    }
    void pairLost(PxU64 id,PxFilterObjectAttributes,PxFilterData d,PxFilterObjectAttributes,PxFilterData e,bool removed) override
    {
        valid &= id==pair && found==lost+1 && ((d.word0==111 && e.word0==222) || (d.word0==222 && e.word0==111));
        if(mode==Filter::toggle && !lost) valid &= frame==2 && removed;
        if(mode==Filter::disableAfterStep) valid &= frame==1 && removed;
        ++lost;
    }
    bool statusChange(PxU64&,PxPairFlags&,PxFilterFlags&) override {return false;}
    bool check() const
    {
        bool absent=mode==Filter::none || mode==Filter::kill || mode==Filter::disableAfterAdd;
#ifndef TEST_CUDA
        absent |= mode==Filter::disableBeforeAdd;
#endif
        return valid && lost==found && found==(absent?0u:mode==Filter::toggle?2u:1u);
    }
};

struct Trace
{
    FILE* file;
    float peak=0;
#ifndef TEST_CUDA
    const float* disableStock=nullptr;
    PxU32 disableSamples=0,disableAbove=0;
    float disablePeak=0;
#endif
    template<size_t N> bool sample(const float (&values)[N],PxU32 frame)
    {
        for(float v:values) if(!PxIsFinite(v)) return false;
#ifdef TEST_CUDA
        PX_UNUSED(frame);
        return std::fwrite(values,sizeof(values),1,file)==1;
#else
        float ref[N];
        if(std::fread(ref,sizeof(ref),1,file)!=1) return false;
        for(PxU32 k=0;k<N;++k)
        {
            if(disableStock)
            {
                if(disableSamples>=128) return false;
                const float raw=PxAbs(disableStock[disableSamples++]-values[k]);
                if(!PxIsFinite(raw)) return false;
                disablePeak=PxMax(disablePeak,raw);
                disableAbove+=PxU32(raw>1.e-5f);
            }
            const float error=PxAbs(ref[k]-values[k]);
            if(!PxIsFinite(error) || error>1.e-5f)
            {
                std::printf("Particle scene frame %u channel %u got %.9g expected %.9g\n",frame,k,values[k],ref[k]);
                return false;
            }
            peak=PxMax(peak,error);
        }
        return true;
#endif
    }
};

#include "ParticleLinkSeries.h"

static PxShape* createCore(PxPhysics& sdk,PxMaterial& material,PxU32 variant,unsigned mode)
{
    auto build=[&](const auto& core, float margin){
        return sdk.createShape(PxConvexCoreGeometry(core,mode==2?1.5f*margin:margin),material,true);
    };
    switch(variant){
        case 0:return build(PxConvexCore::Point(),.5f);
        case 1:return build(PxConvexCore::Segment(.5f),.25f);
        case 2:return build(PxConvexCore::Box(.875f,1.f,1.f),.0625f);
        case 3:return build(PxConvexCore::Ellipsoid(.4375f,.5f,.625f),.0625f);
        case 4:return build(PxConvexCore::Cylinder(.875f,.5f),.0625f);
        case 5:return build(PxConvexCore::Cone(.875f,.5f),.0625f);
        default:return nullptr;
    }
}

static PxShape* createHull(PxPhysics& sdk,PxMaterial& material,PxU32 variant)
{
    PxConvexMeshDesc hull;
    PxHullPolygon polygons[64];
    PxU32 indices[256];
    PxVec3 points[64];
    PxU32 vertices=8;
    if(variant<6)
    {
        hull.flags=PxConvexFlag::eCOMPUTE_CONVEX;
        for(PxU32 i=0;i<vertices;++i)
        {
            points[i]=PxVec3((i&1)?.5f:-.5f,(i&2)?.5f:-.5f,(i&4)?.5f:-.5f);
            if(variant==5) points[i].x+=.25f*points[i].y;
        }
    }
    else
    {
        // 32-prism reaches the vertex limit, 31-antiprism the face limit.
        const PxU32 sides=variant==6?32:31;
        vertices=2*sides;
        for(PxU32 i=0;i<vertices;++i)
        {
            const float angle=PxTwoPi*(float(i/2)+(variant==7 && (i&1)?.5f:0.f))/float(sides);
            points[i]=PxVec3((i&1)?.5f:-.5f,.5f*PxCos(angle),.5f*PxSin(angle));
        }
        // Explicit faces prevent point-cloud simplification at the limits.
        PxU32 used=0,faces=0;
        auto face=[&](PxU32 n) {
            const auto* v=indices+used-n;
            const PxPlane p(points[v[0]],points[v[1]],points[v[2]]);
            polygons[faces++]={{p.n.x,p.n.y,p.n.z,p.d},PxU16(n),PxU16(used-n)};
        };
        for(PxU32 i=sides;i;--i) indices[used++]=2*(i-1);
        face(sides);
        for(PxU32 i=0;i<sides;++i) indices[used++]=2*i+1;
        face(sides);
        for(PxU32 i=0;i<vertices;i+=2)
        {
            const PxU32 j=(i+2)%vertices;
            indices[used++]=i;
            indices[used++]=j;
            if(variant==7)
            {
                indices[used++]=i+1;
                face(3);
                indices[used++]=i+1;
                indices[used++]=j;
                indices[used++]=j+1;
                face(3);
            }
            else
            {
                indices[used++]=j+1;
                indices[used++]=i+1;
                face(4);
            }
        }
        hull.polygons.count=faces; hull.polygons.stride=sizeof(PxHullPolygon); hull.polygons.data=polygons;
        hull.indices.count=used; hull.indices.stride=sizeof(PxU32); hull.indices.data=indices;
    }
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    hull.points.data=points; hull.points.count=vertices; hull.points.stride=sizeof(PxVec3);
    auto* mesh=PxCreateConvexMesh(params,hull,sdk.getPhysicsInsertionCallback());
    if(!mesh) return nullptr;
    if(!mesh->isGpuCompatible() || mesh->getNbVertices()!=vertices || (variant==7 && mesh->getNbPolygons()!=64))
    {
        std::printf("Hull %u cooked %u vertices %u faces, compatible %u\n",
                    variant,mesh->getNbVertices(),mesh->getNbPolygons(),PxU32(mesh->isGpuCompatible()));
        mesh->release();
        return nullptr;
    }
    PxMeshScale scale;
    if(variant==4) scale=PxMeshScale(PxVec3(1.f,1.5f,.625f),PxQuat(.25f,PxVec3(0,0,1)));
    auto* shape=sdk.createShape(PxConvexMeshGeometry(mesh,scale),material,true);
    mesh->release();
    if(shape && variant==4) shape->setLocalPose(PxTransform(PxVec3(.015625f,0,0),PxQuat(.125f,PxVec3(0,1,0))));
    return shape;
}

// The first eight cases are axial. The remaining six exercise rotation,
// gravity and both TGS force schedules, with speculative CCD off and on.
enum class Lifecycle { regular, prescribed, reinsert };
enum class Motion { axial,spin,spinFrameForces };
static PxShape* createField(PxPhysics& sdk,PxMaterial& material,PxU32 variant)
{
    constexpr PxU32 rows=17,cols=21;
    PxHeightFieldSample grid[rows*cols]={};
    for(PxU32 i=0;i<rows;++i)
    for(PxU32 j=0;j<cols;++j)
    {
        auto& sample=grid[i*cols+j];
        sample.height=variant==15?PxI16(int(i)-8):PxI16(-4);
        sample.materialIndex0=0;
        sample.materialIndex1=0;
        if(variant==14 || variant==18) sample.materialIndex0=PxHeightFieldMaterial::eHOLE;
        if(variant==14) sample.materialIndex1=PxHeightFieldMaterial::eHOLE;
        if(variant==13 || (variant==16 && (i+j)%2)) sample.setTessFlag();
    }
    PxHeightFieldDesc desc;
    desc.nbRows=rows; desc.nbColumns=cols;
    desc.samples.data=grid; desc.samples.stride=sizeof(grid[0]);
    auto* field=PxCreateHeightField(desc,sdk.getPhysicsInsertionCallback());
    if(!field) return nullptr;
    const float sx=variant==16?.0625f:.25f,sz=variant==16?.09375f:.5f;
    const PxHeightFieldGeometry geometry(field,PxMeshGeometryFlags(),.015625f,sx,sz);
    auto* shape=sdk.createShape(geometry,material,true);
    field->release();
    if(shape)
    {
        const PxQuat q(variant==17?-.375f:0.f,PxVec3(0,1,0));
        const PxVec3 anchor(8.f*sx,variant==15?0.f:-.0625f,10.f*sz);
        shape->setLocalPose(PxTransform(PxVec3(0,.5f,0)-q.rotate(anchor),q));
    }
    return shape;
}

static PxShape* createSurface(PxPhysics& sdk,PxMaterial& material,PxU32 variant)
{
    std::vector<PxVec3> points;
    std::vector<PxU32> indices;
    const PxU32 side=variant==7?48u:1u;
    const PxU32 layers=variant==8?9u:1u;
    for(PxU32 layer=0;layer<layers;++layer)
    {
        const float x=.5f-float(layer)/128.f;
        const PxU32 start=PxU32(points.size());
        for(PxU32 j=0;j<=side;++j)
            for(PxU32 i=0;i<=side;++i)
                points.emplace_back(x,4.f*i/side-2.f,4.f*j/side-2.f);
        for(PxU32 j=0;j<side;++j)
            for(PxU32 i=0;i<side;++i)
            {
                const PxU32 a=start+j*(side+1)+i,b=a+1,c=a+side+1,d=c+1;
                if(variant==1) indices.insert(indices.end(),{a,c,b,b,c,d});
                else indices.insert(indices.end(),{a,b,c,b,d,c});
            }
    }
    PxTriangleMeshDesc desc;
    desc.points.data=points.data(); desc.points.stride=sizeof(PxVec3); desc.points.count=PxU32(points.size());
    desc.triangles.data=indices.data(); desc.triangles.stride=3*sizeof(PxU32); desc.triangles.count=PxU32(indices.size()/3);
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    if(variant==7) params.meshPreprocessParams|=PxMeshPreprocessingFlag::eFORCE_32BIT_INDICES;
    auto* mesh=PxCreateTriangleMesh(params,desc,sdk.getPhysicsInsertionCallback());
    if(!mesh) return nullptr;
    PxMeshScale scale;
    if(variant==4) scale.scale=PxVec3(1,-1,1);
    if(variant==5) scale=PxMeshScale(PxVec3(1,.75f,1.5f),PxQuat(.25f,PxVec3(1,0,0)));
    auto* shape=sdk.createShape(PxTriangleMeshGeometry(mesh,scale),material,true);
    mesh->release();
    if(shape && variant==6) shape->setLocalPose(PxTransform(PxVec3(.015625f,0,0),PxQuat(.125f,PxVec3(0,0,1))));
    return shape;
}

static bool run(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,bool dynamic,bool spec,Trace& trace,
                Motion mode=Motion::axial,Filter filter=Filter::none,Lifecycle life=Lifecycle::regular,
                PxGeometryType::Enum type=PxGeometryType::eBOX,PxU32 variant=0)
{
    const bool spin=mode!=Motion::axial;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    Monitor monitor(filter);
    desc.filterShader=PxDefaultSimulationFilterShader;
    if(filter!=Filter::none)
    {
        desc.filterShader=filterPairs;
        desc.filterShaderData=&filter;
        desc.filterShaderDataSize=sizeof(filter);
        desc.filterCallback=&monitor;
    }
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    desc.gravity=spin?PxVec3(0,-1.f,.25f):PxVec3(0);
    if(tgs && mode!=Motion::spinFrameForces) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigidMaterial=sdk.createMaterial(.5f,.5f,0.f);
    auto* wall=dynamic?static_cast<PxRigidActor*>(sdk.createRigidDynamic(PxTransform(PxIdentity))):
        static_cast<PxRigidActor*>(sdk.createRigidStatic(PxTransform(PxIdentity)));
    auto create=[&]()->PxShape* {
        if(!rigidMaterial) return nullptr;
        switch(type)
        {
            case PxGeometryType::eSPHERE: return sdk.createShape(PxSphereGeometry(.5f),*rigidMaterial,true);
            case PxGeometryType::eCAPSULE: return sdk.createShape(PxCapsuleGeometry(.25f,.25f),*rigidMaterial,true);
            case PxGeometryType::ePLANE: return sdk.createShape(PxPlaneGeometry(),*rigidMaterial,true);
            case PxGeometryType::eBOX: return sdk.createShape(PxBoxGeometry(.5f,2.f,2.f),*rigidMaterial,true);
            case PxGeometryType::eCONVEXCORE: return createCore(sdk,*rigidMaterial,variant%6,variant/6);
            case PxGeometryType::eHEIGHTFIELD: return createField(sdk,*rigidMaterial,variant);
            case PxGeometryType::eTRIANGLEMESH: return createSurface(sdk,*rigidMaterial,variant);
            case PxGeometryType::eCONVEXMESH: return createHull(sdk,*rigidMaterial,variant);
            default: return nullptr;
        }
    };
    if(wall && dynamic && (type==PxGeometryType::eTRIANGLEMESH || type==PxGeometryType::eHEIGHTFIELD))
        wall->is<PxRigidDynamic>()->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
    auto* shape=create();
    if(shape && type==PxGeometryType::ePLANE) shape->setLocalPose(PxTransform(PxVec3(.5f,0,0)));
    const bool prescribed=life!=Lifecycle::regular;
    // Keep a second solver slot active while removing and reinserting the system.
    auto* other=life==Lifecycle::reinsert?sdk.createRigidDynamic(PxTransform(PxVec3(50,20,0))):nullptr;
    auto simulate=[&]() {
        if(!scene || !system || !user || !material || !wall || !shape || !wall->attachShape(*shape)) return false;
        if(life==Lifecycle::reinsert && (!other || !scene->addActor(*other))) return false;
        if(filter!=Filter::none)
        {
            monitor.shape=shape;
            monitor.wall=wall;
            monitor.system=system;
            shape->setSimulationFilterData(PxFilterData(111,0,0,0));
            system->setSimulationFilterData(PxFilterData(222,0,0,0));
        }
        if(dynamic)
        {
            auto* d=wall->is<PxRigidDynamic>();
            d->setMass(1.f);
            if(prescribed && spec) d->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
            d->setLinearDamping(0.f);
            d->setAngularDamping(0.f);
            if(spin)
            {
                d->setMassSpaceInertiaTensor(PxVec3(4.f,1.f,.25f));
                d->setLinearVelocity(PxVec3(.125f,.0625f,-.25f));
                d->setAngularVelocity(PxVec3(.0625f,-.125f,.1875f));
            }
        }
        constexpr auto disabled=PxParticleFlag::eDISABLE_RIGID_COLLISION;
        if(filter==Filter::disableBeforeAdd) system->setParticleFlag(disabled,true);
        if(!scene->addActor(*wall) || !scene->addActor(*system)) return false;
        if(filter==Filter::disableAfterAdd) system->setParticleFlag(disabled,true);
        if(prescribed && dynamic && !spec) wall->is<PxRigidDynamic>()->putToSleep();
        system->setSolverIterationCounts(4,1);
        system->setContactOffset(.125f);
        system->setRestOffset(.0625f);
        system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
        system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,spec);
        Particles data={};
        data.phase[0]=system->createPhase(material,{});
        data.position[0]=PxVec4(.53125f,0,0,1);
        data.velocity[0]=PxVec4(-.25f,0,0,0);
        if(spin)
        {
            data.position[0]=PxVec4(.53125f,.25f,-.125f,1);
            data.velocity[0]=PxVec4(-.5f,.25f,-.375f,0);
        }
        if(type==PxGeometryType::eHEIGHTFIELD)
        {
            data.position[0]=PxVec4(.0625f,variant==19?.75f:.53125f,.09375f,1);
            data.velocity[0]=PxVec4(spin?.25f:0.f,variant==19?-6.f:-.25f,spin?-.375f:0.f,0);
        }
        else if(type==PxGeometryType::eTRIANGLEMESH)
        {
            auto& x=data.position[0];
            if(variant==2 || variant==3) x.y=2.03125f;
            if(variant==3) x.z=2.03125f;
            if(variant==9) { x.x=.75f; data.velocity[0].x=-6.f; }
            if(variant==10) x.y=.5f;
            if(variant==11) x.x=.5f;
        }
        else if(type==PxGeometryType::eCONVEXCORE)
        {
            const PxU32 core=variant%6,group=variant/6;
            if(group>=3)
            {
                constexpr float side[]={0,0,.5f,.5f,.5f,.25f};
                const float y=group==3?side[core]+.03125f:(core<2?.015625f:side[core]-.03125f);
                data.position[0]=PxVec4(0,y,0,1);
                data.velocity[0]=PxVec4(0,-.25f,0,0);
                if(spin)
                {
                    data.position[0].x=.03125f;
                    data.position[0].z=.015625f;
                    data.velocity[0]=PxVec4(.0625f,-.5f,.125f,0);
                }
            }
            else if(group && core<2) data.position[0].x-=core==0?.5f:.25f;
        }
        else if(type==PxGeometryType::eCONVEXMESH)
        {
            if(variant==1 || variant==2) data.position[0].y=.53125f;
            if(variant==2) data.position[0].z=.53125f;
            if(variant==3) data.position[0].x=.46875f;
        }
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(1);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        system->addParticleBuffer(user);
        for(PxU32 frame=0;frame<8;++frame)
        {
            if(prescribed && dynamic && spec && frame>=2)
                wall->is<PxRigidDynamic>()->setKinematicTarget(PxTransform(PxVec3(.015625f*(frame-1),0,0)));
            if(life==Lifecycle::reinsert && (frame==3 || frame==5))
            {
                scene->removeActor(*system);
                if(!scene->addActor(*system)) return false;
            }
            monitor.frame=frame;
            if(filter==Filter::toggle && (frame==2 || frame==4)) system->setParticleFlag(disabled,frame==2);
            if(filter==Filter::disableAfterStep && frame==1) system->setParticleFlag(disabled,true);
            if(filter==Filter::enableAfterStep && (frame==0 || frame==2)) system->setParticleFlag(disabled,frame==0);
            PxU32 err=0;
            if(!scene->simulate(.0625f) || !scene->fetchResults(true,&err) || err) return false;
            scene->fetchResultsParticleSystem();
            if(!transfer(ctx,*user,data,false)) return false;
            if(spin || type==PxGeometryType::eHEIGHTFIELD || type==PxGeometryType::eTRIANGLEMESH || type==PxGeometryType::eCONVEXMESH || type==PxGeometryType::eCONVEXCORE)
            {
                const auto& p=data.position[0];
                const auto& v=data.velocity[0];
                const auto pose=wall->getGlobalPose();
                const auto l=dynamic?wall->is<PxRigidDynamic>()->getLinearVelocity():PxVec3(0);
                const auto a=dynamic?wall->is<PxRigidDynamic>()->getAngularVelocity():PxVec3(0);
                const float full[]={p.x,p.y,p.z,v.x,v.y,v.z,pose.p.x,pose.p.y,pose.p.z,
                    pose.q.x,pose.q.y,pose.q.z,pose.q.w,l.x,l.y,l.z,a.x,a.y,a.z};
                if(!trace.sample(full,frame)) return false;
                continue;
            }
            float sample[]={data.position[0].x,data.velocity[0].x,wall->getGlobalPose().p.x,
                dynamic?wall->is<PxRigidDynamic>()->getLinearVelocity().x:0.f};
            if(!trace.sample(sample,frame)) return false;
            if(!data.position[0].isFinite() || !data.velocity[0].isFinite()) return false;
        }
        return true;
    };
    const bool ok=simulate();
    if(system) system->release();
    if(user) user->release();
    if(material) material->release();
    if(shape) shape->release();
    if(wall) wall->release();
    if(other) other->release();
    if(rigidMaterial) rigidMaterial->release();
    if(scene) scene->release();
    return ok && monitor.check();
}

static bool primitive(PxPhysics& physics,Context& context,PxCpuDispatcher& cpu,Trace& trace,PxGeometryType::Enum type,PxU32 variant=0)
{
    for(int i=0;i<8;++i)
    {
        if(type==PxGeometryType::ePLANE && (i&2)) continue;
        if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                Filter::none,Lifecycle::regular,type,variant)) return false;
    }
    if(type==PxGeometryType::ePLANE) return true;
    for(int i=0;i<6;++i)
        if(!run(physics,context,cpu,i%3!=0,true,i>=3,trace,i%3==2?Motion::spinFrameForces:Motion::spin,
                Filter::none,Lifecycle::regular,type,variant)) return false;
    return true;
}

// Axial, skewed with rotated nonuniform scaling, fast entry with
// speculative CCD on and off, and initially penetrating.
static bool runField(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,bool tgs,
                     Trace& trace,unsigned test,unsigned field,bool rotated,bool dynamic,bool pin)
{
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    const bool sustained=test>=5;
    desc.gravity=sustained?PxVec3(0,-9.81f,0):PxVec3(0);
#ifdef TEST_CUDA
    desc.cudaContextManager=&ctx;
    auto* scene=sdk.createScene(desc);
    auto* system=sdk.createPBDParticleSystem(ctx);
    auto* user=sdk.createParticleBuffer(count+1,&ctx);
#else
    auto* scene=PxCreateVulkanScene(sdk,desc,ctx);
    auto* system=PxCreateVulkanPBDParticleSystem(sdk,ctx);
    auto* user=PxCreateVulkanParticleBuffer(sdk,count+1,ctx);
#endif
    auto* material=sdk.createPBDMaterial(.2f,0,0,.1f,0,0,0,0,0);
    auto* rigid=sdk.createMaterial(.5f,.5f,0);
    const PxQuat q=rotated?PxQuat(.5f*PxPi,PxVec3(0,0,1)):PxQuat(PxIdentity);
    const PxTransform tr(sustained?PxVec3(32,-.75f,64):PxVec3(0),q);
    auto* wall=dynamic?static_cast<PxRigidActor*>(sdk.createRigidDynamic(tr)):
                       static_cast<PxRigidActor*>(sdk.createRigidStatic(tr));
    auto* mesh=scenesdf::cook(field?field-1:0,test==1,sdk.getPhysicsInsertionCallback(),field!=0);
    if(!mesh || !rigid || !scene || !material || !wall || !system || !user) return false;
    if(dynamic)
    {
        auto* d=wall->is<PxRigidDynamic>();
        if(pin) d->setRigidBodyFlag(PxRigidBodyFlag::eKINEMATIC,true);
        d->setMass(1.f);
        d->setMassSpaceInertiaTensor(PxVec3(1.f));
        d->setLinearDamping(0.f);
        d->setAngularDamping(0.f);
    }
    PxMeshScale scale=sustained?PxMeshScale(PxVec3(64,1,256)):
                      test==1?PxMeshScale(PxVec3(1.25f,.875f,.75f),PxQuat(.31f,PxVec3(0,1,0))):PxMeshScale();
    auto* shape=sdk.createShape(PxTriangleMeshGeometry(mesh,scale),*rigid,true);
    if(!shape || !wall->attachShape(*shape) || !scene->addActor(*wall) || !scene->addActor(*system)) return false;
    system->setSolverIterationCounts(4,1);
    system->setContactOffset(.125f);
    system->setRestOffset(.0625f);
    system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,test!=3);
    const PxU32 phase=system->createPhase(material,{});
    Particles data={};
    data.position[0]=PxVec4(q.rotate(scale.transform(test==1?PxVec3(1.127f,-.043f,.133f):PxVec3(test==0?1.03125f:test==4?.98f:1.15625f,0,0))),1);
    data.velocity[0]=PxVec4(q.rotate(PxVec3(test==2 || test==3?-3.f:0.f,0,0)),0);
    if(sustained) data.position[0]=test==5?PxVec4(11.71875f,.0625f,4.25f,1):PxVec4(12.71875f,.0625f,20.25f,1);
    data.phase[0]=phase;
    if(!transfer(ctx,*user,data,true)) return false;
    user->setNbActiveParticles(count);
    user->raiseFlags(PxParticleBufferFlag::eALL);
    system->addParticleBuffer(user);
    for(PxU32 f=0;f<(sustained?72u:8u);++f)
    {
        PxU32 error=0;
        if(!scene->simulate(sustained?1.f/60.f:.0625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        if(!transfer(ctx,*user,data,false)) return false;
        const PxVec3 l=dynamic?wall->is<PxRigidDynamic>()->getLinearVelocity():PxVec3(0);
        const PxVec3 v=data.velocity[0].getXYZ();
        auto pose=wall->getGlobalPose();
        if(!data.position[0].isFinite() || !v.isFinite() || !l.isFinite() || !pose.isValid()) return false;
        const auto& p=data.position[0];
        const auto& r=pose.q;
        const auto& c=pose.p;
        const float values[]={p.x,p.y,p.z,p.w,v.x,v.y,v.z,r.x,r.y,r.z,r.w,c.x,c.y,c.z,l.x,l.y,l.z};
        if(!trace.sample(values,f)) return false;
        if(!f && !test)
        {
            // Independent sign and frame check, even when generating the oracle.
            const float dx=p.x-(rotated?0.f:1.03125f),dy=p.y-(rotated?1.03125f:0.f);
            const bool alongY=rotated && (!field || dynamic);
            if((alongY?dy:dx)<=.01f || PxAbs(alongY?dx:dy)>1.e-5f || PxAbs(p.z)>1.e-5f ||
               (dynamic && !pin && !tgs && (alongY?l.y:l.x)>=-.1f)) return false;
        }
    }
    system->release(); user->release(); material->release(); shape->release();
    wall->release(); mesh->release(); rigid->release(); scene->release();
    return true;
}

enum class Series { box,filters,hulls,cores,surfaces,fields };
static bool suite(PxPhysics& physics,Context& context,PxCpuDispatcher& cpu,Trace& trace,Series series)
{
    const bool filters=series==Series::filters,hulls=series==Series::hulls;
    const bool cores=series==Series::cores,surfaces=series==Series::surfaces;
    const bool fields=series==Series::fields;
    constexpr char sdf[]="PhysX-4f5f4773/SDF/2";
    constexpr char mesh[]="PhysX-4f5f4773/Mesh/1";
    constexpr char core[]="PhysX-4f5f4773/Cores/1";
    constexpr char convex[]="PhysX-4f5f4773/Hulls/1";
    constexpr char box[]="PhysX-4f5f4773/Box/2",pairs[]="PhysX-4f5f4773/PairFlags/4";
    const char* tag=fields?sdf:surfaces?mesh:cores?core:hulls?convex:filters?pairs:box;
    const size_t bytes=fields?sizeof(sdf):surfaces?sizeof(mesh):cores?sizeof(core):hulls?sizeof(convex):filters?sizeof(pairs):sizeof(box);
#ifdef TEST_CUDA
    if(std::fwrite(tag,bytes,1,trace.file)!=1) return false;
#else
    char header[sizeof(pairs)];
    if(std::fread(header,bytes,1,trace.file)!=1 || std::memcmp(header,tag,bytes)) return false;
#endif
    if(fields)
    {
        for(unsigned test=0;test<5;++test)
        for(unsigned field=test?1u:0u;field<5;++field)
        for(unsigned actor=0;actor<3;++actor)
        for(unsigned mode=0;mode<4;++mode)
        {
            if(!field && actor==1) continue;
            if(!runField(physics,context,cpu,(mode&1)!=0,trace,test,field,(mode&2)!=0,actor!=0,actor==2))
            {
                std::printf("Particle SDF test %u field %u actor %u mode %u failed\n",test,field,actor,mode);
                return false;
            }
        }
        // Two points on a scaled horizontal panel. Tiny differences
        // in normalization can move later samples across texture cells.
        for(unsigned field=1;field<5;++field)
        for(unsigned test=5;test<=6;++test)
        for(unsigned mode=0;mode<2;++mode)
            if(!runField(physics,context,cpu,mode!=0,trace,test,field,false,false,false))
            {
                std::printf("Particle sustained SDF test %u field %u mode %u failed\n",test,field,mode);
                return false;
            }
    }
    else if(surfaces)
    {
        for(PxU32 variant=0;variant<20;++variant)
            for(PxU32 i=0;i<10;++i)
            {
                const bool moving=i>=8;
                const auto surfaceType=variant<12?PxGeometryType::eTRIANGLEMESH:PxGeometryType::eHEIGHTFIELD;
#ifndef TEST_CUDA
                const long at=std::ftell(trace.file);
                if(at<0) return false;
#endif
                if(!run(physics,context,cpu,(i&1)!=0,moving,moving || (i&2)!=0,trace,
                        i>=4 && !moving?Motion::spin:Motion::axial,Filter::none,
                        moving?Lifecycle::prescribed:Lifecycle::regular,surfaceType,variant))
                {
                    std::printf("Particle mesh variant %u mode %u failed\n",variant,i);
                    return false;
                }
#ifndef TEST_CUDA
                // Same lifecycle invariant as the box suite. CUDA 5.9.1
                // fails on removal and reinsertion in the mesh scene too.
                if(moving && (std::fseek(trace.file,at,SEEK_SET) ||
                    !run(physics,context,cpu,(i&1)!=0,true,true,trace,Motion::axial,Filter::none,
                         Lifecycle::reinsert,surfaceType,variant))) return false;
#endif
            }
    }
    else if(cores)
    {
        // Outer shell, near the point/segment core, 1.5x margin lateral contacts and penetration.
        for(PxU32 variant=0;variant<30;++variant)
            if(!primitive(physics,context,cpu,trace,PxGeometryType::eCONVEXCORE,variant))
            {
                std::printf("Particle core %u group %u failed\n",variant%6,variant/6);
                return false;
            }
    }
    else if(hulls)
    {
        // Face, edge, vertex, penetration, oriented anisotropic scale and shear.
        for(PxU32 variant=0;variant<8;++variant)
            if(!primitive(physics,context,cpu,trace,PxGeometryType::eCONVEXMESH,variant))
            {
                std::printf("Particle hull variant %u failed\n",variant);
                return false;
            }
    }
    else if(filters)
    {
        for(PxU32 mode=0;mode<PxU32(Filter::none);++mode)
        {
#ifndef TEST_CUDA
            // Compare every component to both stock insertion orders. Only
            // the second comparison is the independent disable control.
            float before[4*8*4];
            if(Filter(mode)==Filter::disableBeforeAdd)
            {
                float normal[4*8*4];
                if(std::fread(before,sizeof(before),1,trace.file)!=1 ||
                   std::fseek(trace.file,long(bytes),SEEK_SET) ||
                   std::fread(normal,sizeof(normal),1,trace.file)!=1 ||
                   std::memcmp(before,normal,sizeof(normal)) ||
                   std::fseek(trace.file,long(bytes+PxU32(Filter::disableAfterAdd)*sizeof(before)),SEEK_SET)) return false;
                trace.disableStock=before;
            }
#endif
            for(int i=0;i<4;++i)
                if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,false,trace,Motion::axial,Filter(mode)))
                {
                    std::printf("Particle filter mode %u config %d failed\n",mode,i);
                    return false;
                }
#ifndef TEST_CUDA
            if(Filter(mode)==Filter::disableBeforeAdd)
            {
                trace.disableStock=nullptr;
                if(trace.disableSamples!=128 || std::fseek(trace.file,long(bytes+(mode+1)*sizeof(before)),SEEK_SET)) return false;
                std::printf("Particle disable before insertion: %u/128 above 1e-5 vs stock, max %.9g, disable control passed\n",
                            trace.disableAbove,trace.disablePeak);
            }
#endif
        }
#ifndef TEST_CUDA
        const long start=std::ftell(trace.file);
        if(start<0) return false;
#endif
        for(int i=0;i<8;++i)
            if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                    Filter::none,Lifecycle::prescribed)) return false;
#ifndef TEST_CUDA
        // Lifecycle invariant against uninterrupted trajectories. Upstream
        // returns CUDA error 700 on this device when reinserting mid-run.
        if(std::fseek(trace.file,start,SEEK_SET)) return false;
        for(int i=0;i<8;++i)
            if(!run(physics,context,cpu,(i&1)!=0,(i&2)!=0,(i&4)!=0,trace,Motion::axial,
                    Filter::none,Lifecycle::reinsert)) return false;
        std::puts("Particle lifecycle: 64 CUDA frames, 64 reinsert continuity checks");
        std::printf("Particle filters: 352 CUDA frames, 32 disable-before-add checks, max %.9g\n",trace.peak);
        trace.peak=0;
#endif
        if(!primitive(physics,context,cpu,trace,PxGeometryType::eSPHERE) ||
           !primitive(physics,context,cpu,trace,PxGeometryType::eCAPSULE) ||
           !primitive(physics,context,cpu,trace,PxGeometryType::ePLANE)) return false;
    }
    else if(!primitive(physics,context,cpu,trace,PxGeometryType::eBOX)) return false;
#ifndef TEST_CUDA
    if(std::fgetc(trace.file)!=EOF || std::ferror(trace.file)) return false;
    if(fields) std::printf("Particle public SDF: 3136 CUDA frames, 53312 components, max %.9g\n",trace.peak);
    else if(surfaces) std::printf("Particle public meshes: 960 CUDA frames, 640 heightfield frames, 320 reinsert frames, max %.9g\n",trace.peak);
    else if(cores) std::printf("Particle public cores: 3360 CUDA frames, max %.9g\n",trace.peak);
    else if(hulls) std::printf("Particle public hulls: 896 CUDA frames, max %.9g\n",trace.peak);
    else if(filters) std::printf("Particle public primitives: 256 CUDA frames, max %.9g\n",trace.peak);
    else std::printf("Particle public scene: 112 CUDA frames, max %.9g\n",trace.peak);
#endif
    return true;
}

bool compareScenes(PxPhysics& physics,Context& context,const char* box,const char* pairs,const char* hulls,const char* cores,const char* surfaces,const char* fields)
{
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    if(!cpu) return false;
#ifdef TEST_CUDA
    constexpr auto mode="wb";
#else
    constexpr auto mode="rb";
#endif
    bool ok=true;
    const char* paths[]={box,pairs,hulls,cores,surfaces,fields};
    for(int i=0;i<6 && ok;++i)
    {
        Trace trace={};
        if(fopen_s(&trace.file,paths[i],mode)!=0) {ok=false; break;}
        ok=suite(physics,context,*cpu,trace,Series(i));
        if(std::fclose(trace.file)!=0) ok=false;
    }
    cpu->release();
    return ok;
}
}

#ifdef TEST_CUDA
int main(int argc,char** argv)
{
    const bool links=argc==3 && std::strcmp(argv[1],"--links")==0;
    if(!links && argc!=7) return 1;
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* foundation=PxCreateFoundation(PX_PHYSICS_VERSION,allocator,errors);
    if(!foundation) return 1;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*foundation,PxTolerancesScale());
    struct LocalGpuModule : PxGpuLoadHook
    {
        const char* getPhysXGpuDllName() const override { return "PhysXGpu.dll"; }
    } module;
    PxSetPhysXGpuLoadHook(&module);
    auto* context=PxCreateCudaContextManager(*foundation,PxCudaContextManagerDesc());
    auto* cpu=links?PxDefaultCpuDispatcherCreate(2):nullptr;
    const bool ok=physics && context && (links?(cpu && linkSuite(*physics,*context,*cpu,argv[2],nullptr,false)):compareScenes(*physics,*context,argv[1],argv[2],argv[3],argv[4],argv[5],argv[6]));
    if(cpu) cpu->release();
    if(ok && !links) std::puts("Particle box CUDA: 112 public scene frames and 704 filter/lifecycle/primitive frames and 896 hull frames and 3360 core frames and 960 mesh frames and 640 heightfield frames and 3136 SDF suite frames");
    if(context) context->release();
    if(physics) physics->release();
    foundation->release();
    return ok?0:2;
}

#else
bool particlePublicScenes(PxPhysics& physics,PxVulkanContext& context,const char* path)
{
    const std::string file(path),folder=file.substr(0,file.find_last_of("/\\")+1);
    auto* cpu=PxDefaultCpuDispatcherCreate(2);
    if(!cpu) return false;
    bool ok=true;
    for(bool mixed:{false,true})
        if(!linkSuite(physics,context,*cpu,(folder+"particle-links-propagated-v1.ref").c_str(),
                      (folder+"particle-links-stock-v1.ref").c_str(),mixed)) { ok=false; break; }
    cpu->release();
    return ok && compareScenes(physics,context,(folder+"particle-box-v2.ref").c_str(),
                         (folder+"particle-pair-modes-v4.ref").c_str(),(folder+"particle-hulls-v1.ref").c_str(),
                         (folder+"particle-cores-v1.ref").c_str(),(folder+"particle-meshes-v1.ref").c_str(),
                         (folder+"particle-sdf-v2.ref").c_str());
}
#endif
