// SPDX-License-Identifier: Apache-2.0
// Contact refresh across mutable heightfields, BV32 and sparse/dense SDF changes.
#include "SceneTrace.h"
#ifndef TEST_CUDA
#include <PxVulkanParticleBuffer.h>
#endif
#include "SDFCook.h"
#include <vector>

namespace {
constexpr PxU32 count=129;
#include "InstalledClient/ParticleIO.h"

enum Terrain : PxU32 { field, dense, spill, fieldSdf, quadSdf, overflowSdf };

PxTriangleMesh* cook(PxPhysics& sdk,bool quad,bool odd)
{
    std::vector<PxVec3> vertices;
    std::vector<PxU32> indices;
    if(quad)
    {
        vertices={{2,0,2},{2,0,3},{3,0,2},{3,0,3}};
        if(odd) indices={2,0,3,1,3,0};
        else indices={0,1,2,3,2,1};
    }
    else
    {
        constexpr PxU32 size=49;
        constexpr float step=1.f/16,dy=1.f/512;
        for(unsigned i=0;i<size;i++)
        for(unsigned j=0;j<size;j++)
        {
            const float h=odd?dy*(int((i*17+j*11+29)%13)-6):0.f;
            vertices.push_back(PxVec3(i*step,h,j*step));
            unsigned k=i*size+j;
            if(i+1<size && j+1<size)
                indices.insert(indices.end(),{k,k+1,k+size,k+size+1,k+size,k+1});
        }
    }
    PxTriangleMeshDesc d;
    d.points.count=PxU32(vertices.size()); d.points.data=vertices.data(); d.points.stride=sizeof(PxVec3);
    d.triangles.count=PxU32(indices.size()/3); d.triangles.data=indices.data(); d.triangles.stride=12;
    PxCookingParams p{PxTolerancesScale()};
    p.buildGPUData=true;
    return PxCreateTriangleMesh(p,d,sdk.getPhysicsInsertionCallback());
}

bool test(PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,bool tgs,bool reinsert,Trace& trace,Particles* baseline=nullptr)
{
    const bool useField=mode==field || mode==fieldSdf || mode==overflowSdf;
    const bool quad=mode==quadSdf;
    const bool useSdf=mode==spill || mode==fieldSdf || mode==overflowSdf || quad;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&cpu;
    desc.filterShader=PxDefaultSimulationFilterShader;
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    if(tgs) desc.flags|=PxSceneFlag::eENABLE_EXTERNAL_FORCES_EVERY_ITERATION_TGS;
    desc.gravity=PxVec3(0);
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
    auto* ground=sdk.createRigidStatic(PxTransform(PxIdentity));
    auto* ball=sdk.createRigidDynamic(PxTransform(PxVec3(5,.21875f,5)));

    PxHeightFieldSample samples[81]={};
    PxHeightFieldDesc grid;
    grid.nbRows=grid.nbColumns=9;
    grid.samples.data=samples;
    grid.samples.stride=sizeof(samples[0]);
    auto* hf=useField?PxCreateHeightField(grid,sdk.getPhysicsInsertionCallback()):nullptr;
    if(!rigid || !scene || !material || !ground || !ball || !system || !user) return false;
    PxTriangleMesh* even=nullptr;
    PxTriangleMesh* odd=nullptr;
    PxShape* terrain=nullptr;
    if(useField)
    {
        if(!hf) return false;
        terrain=sdk.createShape(PxHeightFieldGeometry(hf,{},.015625f,1,1),*rigid,true);
    }
    else
    {
        even=cook(sdk,quad,false);
        odd=cook(sdk,quad,true);
        if(!even || !odd) return false;
        terrain=sdk.createShape(PxTriangleMeshGeometry(even),*rigid,true);
    }
    if(!terrain) return false;
    if(!useField && !quad)
    {
        const PxVec3 origin(1.625f,0,1.8125f);
        terrain->setLocalPose(PxTransform(origin,PxQuat(.27f,PxVec3(0,1,0))));
        if(mode==spill)
        {
            // Two six-hit meshes fill the one-way budget, so the SDF contact spills.
            auto* other=sdk.createShape(PxTriangleMeshGeometry(even),*rigid,true);
            if(!other) return false;
            other->setLocalPose(PxTransform(origin+PxVec3(.013671875f,-.00390625f,.005859375f)));
            if(!ground->attachShape(*other)) return false;
            other->release();
        }
    }
    if(mode==overflowSdf)
    {
        // The two six-hit meshes fill all static slots before the SDF
        // and the edited heightfield. Both later contacts must spill.
        for(PxU32 i=0;i<2;++i)
        {
            auto* layer=cook(sdk,false,false);
            if(!layer) return false;
            auto* floor=sdk.createShape(PxTriangleMeshGeometry(layer),*rigid,true);
            layer->release();
            if(!floor) return false;
            const PxVec3 origin(1.625f,0,1.8125f);
            floor->setLocalPose(PxTransform(origin+PxVec3(i*.013671875f,-.00390625f*(i+1),i*.005859375f)));
            if(!ground->attachShape(*floor)) return false;
            floor->release();
        }
    }
    PxTriangleMesh* fields[4]={};
    PxShape* panel=nullptr;
    if(useSdf)
    {
        for(unsigned i=0;i<4;++i)
        {
            fields[i]=scenesdf::cook(i,false,sdk.getPhysicsInsertionCallback());
            if(!fields[i]) return false;
        }
        panel=sdk.createShape(PxTriangleMeshGeometry(fields[0]),*rigid,true);
        if(!panel) return false;
        panel->setLocalPose(PxTransform(PxVec3(1.25f,0,2.625f)));
        if(!ground->attachShape(*panel)) return false;
    }
    auto* round=sdk.createShape(PxSphereGeometry(.25f),*rigid,true);
    if(!round || !ground->attachShape(*terrain) || !ball->attachShape(*round) ||
       !scene->addActor(*ground) || !scene->addActor(*system)) return false;
    system->setSolverIterationCounts(4,1);
    system->setContactOffset(.125f);
    system->setRestOffset(.0625f);
    system->setParticleFlag(PxParticleFlag::eDISABLE_SELF_COLLISION,true);
    system->setParticleFlag(PxParticleFlag::eENABLE_SPECULATIVE_CCD,true);
    const PxU32 phase=system->createPhase(material,{});
    Particles data={};
    for(PxU32 f=0;f<12;++f)
    {
        if(reinsert && (f==5 || f==9))
        {
            scene->removeActor(*system);
            if(!scene->addActor(*system)) return false;
        }
        if(f && panel) panel->setGeometry(PxTriangleMeshGeometry(fields[f%4]));
        if(f==4 || f==8)
        {
            ball->setGlobalPose(PxTransform(PxVec3(5,.21875f,5)));
            ball->setLinearVelocity(PxVec3(0));
            if(!scene->addActor(*ball)) return false;
        }
        if(f==6 || f==10) scene->removeActor(*ball);
        const bool hole=(f%3)==1,raised=(f%3)==2;
        if(f && useField)
        {
            for(PxU32 r=2;r<=4;++r)
            for(PxU32 c=2;c<=4;++c)
            {
                auto& s=samples[9*r+c];
                s.height=raised?1:0;
                s.materialIndex0=hole?127:0;
                s.materialIndex1=hole?127:0;
                if(f%2) s.setTessFlag(); else s.clearTessFlag();
            }
            const auto last=hf->getTimestamp();
            if(!hf->modifySamples(0,0,grid,true) || hf->getTimestamp()==last) return false;
            terrain->setGeometry(PxHeightFieldGeometry(hf,{},.015625f,1,1));
        }
        if(f && !useField)
        {
            terrain->setGeometry(PxTriangleMeshGeometry(f%2?odd:even));
            if(quad) terrain->setLocalPose(PxTransform(PxVec3(0,hole?-2.f:raised?.015625f:0.f,0)));
        }
        for(PxU32 i=0;i<count;++i)
        {
            data.position[i]=PxVec4(2.28125f+(i%13)*.001953125f,.03125f,2.25f+(i/13)*.0625f,1);
            data.velocity[i]=PxVec4(0,-.25f,0,0);
            data.phase[i]=phase;
        }
        if(!transfer(ctx,*user,data,true)) return false;
        user->setNbActiveParticles(count);
        user->raiseFlags(PxParticleBufferFlag::eALL);
        if(!f) system->addParticleBuffer(user);
        PxU32 error=0;
        if(!scene->simulate(.0625f) || !scene->fetchResults(true,&error) || error) return false;
        scene->fetchResultsParticleSystem();
        if(!transfer(ctx,*user,data,false)) return false;
        if(baseline)
        {
            if(!reinsert)
            {
                baseline[f]=data;
                continue;
            }
            if(std::memcmp(baseline[f].position,data.position,sizeof(data.position)) ||
               std::memcmp(baseline[f].velocity,data.velocity,sizeof(data.velocity)))
            {
                std::printf("Particle terrain reinsert mismatch mode=%u tgs=%u frame=%u\n",mode,unsigned(tgs),f);
                return false;
            }
        }
        for(PxU32 i=0;i<count;++i)
        {
            const PxVec4 pair[]={data.position[i],data.velocity[i]};
            if(!trace.compare(pair,2,(12*PxU32(tgs)+f)*count+i,"terrain particle")) return false;
        }
    }
    system->release(); user->release(); material->release(); terrain->release(); round->release();
    if(even) even->release();
    if(odd) odd->release();
    if(panel) panel->release();
    for(auto* mesh:fields) if(mesh) mesh->release();
    ball->release(); ground->release();
    if(hf) hf->release();
    rigid->release(); scene->release();
    return true;
}
}

int main(int argc,char** argv)
{
    const PxU32 modes[]={field,dense,spill};
    const PxU32 mixed[]={fieldSdf};
    const PxU32 control[]={quadSdf};
    const PxU32 overflow[]={overflowSdf};
    bool reinsert=false;
    auto run=[&](PxPhysics& sdk,Context& ctx,PxCpuDispatcher& cpu,PxU32 mode,Trace& trace)
    {
        // A matching CUDA tolerance alone can hide an ordering change on
        // rebind. Also compare both Vulkan runs bit for bit on this device.
        std::vector<Particles> baseline(reinsert?12:0);
        for(bool tgs:{false,true})
        {
            if(reinsert && !test(sdk,ctx,cpu,mode,tgs,false,trace,baseline.data())) return false;
            if(!test(sdk,ctx,cpu,mode,tgs,reinsert,trace,reinsert?baseline.data():nullptr)) return false;
        }
        return true;
    };
    // The validation kit uses fixed modes. The independent CUDA probe
    // uses the base executable with an explicit command-line selection.
#if defined(TEST_MIXED_OVERFLOW)
    const char* option="--mixed-overflow";
#elif defined(TEST_MIXED_FIELD)
    const char* option="--mixed-field";
#elif defined(TEST_MIXED_QUAD)
    const char* option="--mixed-quad";
#elif defined(TEST_TERRAIN_REINSERT)
    const char* option="--reinsert";
#else
    const char* option="";
    if(argc>2 && (!std::strcmp(argv[1],"--mixed-field") || !std::strcmp(argv[1],"--mixed-quad")
                  || !std::strcmp(argv[1],"--mixed-overflow")
#ifndef TEST_CUDA
        || !std::strcmp(argv[1],"--reinsert")
#endif
        ))
    {
        option=argv[1];
        ++argv;
        --argc;
    }
#endif
    if(!std::strcmp(option,"--mixed-overflow"))
        return sceneTraceMain(argc,argv,"Particle mixed overflow",overflow,run);
    if(!std::strcmp(option,"--mixed-field"))
        return sceneTraceMain(argc,argv,"Particle mixed field",mixed,run);
    if(!std::strcmp(option,"--mixed-quad"))
        return sceneTraceMain(argc,argv,"Particle mixed quad",control,run);
    if(!std::strcmp(option,"--reinsert"))
    {
        reinsert=true;
        return sceneTraceMain(argc,argv,"Particle terrain reinsert",modes,run);
    }
    return sceneTraceMain(argc,argv,"Particle terrain",modes,run);
}
