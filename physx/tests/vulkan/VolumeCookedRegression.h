// SPDX-License-Identifier: Apache-2.0
static bool volumeCookedCase(PxPhysics& sdk,vk::Context& ctx,std::istream& stream,std::istream& reports,PxU32 mode,
                             const VolumeSceneMaterials& table,bool sleep=false,bool targets=false,std::istream* stress=nullptr)
{
    PxU32 info[6];
    if(!stream.read(reinterpret_cast<char*>(info),24) || info[0]!=mode || info[5]!=(sleep?96u:32u)) return false;
    const bool self=mode>=32,grid=!self && mode>=24,six=!self && !grid && mode>=8,duplicate=six && mode>=16;
    const bool fine=(mode&1)!=0,vox=six || fine,tgs=(mode&2)!=0;
    if(self)
    {
        if(info[1]!=8 || info[2]!=8 || info[3]!=2 || info[4]!=2) return false;
    }
    else if(grid)
    {
        if(info[1]!=729 || info[2]!=729 || info[3]!=3072 || info[4]!=3072) return false;
    }
    else if(info[2]!=5 || info[4]!=4 || info[1]!=(six && fine?316u:vox?84u:5u) || info[3]!=(six?((fine?972u:192u)+(duplicate?12u:0u)):vox?160u:4u)) return false;
    const PxVec3 points[]={{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
    const PxU32 triangles[]={0,2,1,0,1,3,0,3,2,1,2,3};
    PxSimpleTriangleMesh surface;
    surface.points={};
    surface.points.count=4;
    surface.points.stride=sizeof(PxVec3);
    surface.points.data=points;
    surface.triangles.count=4;
    surface.triangles.stride=3*sizeof(PxU32);
    surface.triangles.data=triangles;
    PxCookingParams params(sdk.getTolerancesScale());
    params.buildGPUData=true;
    auto& insert=sdk.getPhysicsInsertionCallback();
    using ExtVolume=PxDeformableVolumeExt;
    auto* asset=self?cookSelfVolume(params,insert):grid?cookDenseVolume(params,insert):six?cookSix(params,surface,insert,fine?8:4,duplicate):
                    vox?ExtVolume::createDeformableVolumeMesh(params,surface,4,insert):
                    ExtVolume::createDeformableVolumeMeshNoVoxels(params,surface,insert);
    if(!asset) return false;

    struct Owner { PxDeformableVolumeMesh* mesh; ~Owner(){ if(mesh) mesh->release(); } } owner{asset};
    vk::VolumePlan baked;
    using Material=vk::VolumePlan::Material;
    const Material& material=table.initial;
    PxQuat rotation(PxIdentity);
    const auto limit=ctx.properties.limits.maxStorageBufferRange;
    if(!baked.build(*asset,&material,1,rotation,limit)) return false;
    auto l=baked.layout();
    const auto& schedule=baked.schedule();
    PxU32 n=l.vertices,m=l.collision,t=l.tets;
    if(l.jacobi!=(duplicate?8u:0u) || n!=info[1] || m!=info[2] || t!=info[3] || schedule.arity!=(six?6u:vox?5u:1u) ||
       baked.build(*asset,&material,1,rotation,1) || baked.build(*asset,nullptr,1,rotation,limit)) return false;
    Material invalid=material;
    invalid.poisson=.75f;
    if(baked.build(*asset,&invalid,1,rotation,limit)) return false;
    auto* shape=sdk.createShape(PxTetrahedronMeshGeometry(asset->getCollisionMesh()),&table.volume,1,true,
                                PxShapeFlag::eSIMULATION_SHAPE|PxShapeFlag::eSCENE_QUERY_SHAPE);
    if(!shape) return false;
    // Initialize through the application API. Do not seed the candidate
    // buffers from the captured CUDA trajectory.
    ParticleSceneMaterials::Dispatcher dispatcher;
    PxSceneDesc desc(sdk.getTolerancesScale());
    desc.cpuDispatcher=&dispatcher;
    desc.filterShader=ParticleSceneMaterials::filter;
    desc.gravity=sleep?PxVec3(0):PxVec3(0,-9.8125f,0);
    desc.flags|=PxSceneFlag::eENABLE_GPU_DYNAMICS;
    desc.broadPhaseType=PxBroadPhaseType::eGPU;
    desc.solverType=tgs?PxSolverType::eTGS:PxSolverType::ePGS;
    struct SceneOwner { PxScene* scene; ~SceneOwner() { PX_RELEASE(scene); } } scene{PxCreateVulkanScene(sdk,desc,ctx)};
    if(!scene.scene) return false;
    struct Body
    {
        PxDeformableVolume* actor;
        PxVec4 *pos=nullptr,*vel=nullptr,*col=nullptr,*rest=nullptr;
        ~Body()
        {
            PxFreeVulkanVolumeHostMirror(pos,vel,col,rest);
            PX_RELEASE(actor);
        }
    } body{PxCreateVulkanDeformableVolume(sdk,ctx)};
    const bool attached=body.actor && body.actor->attachShape(*shape) &&
        body.actor->attachSimulationMesh(*asset->getSimulationMesh(),*asset->getDeformableVolumeAuxData());
    shape->release();
    if(!attached || !scene.scene->addActor(*body.actor) || body.actor->getScene()!=scene.scene ||
       scene.scene->getNbDeformableVolumes()!=1 || body.actor->getGpuDeformableVolumeIndex()==PX_MAX_U32) return false;
    PxDeformableVolume* found=nullptr;
    if(scene.scene->getDeformableVolumes(&found,1)!=1 || found!=body.actor ||
       scene.scene->getDeformableVolumes(&found,1,1)) return false;
    owner.mesh->release();
    owner.mesh=nullptr;
    ExtVolume::allocateAndInitializeHostMirror(*body.actor,nullptr,body.pos,body.vel,body.col,body.rest);
    if(!body.pos || !body.vel || !body.col || !body.rest) return false;
    ExtVolume::transform(*body.actor,PxTransform(PxVec3(0,2,0)),1.f,body.pos,body.vel,body.col,body.rest);
    ExtVolume::updateMass(*body.actor,100.f,50.f,body.pos);
    if(self) placeSelfVolume(*body.actor,mode,body.pos,body.vel);
    else if((mode&4) && !targets)
        for(PxU32 i=0;i<n;++i) body.vel[i].x=sleep?.015625f:(body.pos[i].y-2.f)*.75f;
    ExtVolume::copyToDevice(*body.actor,PxDeformableVolumeDataFlag::eALL,body.pos,body.vel,body.col,body.rest);
    body.actor->setDeformableBodyFlag(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION,!self);
    body.actor->setSolverIterationCounts(8,1);
    const bool refreshed=baked.refresh(*table.scenes[0],ctx,*body.actor->getShape());
    if(!refreshed || baked.refresh(&invalid,1) || baked.refresh(nullptr,0)) return false;
    VolumeChecks check(ctx);
    check.time={0,-9.8125f,0,1.f/128.f,tgs?2.f*std::sqrt(.125f):1.f,.4f,tgs?8u:0u,false};
    auto& pass=check.pass;
    auto& input=check.input;
    auto& state=check.state;
    auto& next=check.next;
    auto& work=check.work;
    auto& stage=check.recorded;
    using Field=PxDeformableVolumeDataFlag;
    vk::VolumeStreams buffers(ctx);
    if(!input.create(ctx,schedule.inputBytes(l),true) || !state.create(ctx,schedule.stateBytes(l),false) ||
       !next.create(ctx,state.size,false) || !work.create(ctx,schedule.workBytes(l),true) ||
       !stage.create(ctx,32ull*(n+m),true,false,true)) return false;
    if(buffers.attachSimulation(0) || !buffers.attachSimulation(n) || !buffers.attachCollision(m) ||
       buffers.attachCollision(m) || buffers.attachSimulation(n) || buffers.get(Field::eALL)) return false;
    auto* sim=buffers.get(Field::eSIM_POSITION_INVMASS);
    const auto handle=sim?sim->handle:VK_NULL_HANDLE;
    buffers.detachCollision();
    if(!handle || !buffers.attachCollision(m) || sim->handle!=handle) return false;
    const auto* rest=buffers.get(Field::eREST_POSITION_INVMASS);
    const auto other=rest?rest->handle:VK_NULL_HANDLE;
    buffers.detachSimulation();
    if(!other || !buffers.attachSimulation(n) || rest->handle!=other) return false;
    vk::VolumeLayout::Body header={0,0,0,0,0,.05f,PX_MAX_F32,0,.1f,.05f,10,0};
    if(baked.write(input.mapped,input.size-1,header)) return false;
    header.flags=vk::VolumeLayout::Targets;
    if(baked.write(input.mapped,input.size,header)) return false;
    header.flags=0;
    if(!baked.write(input.mapped,input.size,header)) return false;
    std::vector<float> truth(8*(n+m));
    if(!stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4)) return false;
    auto* x=static_cast<float*>(stage.mapped);
    auto* v=static_cast<PxVec4*>(stage.mapped);
    const PxVulkanVolumeHostData host={v,v+n,v+2*n,v+2*n+m,n,m};
    if(!PxDownloadVulkanVolumeData(*body.actor,host,Field::eALL)) return false;
    for(PxU32 j=0;j<truth.size();++j)
        if(!std::isfinite(x[j]) || x[j]!=truth[j])
        {
            std::printf("Volume initialization mode %u word %u got %.9g expected %.9g\n",mode,j,x[j],truth[j]);
            return false;
        }
    if(!pass.init() || !pass.begin()) return false;
    vkCmdFillBuffer(pass.cmd,state.handle,0,state.size,0);
    auto shortStage=stage;
    --shortStage.size;
    auto bad=l;
    ++bad.vertices;
    if(buffers.upload(pass.cmd,stage,16) || buffers.download(pass.cmd,shortStage,Field::eALL) ||
       buffers.gather(pass.cmd,state,bad,Field::eALL) || buffers.publish(pass.cmd,*rest,l) ||
       !buffers.upload(pass.cmd,stage,Field::ePOSITION_INVMASS|Field::eREST_POSITION_INVMASS) ||
       !buffers.upload(pass.cmd,stage,Field::eSIM_POSITION_INVMASS|Field::eSIM_VELOCITY) ||
       !buffers.gather(pass.cmd,state,l,Field::eALL)) return false;
    const float wake=.4f;
    vkCmdUpdateBuffer(pass.cmd,state.handle,16ull*(2*n+m),4,&wake);
    vkCmdFillBuffer(pass.cmd,stage.handle,0,stage.size,0xcdcdcdcdu);
    if(!buffers.download(pass.cmd,stage,Field::eALL) || !pass.finish() ||
       std::memcmp(x,truth.data(),size_t(stage.size))) return false;
    std::vector<PxVec4> publicState(2*(n+m));
    auto* base=publicState.data();
    const PxVulkanVolumeHostData external={base,base+n,base+2*n,base+2*n+m,n,m};
    float publicPeak=0.f,reportPeak=0.f,stressPeak=0.f;
    const PxU32 tetCount=body.actor->getCollisionMesh()->getNbTetrahedrons();
    struct TensorReadback
    {
        vk::ComputePass submit;
        vk::Buffer data;
        explicit TensorReadback(vk::Context& context):submit(context) {}
        ~TensorReadback(){data.destroy(submit.device);}
    } tensors(ctx);
    std::vector<float> expected;
    VkDescriptorBufferInfo tensor={};
    bool singular=false;
    if(stress)
    {
        body.actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::eCOMPUTE_STRESS_TENSOR,true);
        expected.resize(9*tetCount);
        if(PxGetVulkanVolumeStressBuffer(*body.actor,tensor,singular) || tensor.buffer || !tensors.submit.createCommands() ||
           !tensors.data.create(ctx,36ull*tetCount,true,false,true)) return false;
    }
    const auto publicFrame=[&](PxU32 f){
        PxU32 status=0;
        if(!scene.scene->simulate(1.f/128.f) || !scene.scene->fetchResults(true,&status) || status ||
           !PxDownloadVulkanVolumeData(*body.actor,external,Field::eALL)) return false;
        if(stress)
        {
            VkDescriptorBufferInfo view={};
            if(!PxGetVulkanVolumeStressBuffer(*body.actor,view,singular) || singular || !view.buffer || view.offset ||
               view.range!=tensors.data.size || (tensor.buffer && tensor.buffer!=view.buffer) ||
               !stress->read(reinterpret_cast<char*>(expected.data()),view.range) || !tensors.submit.begin()) return false;
            tensor=view;
            const VkBufferCopy copy={view.offset,0,view.range};
            VkMemoryBarrier barrier={};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(tensors.submit.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&barrier,0,nullptr,0,nullptr);
            vkCmdCopyBuffer(tensors.submit.cmd,view.buffer,tensors.data.handle,1,&copy);
            if(!tensors.submit.finish()) return false;
            const auto* result=static_cast<const float*>(tensors.data.mapped);
            for(PxU32 j=0;j<expected.size();++j)
            {
                const float err=std::fabs(result[j]-expected[j]);
                if(!std::isfinite(err) || err>1.e-5f)
                {
                    std::printf("Scene stress mode %u frame %u word %u got %.9g expected %.9g\n",mode,f,j,result[j],expected[j]);
                    return false;
                }
                stressPeak=PxMax(stressPeak,err);
            }
        }
        else if(PxGetVulkanVolumeStressBuffer(*body.actor,tensor,singular) || tensor.buffer) return false;
        const auto* actual=reinterpret_cast<const float*>(publicState.data());
        const auto bounds=body.actor->getWorldBounds(1.f);
        if(!bounds.isValid() || bounds.isEmpty()) return false;
        float metadata[8];
        if(!reports.read(reinterpret_cast<char*>(metadata),sizeof(metadata))) return false;
        const float values[]={bounds.minimum.x,bounds.minimum.y,bounds.minimum.z,
                              bounds.maximum.x,bounds.maximum.y,bounds.maximum.z,
                              body.actor->getWakeCounter(),body.actor->isSleeping()?1.f:0.f};
        for(PxU32 j=0;j<8;++j)
        {
            const float err=PxAbs(values[j]-metadata[j]);
            if(!PxIsFinite(err) || err>1.e-5f)
            {
                std::printf("Volume report mode %u frame %u field %u got %.9g expected %.9g\n",mode,f,j,values[j],metadata[j]);
                return false;
            }
            reportPeak=PxMax(reportPeak,err);
        }
        if((sleep || targets) && !stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4)) return false;
        if(std::memcmp(actual+4*(2*n+m),truth.data()+4*(2*n+m),16*m)) return false;
        for(PxU32 j=0;j<4*(2*n+m);++j)
        {
            const float publicError=std::fabs(actual[j]-truth[j]);
            if(!std::isfinite(publicError) || publicError>1.e-5f)
            {
                std::printf("Public volume mode %u frame %u word %u got %.9g expected %.9g\n",mode,f,j,actual[j],truth[j]);
                return false;
            }
            publicPeak=PxMax(publicPeak,publicError);
        }
        return true;
    };
    if(self)
    {
        struct FilterOwner
        {
            PxDeformableElementFilter* first=nullptr;
            PxDeformableElementFilter* duplicate=nullptr;
            ~FilterOwner(){ PX_RELEASE(duplicate); PX_RELEASE(first); }
        } filters;
        if(mode>=40)
        {
            filters.first=createSelfFilter(sdk,*body.actor,(mode&4)!=0);
            filters.duplicate=createSelfFilter(sdk,*body.actor,(mode&4)!=0);
            if(!filters.first || !filters.duplicate || filters.first==filters.duplicate) return false;
            PxActor *a=nullptr,*b=nullptr;
            filters.first->getActors(a,b);
            if(a!=body.actor || b!=body.actor) return false;
        }
        for(PxU32 f=1;f<=info[5];++f)
        {
            if(f==3) PX_RELEASE(filters.duplicate);
            if(f==5) PX_RELEASE(filters.first);
            if(!stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4) || !publicFrame(f)) return false;
            if(f==1 || (mode>=40 && f==5))
            {
                float speed=0;
                for(PxU32 j=0;j<n;++j) speed=PxMax(speed,PxAbs(publicState[n+j].z));
                if((speed>.001f)!=(mode>=40?f==5:(mode&4)==0)) return false;
            }
        }
        std::printf("Volume public self mode %u max %.9g reports %.9g\n",mode,publicPeak,reportPeak);
        return true;
    }
    if(targets)
    {
        struct Input
        {
            vk::Context& ctx;
            PxDeformableVolume& actor;
            vk::Buffer data;
            ~Input()
            {
                PxSetVulkanVolumeKinematicTargets(actor,ctx,nullptr);
                data.destroy(ctx.device);
            }
        } goal{ctx,*body.actor,{}};
        if(!goal.data.create(ctx,16ull*(n+2),true)) return false;
        auto* p=static_cast<PxVec4*>(goal.data.mapped);
        p[0]=p[n+1]=PxVec4(-37.f);
        const VkDescriptorBufferInfo range={goal.data.handle,16,16ull*n};
        const bool partial=(mode&4)!=0;
        if(partial) body.actor->setDeformableVolumeFlag(PxDeformableVolumeFlag::ePARTIALLY_KINEMATIC,true);
        else body.actor->setDeformableBodyFlag(PxDeformableBodyFlag::eKINEMATIC,true);
        for(PxU32 f=1;f<=32;++f)
        {
            for(PxU32 i=0;i<n;++i)
                p[i+1]=PxVec4(body.pos[i].getXYZ()+PxVec3(f/1024.f,0,0),partial && i%2?1.f:0.f);
            if((f==1 || f==17) && !PxSetVulkanVolumeKinematicTargets(*body.actor,ctx,&range)) return false;
            if(f==2)
            {
                auto wrongRange=range;
                wrongRange.offset=4;
                if(PxSetVulkanVolumeKinematicTargets(*body.actor,ctx,&wrongRange)) return false;
                wrongRange.offset=16;
                wrongRange.range-=16;
                if(PxSetVulkanVolumeKinematicTargets(*body.actor,ctx,&wrongRange)) return false;
                wrongRange=range;
                wrongRange.offset=UINT64_MAX-15;
                if(PxSetVulkanVolumeKinematicTargets(*body.actor,ctx,&wrongRange)) return false;
            }
            if(f==13 && !PxSetVulkanVolumeKinematicTargets(*body.actor,ctx,nullptr)) return false;
            if(f==29) body.actor->setKinematicTargetBufferD(nullptr);
            if(!publicFrame(f) || p[0]!=PxVec4(-37.f) || p[n+1]!=PxVec4(-37.f)) return false;
        }
        std::printf("Volume targets mode %u max %.9g reports %.9g\n",mode,publicPeak,reportPeak);
        return true;
    }
    if(sleep)
    {
        for(PxU32 f=1;f<=96;++f)
        {
            if(f==64) body.actor->setWakeCounter(.125f);
            if(f==84)
            {
                scene.scene->setGravity(PxVec3(0,-9.8125f,0));
                body.actor->setWakeCounter(.4f);
            }
            if(!publicFrame(f)) return false;
        }
        std::printf("Volume sleep mode %u max %.9g reports %.9g\n",mode,publicPeak,reportPeak);
        return true;
    }
    float peak[3]={};
    PxU32 diff[3]={};
    for(PxU32 f=0;f<=32;++f)
    {
        std::memset(x,0xcd,size_t(stage.size));
        if(!pass.init() || !pass.begin() || !pass.prepare(pass.cmd,l,check.time,input,state,next,work,&schedule)) return false;
        for(PxU32 j=0;j<9;++j)
        {
            if(!f && j==8)
                vkCmdFillBuffer(pass.cmd,next.handle,l.stateBytes()+16ull*(t-1),4,0x7f800000u);
            if((tgs && j<8 && !pass.step()) || !pass.solveElastic(j==8)) return false;
        }
        if(!pass.finalize() || !pass.commit() || !buffers.publish(pass.cmd,state,l) ||
           !buffers.download(pass.cmd,stage,Field::eALL) || !pass.finish()) return false;
        PxU32 error=static_cast<PxU32*>(work.mapped)[0];
        // The extra first submission poisons the final rotation late.
        // Publishing the last committed state must preserve every word.
        if(!f)
        {
            if(error!=512 || std::memcmp(x,truth.data(),size_t(stage.size))) return false;
            continue;
        }
        if(error){ std::printf("Error %u\n",error);return false; }
        if(!stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4)) return false;
        if(!publicFrame(f)) return false;
        if(std::memcmp(x+4*(2*n+m),truth.data()+4*(2*n+m),16*m)) return false;
        for(PxU32 j=0;j<4*(2*n+m);++j)
        {
            if(!std::isfinite(x[j]) || !std::isfinite(truth[j])) return false;
            PxU32 type=j/(4*n);
            float err=std::fabs(x[j]-truth[j]);
            if(err>peak[type]) peak[type]=err;
            if(err>1.e-5f && !diff[type]++) std::printf("Volume cooked mode %u frame %u channel %u got %.9g expected %.9g\n",mode,f,j,x[j],truth[j]);
        }
    }
    if(mode%3==0)
    {
        scene.scene->removeActor(*body.actor);
        if(PxGetVulkanVolumeStressBuffer(*body.actor,tensor,singular) || tensor.buffer) return false;
        if(body.actor->getScene() || scene.scene->getNbDeformableVolumes() ||
           !scene.scene->addActor(*body.actor)) return false;
        PX_RELEASE(scene.scene);
        if(body.actor->getScene()) return false;
    }
    else if(mode%3==1)
    {
        PX_RELEASE(body.actor);
        if(scene.scene->getNbDeformableVolumes()) return false;
    }
    if(stress) std::printf("Volume scene stress mode %u tets %u max %.9g\n",mode,tetCount,stressPeak);
    std::printf("Volume public mode %u max %.9g reports %.9g\n",mode,publicPeak,reportPeak);
    std::printf("Volume cooked mode %u max x/v/c %.9g %.9g %.9g, outside %u %u %u\n",mode,peak[0],peak[1],peak[2],diff[0],diff[1],diff[2]);
    return !(diff[0] || diff[1] || diff[2]);
}
static bool volumeCooked(PxPhysics& physics,vk::Context& ctx,const std::string& path)
{
    VolumeSceneMaterials table;
    if(!table.run(physics,ctx)) return false;
    const std::string directory=path.substr(0,path.find_last_of("/\\")+1);
    // Match the original SDK scene's dynamic friction after the independent
    // material snapshot test changed it to 0.45.
    table.volume->setDynamicFriction(.1f);
    std::ifstream self(directory+"volume-self-v1.ref",std::ios::binary);
    std::ifstream selfReports(directory+"volume-self-reports-v1.ref",std::ios::binary);
    for(PxU32 mode=32;mode<=38;mode+=2)
        if(!volumeCookedCase(physics,ctx,self,selfReports,mode,table)) return false;
    if(self.tellg()!=67680 || selfReports.tellg()!=4096) return false;
    for(auto* source:{&self,&selfReports})
        if(source->peek()!=std::char_traits<char>::eof() || source->bad()) return false;
    std::puts("Volume public self: 128 CUDA frames, 12288 dynamic components, 1024 reports and rest filtering passed");
    std::ifstream filters(directory+"volume-filter-v1.ref",std::ios::binary);
    std::ifstream filterReports(directory+"volume-filter-reports-v1.ref",std::ios::binary);
    for(PxU32 mode=40;mode<=46;mode+=2)
        if(!volumeCookedCase(physics,ctx,filters,filterReports,mode,table)) return false;
    if(filters.tellg()!=67680 || filterReports.tellg()!=4096) return false;
    for(auto* source:{&filters,&filterReports})
        if(source->peek()!=std::char_traits<char>::eof() || source->bad()) return false;
    std::puts("Volume filters: 128 CUDA frames, pairs, wildcard, duplicate and release passed");
    std::ifstream dense(directory+"volume-grid-v1.ref",std::ios::binary);
    std::ifstream gridReports(directory+"volume-grid-reports-v1.ref",std::ios::binary);
    std::ifstream tensors(directory+"volume-grid-stress-v1.ref",std::ios::binary);
    for(PxU32 mode=28;mode<=30;mode+=2)
        if(!volumeCookedCase(physics,ctx,dense,gridReports,mode,table,false,false,&tensors)) return false;
    if(dense.tellg()!=3079344 || gridReports.tellg()!=2048 || tensors.tellg()!=7077888) return false;
    for(auto* source:{&dense,&gridReports,&tensors})
        if(source->peek()!=std::char_traits<char>::eof() || source->bad()) return false;
    std::puts("Volume grid: 64 frames, 559872 dynamic and 1769472 stress components passed");
    std::ifstream stream(directory+"volume-v2.ref",std::ios::binary);
    std::ifstream stress(directory+"volume-scene-stress-v1.ref",std::ios::binary);
    std::ifstream reports(directory+"volume-reports-v1.ref",std::ios::binary);
    for(PxU32 mode=0;mode<24;++mode)
        if(!volumeCookedCase(physics,ctx,stream,reports,mode,table,false,false,&stress)) return false;
    if(stress.tellg()!=110592 || stress.peek()!=std::char_traits<char>::eof() || stress.bad()) return false;
    std::puts("Volume scene stress: 768 frames, 27648 CUDA tensor components passed");
    if(reports.tellg()!=24576 || reports.peek()!=std::char_traits<char>::eof() || reports.bad()) return false;
    if(stream.tellg()!=3882432 || stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::ifstream sleep(directory+"volume-sleep-v2.ref",std::ios::binary);
    for(PxU32 mode=0;mode<8;++mode)
        if(!volumeCookedCase(physics,ctx,sleep,sleep,mode,table,true)) return false;
    if(sleep.tellg()!=1253952 || sleep.peek()!=std::char_traits<char>::eof() || sleep.bad()) return false;
    std::ifstream targets(directory+"volume-targets-v1.ref",std::ios::binary);
    for(PxU32 mode=0;mode<8;++mode)
        if(!volumeCookedCase(physics,ctx,targets,targets,mode,table,false,true)) return false;
    if(targets.tellg()!=426560 || targets.peek()!=std::char_traits<char>::eof() || targets.bad()) return false;
    std::puts("Volume targets: 256 full and partial kinematic frames, unbind and rebind passed");
    std::puts("Volume sleep: 768 frames, resting and drifting bodies, sleep and wake cycles passed");
    std::puts("Volume public scenes: 768 frames, 925696 CUDA components, 6144 report values and scene lifetimes passed");
    std::puts("Volume initialization: 24 public Vulkan actors, 29408 CUDA initial components passed");
    std::puts("Volume streams: 24 device rollbacks, independent attachment lifetimes, 15360 rest words preserved");
    std::puts("Volume cooked: 768 direct and voxel frames, 925696 CUDA scene components passed");
    return true;
}
