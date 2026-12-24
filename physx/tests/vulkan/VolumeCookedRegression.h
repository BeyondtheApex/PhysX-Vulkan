// SPDX-License-Identifier: Apache-2.0
static bool volumeCookedCase(PxPhysics& sdk,vk::Context& ctx,std::istream& stream,PxU32 mode,
                             const VolumeSceneMaterials& table)
{
    PxU32 info[6];
    if(!stream.read(reinterpret_cast<char*>(info),24) || info[0]!=mode || info[5]!=32) return false;
    const bool six=mode>=8,duplicate=mode>=16;
    const bool fine=(mode&1)!=0,vox=six || fine,tgs=(mode&2)!=0;
    if(info[2]!=5 || info[4]!=4 || info[1]!=(six && fine?316u:vox?84u:5u) || info[3]!=(six?((fine?972u:192u)+(duplicate?12u:0u)):vox?160u:4u)) return false;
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
    auto* asset=six?cookSix(params,surface,insert,fine?8:4,duplicate):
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
    if(!attached) return false;
    owner.mesh->release();
    owner.mesh=nullptr;
    ExtVolume::allocateAndInitializeHostMirror(*body.actor,nullptr,body.pos,body.vel,body.col,body.rest);
    if(!body.pos || !body.vel || !body.col || !body.rest) return false;
    ExtVolume::transform(*body.actor,PxTransform(PxVec3(0,2,0)),1.f,body.pos,body.vel,body.col,body.rest);
    ExtVolume::updateMass(*body.actor,100.f,50.f,body.pos);
    if(mode&4)
        for(PxU32 i=0;i<n;++i) body.vel[i].x=(body.pos[i].y-2.f)*.75f;
    ExtVolume::copyToDevice(*body.actor,PxDeformableVolumeDataFlag::eALL,body.pos,body.vel,body.col,body.rest);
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
            std::printf("Volume initialization mode %u word %u got %.9g expected %.9g\\n",mode,j,x[j],truth[j]);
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
    std::printf("Volume cooked mode %u max x/v/c %.9g %.9g %.9g, outside %u %u %u\n",mode,peak[0],peak[1],peak[2],diff[0],diff[1],diff[2]);
    return !(diff[0] || diff[1] || diff[2]);
}
static bool volumeCooked(PxPhysics& physics,vk::Context& ctx,const std::string& path)
{
    VolumeSceneMaterials table;
    if(!table.run(physics,ctx)) return false;
    const std::string directory=path.substr(0,path.find_last_of("/\\")+1);
    std::ifstream stream(directory+"volume-v2.ref",std::ios::binary);
    for(PxU32 mode=0;mode<24;++mode)
        if(!volumeCookedCase(physics,ctx,stream,mode,table)) return false;
    if(stream.tellg()!=3882432 || stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::puts("Volume initialization: 24 public Vulkan actors, 29408 CUDA initial components passed");
    std::puts("Volume streams: 24 device rollbacks, independent attachment lifetimes, 15360 rest words preserved");
    std::puts("Volume cooked: 768 direct and voxel frames, 925696 CUDA scene components passed");
    return true;
}
