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
    // Release the cooked mesh before refreshing from the detached shape.
    owner.mesh->release();
    owner.mesh=nullptr;
    const bool refreshed=baked.refresh(*table.scenes[0],ctx,*shape);
    shape->release();
    if(!refreshed || baked.refresh(&invalid,1) || baked.refresh(nullptr,0)) return false;
    VolumeChecks check(ctx);
    check.time={0,-9.8125f,0,1.f/128.f,tgs?2.f*std::sqrt(.125f):1.f,.4f,tgs?8u:0u,false};
    auto& pass=check.pass;
    auto& input=check.input;
    auto& state=check.state;
    auto& next=check.next;
    auto& work=check.work;
    if(!input.create(ctx,schedule.inputBytes(l),true) || !state.create(ctx,schedule.stateBytes(l),true) ||
       !next.create(ctx,state.size,true) || !work.create(ctx,schedule.workBytes(l),true)) return false;
    std::memset(state.mapped,0,size_t(state.size));
    vk::VolumeLayout::Body header={0,0,0,0,0,.05f,PX_MAX_F32,0,.1f,.05f,10,0};
    if(baked.write(input.mapped,input.size-1,header)) return false;
    header.flags=vk::VolumeLayout::Targets;
    if(baked.write(input.mapped,input.size,header)) return false;
    header.flags=0;
    if(!baked.write(input.mapped,input.size,header)) return false;
    std::vector<float> truth(8*(n+m));
    if(!stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4)) return false;
    auto* x=static_cast<float*>(state.mapped);
    std::memcpy(x,truth.data(),16*(2*n+m));
    x[4*(2*n+m)]=.4f;
    float peak[3]={};
    PxU32 diff[3]={};
    for(PxU32 f=1;f<=32;++f)
    {
        if(!pass.init() || !pass.begin() || !pass.prepare(pass.cmd,l,check.time,input,state,next,work,&schedule)) return false;
        for(PxU32 j=0;j<9;++j)
            if((tgs && j<8 && !pass.step()) || !pass.solveElastic(j==8)) return false;
        if(!pass.finalize() || !pass.commit() || !pass.finish()) return false;
        PxU32 error=static_cast<PxU32*>(work.mapped)[0];
        if(error){ std::printf("Error %u\n",error);return false; }
        if(!stream.read(reinterpret_cast<char*>(truth.data()),truth.size()*4)) return false;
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
    std::puts("Volume cooked: 768 direct and voxel frames, 925696 CUDA scene components passed");
    return true;
}
