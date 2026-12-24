// SPDX-License-Identifier: Apache-2.0
static bool volumeCookedCase(PxPhysics& sdk,vk::Context& ctx,std::istream& stream,PxU32 mode)
{
    PxU32 info[6];
    if(!stream.read(reinterpret_cast<char*>(info),24) || info[0]!=mode || info[5]!=32) return false;
    const bool vox=(mode&1)!=0,tgs=(mode&2)!=0;
    if(info[2]!=5 || info[4]!=4 || info[1]!=(vox?84u:5u) || info[3]!=(vox?160u:4u)) return false;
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
    auto* asset=vox?ExtVolume::createDeformableVolumeMesh(params,surface,4,insert):
                    ExtVolume::createDeformableVolumeMeshNoVoxels(params,surface,insert);
    if(!asset) return false;

    struct Owner { PxDeformableVolumeMesh* mesh; ~Owner(){ mesh->release(); } } owner{asset};
    auto* aux=static_cast<Gu::DeformableVolumeAuxData*>(asset->getDeformableVolumeAuxData());
    auto* sim=asset->getSimulationMesh();
    PxU32 n=sim->getNbVertices(),t=sim->getNbTetrahedrons();

    const PxU32 m=asset->getCollisionMesh()->getNbVertices();
    if(n!=info[1] || m!=info[2] || t!=info[3] || aux->mNumTetsPerElement!=(vox?5u:1u) ||
       aux->mGMNbPartitions!=8) return false;
    VolumeChecks check(ctx);
    auto& l=check.l;
    l={1,n,t,m,0};
    check.time={0,-9.8125f,0,1.f/128.f,tgs?2.f*std::sqrt(.125f):1.f,.4f,tgs?8u:0u,false};
    vk::VolumeSchedule schedule={};
    schedule.arity=aux->mNumTetsPerElement;
    if(!vox) schedule.copies=aux->mGMAccumulatedCopiesCP[n-1];
    std::memcpy(schedule.ends,aux->mGMAccumulatedPartitionsCP,sizeof(schedule.ends));
    auto& pass=check.pass;
    auto& input=check.input;
    auto& state=check.state;
    auto& next=check.next;
    auto& work=check.work;
    if(!input.create(ctx,schedule.inputBytes(l),true) || !state.create(ctx,schedule.stateBytes(l),true) ||
       !next.create(ctx,state.size,true) || !work.create(ctx,schedule.workBytes(l),true)) return false;
    std::memset(input.mapped,0,size_t(input.size));
    std::memset(state.mapped,0,size_t(state.size));
    auto* data=static_cast<PxU32*>(input.mapped);
    vk::VolumeLayout::Body header={n,t,m,0,0,.05f,PX_MAX_F32,1,.1f,.05f,10,0};
    std::memcpy(data,&header,sizeof(header));
    const auto* raw=sim->getTetrahedrons();
    PxU32* tet=data+12+4*n;
    for(PxU32 j=0;j<4*t;++j)
        tet[j]=sim->getTetrahedronMeshFlags()&PxTetrahedronMeshFlag::e16_BIT_INDICES?
            static_cast<const PxU16*>(raw)[j]:static_cast<const PxU32*>(raw)[j];
    PxU32* map=tet+4*t;
    for(PxU32 i=0;i<m;++i) map[4*i]=aux->mVertsRemapInGridModel[i];
    std::memcpy(map+4*m,aux->mVertsBarycentricInGridModel,16*m);
    PxU32* seed=data+l.inputBytes()/4;
    seed[3]=0x3f800000;
    if(vox)
    {
        const PxU32 cells=t/schedule.arity;
        for(PxU32 i=0;i<cells;++i)
        {
            auto* item=seed+4+(16+12*schedule.arity)*i;
            const PxU32 id=aux->mGridModelOrderedTetrahedrons[i];
            if(id>t-schedule.arity) return false;
            item[0]=id;
            item[1]=aux->mGMPullIndices[4*i]>>31;
            std::memcpy(item+4,aux->mGMPullIndices+4*i,16);
            std::memcpy(item+8,aux->mGMPullIndices+4*(i+cells),16);
            item[4]&=0x7fffffffu;
            const float mat[]={200000,.3f,0,0};
            std::memcpy(item+12,mat,16);
            for(PxU32 h=0;h<schedule.arity;++h)
                for(PxU32 k=0;k<3;++k) std::memcpy(item+16+12*h+4*k,&aux->mGridModelTetraRestPoses[id+h][k],12);
        }
    }
    else for(PxU32 i=0;i<t;++i)
    {
        PxU32* item=seed+4+24*i;
        PxU32 id=aux->mGridModelOrderedTetrahedrons[i];
        if(id>=t) return false;
        item[0]=id;
        for(PxU32 k=0;k<4;++k)
        {
            PxU32 pull=aux->mGMPullIndices[4*i+k]&0x7fffffffu;
            if(pull==0x7fffffffu) item[1]|=1u<<k;
            else if(pull!=tet[id*4+k]) return false;
        }
        std::memcpy(item+4,aux->mGMRemapOutputCP+4*i,16);
        for(PxU32 k=0;k<3;++k) std::memcpy(item+8+4*k,&aux->mGridModelTetraRestPoses[id][k],12);
        const float mat[]={200000,.3f,0,0};
        std::memcpy(item+20,mat,16);
    }
    if(!vox) std::memcpy(seed+4+24*t,aux->mGMAccumulatedCopiesCP,4*n);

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
    std::ifstream stream(path.substr(0,path.find_last_of("/\\")+1)+"volume-v1.ref",std::ios::binary);
    bool ok=true;
    for(PxU32 mode=0;mode<8;++mode)
        if(!volumeCookedCase(physics,ctx,stream,mode)) ok=false;
    if(!ok) return false;
    if(stream.tellg()!=418368 || stream.peek()!=std::char_traits<char>::eof() || stream.bad()) return false;
    std::puts("Volume cooked: 256 direct and voxel frames, 96256 CUDA scene components passed");
    return true;
}
