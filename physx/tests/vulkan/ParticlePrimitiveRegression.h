// SPDX-License-Identifier: Apache-2.0
#include "ParticleCoreCases.h"
struct PrimitiveChecks
{
    struct Sample
    {
        PxVec4 point,prediction,pose,rotation,scale,volume,contact;
        U flags[4];
    };
    static constexpr U size=2049,cap=16643;
    vk::ComputePass& owner;
    vk::ParticlePrimitives pass;
    vk::Buffer shapes,state,status,output,boundary,atlas;
    using Prim=vk::ParticlePrimitives;
    explicit PrimitiveChecks(vk::ComputePass& queue):owner(queue),pass(queue.ctx) {}
    ~PrimitiveChecks()
    {
        for(auto* b:{&shapes,&state,&status,&output,&boundary,&atlas}) b->destroy(owner.device);
    }
    static void tetra(U* mesh)
    {
        const U meta[]={4,4,6,12};
        const float a=1.f/std::sqrt(3.f);
        const PxVec4 features[]={{0,0,0,0},{1,0,0,0},{0,1,0,0},{0,0,1,0},
                                 {-1,0,0,0},{0,-1,0,0},{0,0,-1,0},{a,a,a,-a}};
        const U faces[]={0,3,1,0, 3,3,2,0, 6,3,3,0, 9,3,0,0};
        const U edges[]={1,2,0,1, 0,2,0,2, 0,1,0,3, 2,3,1,2, 1,3,1,3, 0,3,2,3};
        const U indices[]={0,3,2, 0,1,3, 0,2,1, 1,2,3};
        std::memset(mesh,0,24*16);
        std::memcpy(mesh,meta,sizeof(meta));
        std::memcpy(mesh+12,features,sizeof(features));
        std::memcpy(mesh+44,faces,sizeof(faces));
        std::memcpy(mesh+60,edges,sizeof(edges));
        std::memcpy(mesh+84,indices,sizeof(indices));
    }
    bool surfaces()
    {
        const PxVec4 identity(0,0,0,1);
        auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
        list[0]={PxVec4(0.f),identity,PxVec4(1,1,1,0),8,11,12,0};
        list[1]={PxVec4(3,0,0,0),identity,PxVec4(.25f,.25f,.25f,0),vk::ParticlePrimitive::coreBase+2,21,22,23};
        list[2]={PxVec4(-3,0,0,0),identity,PxVec4(1,1,1,0),5,31,32,0};
        auto* instances=reinterpret_cast<vk::ParticleHull*>(list+3);
        instances[0]={identity,2,0,33,0};
        instances[1]={identity,0,1,13,0};
        tetra(reinterpret_cast<U*>(instances+2));

        // Two BV32 children with four layers each. The closer layers are
        // deliberately encountered last. Offset 1 exercises rebased trees.
        auto* mesh=static_cast<U*>(boundary.mapped)+4;
        const U records=12+8*6;
        auto row=[&](U at,U a,U b,U c,U d){U v[]={a,b,c,d};std::memcpy(mesh+4*at,v,16);};
        row(0,3,24,8,12);
        row(1,4,2,0,0);
        row(2,8,1,0,1);
        row(3,10,1,0,2);
        for(U j=0;j<4;++j)
        {
            row(4+2*j,word(-.1f),word(-2.f),word(-2.f),j<2?2*(j+1):9+512*(j-2));
            row(5+2*j,word(0.f),word(2.f),word(2.f),0);
        }
        for(U k=0;k<8;++k)
        {
            const U x=word((float(k)-7.f)/128.f);
            row(12+3*k,x,word(-1.f),word(-1.f),0);
            row(13+3*k,x,word(1.f),word(-1.f),0);
            row(14+3*k,x,word(0.f),word(1.f),0);
            row(36+3*k,3*k,3*k+1,3*k+2,k);
            row(37+3*k,0,0,0,0);
            row(38+3*k,0,0,0,0);
        }
        constexpr U n=257,total=6*256;
        vk::ParticlePrimitiveBatch batch={shapes,3,output,total,1,24,true,&boundary,1,records+1};
        auto* pos=static_cast<PxVec4*>(state.mapped);
        auto* dst=static_cast<U*>(output.mapped);
        auto& error=*static_cast<U*>(status.mapped);
        auto submit=[&](bool diffuse,U fault=0,U prior=0){
            error=prior;
            for(U i=0;i<n;++i) pos[i]=pos[2*cap+i]=PxVec4(i==128?-.09375f:.03125f,0,0,1);
            if(!owner.begin() || !pass.record(owner.cmd,batch,state,status,cap,n,.125f,.0625f,true,true,diffuse) ||
               !owner.finish() || error!=fault) return false;
            if(fault) return std::memcmp(pos,pos+2*cap,n*16)==0;
            if(dst[1]!=total) return false;
            for(U i=0;i<n;++i)
            {
                U first=dst[4+i],end=dst[5+i];
                if(end>total || end-first!=(i==128?0u:6u)) return false;
                U seen=0;
                PxVec4 expected=pos[2*cap+i];
                for(U k=first;k<end;++k)
                {
                    const U* pair=dst+Prim::first(n)+8*k;
                    PxVec4 hit;
                    std::memcpy(&hit,pair,16);
                    if(!hit.isFinite() || hit.getXYZ()!=PxVec3(1,0,0) || pair[4]!=i ||
                       pair[5]!=11 || pair[6]!=12 || pair[7]!=13)
                    {
                        std::printf("Mesh particle %u hit %.9g %.9g %.9g %.9g IDs %u %u %u %u\n",
                            i,hit.x,hit.y,hit.z,hit.w,pair[4],pair[5],pair[6],pair[7]);
                        return false;
                    }
                    const float layer=128.f*(hit.w+.03125f);
                    if(layer<0.f || layer>5.f || float(U(layer))!=layer) return false;
                    seen|=1u<<U(layer);
                    if(diffuse) expected.x-=hit.w;
                }
                if(seen!=(i==128?0u:63u) || pos[i]!=expected) return false;
            }
            return true;
        };
        if(!submit(false) || !submit(true) || !submit(true,4,4)) return false;
        --batch.limit;
        if(!submit(true,Prim::overflow)) return false;
        ++batch.limit;
        auto reject=[&](U& value,U bad){
            const U saved=value;
            value=bad;
            const bool ok=submit(true,Prim::invalid);
            value=saved;
            return ok;
        };
        if(!reject(mesh[11],2) || !reject(mesh[19],0) || !reject(mesh[144],24) ||
           !reject(instances[1].offset,records+1) || !reject(batch.meshRecords,records) ||
           !reject(list[0].linkData,1) || !submit(true)) return false;
        std::puts("Particle meshes: BV32, six contacts, mixed packets, diffuse, overflow and retry passed");
        return true;
    }
    // Reuse the BV32 layers from surfaces(). Put the height field first
    // in the packet to distinguish instance order from contact order.
    bool mixedFields()
    {
        constexpr U live=257,instances=8,shapesCount=instances+2;
        constexpr U oneWay=0xfffffffeu,stationary=0xffffffffu;
        if(!atlas.create(owner.ctx,4*(19+125),true)) return false;
        auto* a=static_cast<U*>(atlas.mapped);
        std::fill_n(a,19,0u);
        a[1]=2;
        a[2]=a[3]=a[4]=word(-.3125f);
        a[5]=word(.125f);
        a[6]=a[7]=a[8]=5;
        a[10]=19;
        for(U i=0;i<125;++i) a[19+i]=word((float(i%5)-2)*.125f);
        auto* hf=static_cast<U*>(boundary.mapped)+4*61;
        hf[0]=0x48460001u; hf[1]=hf[2]=2; hf[3]=4;
        std::fill_n(hf+4,4,0u);
        const PxVec4 identity(0,0,0,1),unit(1,1,1,0);
        auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
        auto* inst=reinterpret_cast<vk::ParticleHull*>(list+shapesCount);
        list[0]={PxVec4(-.25f,0,-.25f,0),identity,unit,9,29,stationary,0};
        list[1]={PxVec4(0.f),identity,unit,8,28,stationary,1};
        inst[0]={identity,0,61,0,0};
        inst[1]={identity,1,1,0,0};
        for(U h=0;h<instances;++h)
        {
            list[h+2]={PxVec4(0.f),identity,unit,vk::ParticlePrimitive::sdfMesh,30+h,h==7?42:stationary,h};
            inst[h+2]={identity,2+h,0,0,0};
        }
        auto* pos=static_cast<PxVec4*>(state.mapped);
        auto* dst=static_cast<U*>(output.mapped);
        auto& error=*static_cast<U*>(status.mapped);
        vk::ParticlePrimitiveBatch batch={shapes,shapesCount,output,live*15,0,0,false,&boundary,2,63,&atlas,instances,1};
        auto submit=[&](bool diffuse,U fault=0,U prior=0){
            error=prior;
            for(U i=0;i<live;++i)
                pos[i]=pos[2*cap+i]=PxVec4(i==128?4.f:.03125f,.03125f,0,1);
            // The far particle only sees the translated fields if their
            // local x coordinate is close to zero.
            const U guard=U(Prim::words(live,batch.limit,instances));
            dst[guard]=0x7f88aa55u;
            if(!owner.begin() || !pass.record(owner.cmd,batch,state,status,cap,live,.125f,.0625f,true,true,diffuse) ||
               !owner.finish() || error!=fault || dst[guard]!=0x7f88aa55u) return false;
            if(fault) return std::memcmp(pos,pos+2*cap,live*16)==0;
            const U hits=diffuse?12u:15u;
            if(dst[1]!=hits*(live-1)) return false;
            for(U i=0;i<live;++i)
            {
                const U first=dst[4+i],end=dst[5+i];
                if(end>dst[1] || end-first!=(i==128?0u:hits)) return false;
                PxVec4 expected=pos[2*cap+i];
                for(U j=0;j<end-first;++j)
                {
                    const auto* pair=dst+Prim::first(live)+8*(first+j);
                    PxVec4 hit;
                    std::memcpy(&hit,pair,16);
                    const bool last=j==hits-1;
                    if(!hit.isFinite() || pair[4]!=i || pair[5]!=(j<6?28:last?29:30+j-6) ||
                       pair[6]!=(j==13?42:stationary) || pair[7]!=(!diffuse && j<12?oneWay:0) ||
                       (j>=6 && hit!=PxVec4(last?0.f:1.f,last?1.f:0.f,0,-.03125f))) return false;
                    if(diffuse) expected-=PxVec4(hit.getXYZ()*hit.w,0);
                }
                if(pos[i]!=expected) return false;
            }
            return true;
        };
        if(!submit(false) || !submit(true,Prim::overflow) || !submit(true,4,4)) return false;
        batch.limit=(live-1)*15-1;
        if(!submit(false,Prim::overflow)) return false;
        ++batch.limit;
        list[7].centerContact.x=list[8].centerContact.x=8.f;
        if(!submit(true)) return false;
        a[1]=0;
        if(!submit(true,Prim::invalid)) return false;
        a[1]=2;
        inst[3].offset=1;
        if(!submit(true,Prim::invalid)) return false;
        inst[3].offset=0;
        if(!submit(true)) return false;
        list[7].centerContact.x=list[8].centerContact.x=0.f;
        if(!submit(false)) return false;
        std::puts("Particle SDF: mixed BV32, static spill, dynamic, heightfield, diffuse and recovery passed");
        return true;
    }
    bool cores()
    {
        using namespace particleCoreFixture;
        static_assert(base==U(vk::ParticlePrimitive::coreBase),"Core tag encoding");
        auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
        auto* pos=static_cast<PxVec4*>(state.mapped);
        auto* dst=static_cast<U*>(output.mapped);
        auto& error=*static_cast<U*>(status.mapped);
        vk::ParticlePrimitiveBatch batch={shapes,n,output,n};
        batch.hasCores=true;
        auto submit=[&](bool diffuse,U fault=0){
            error=0;
            for(U i=0;i<n;++i)
                pos[i]=pos[2*cap+i]=PxVec4(list[i].centerContact.getXYZ()+cases[i].x,1.f);
            if(!owner.begin() || !pass.record(owner.cmd,batch,state,status,cap,n,.125f,.03125f,false,false,diffuse) ||
               !owner.finish() || error!=fault) return false;
            if(fault) return std::memcmp(pos,pos+2*cap,n*16)==0;
            if(dst[1]!=n) { std::printf("Core count %u expected %u\n",dst[1],n); return false; }
            for(U i=0;i<n;++i)
            {
                const U* pair=dst+Prim::first(n)+8*i;
                PxVec4 hit,target=cases[i].hit;
                std::memcpy(&hit,pair,16);
                target.w-=.03125f;
                PxVec4 expected=pos[2*cap+i];
                if(diffuse) expected-=PxVec4(target.getXYZ()*target.w,0);
                if(dst[4+i]!=i || dst[5+i]!=i+1 || pair[4]!=i || pair[5]!=100+i || pair[6]!=200+i || pair[7]!=300+i ||
                   !hit.isFinite() || !pos[i].isFinite() || (hit-target).magnitude()>2.e-6f ||
                   (pos[i]-expected).magnitude()>2.e-6f)
                {
                    std::printf("Core %u got %.9g %.9g %.9g %.9g\n",i,hit.x,hit.y,hit.z,hit.w);
                    return false;
                }
            }
            return true;
        };
        for(U i=0;i<n;++i)
            list[i]={PxVec4(3.f*i,0,0,0),PxVec4(0,0,0,1),PxVec4(cases[i].size,0),cases[i].kind,100+i,200+i,300+i};
        if(!submit(false) || !submit(true)) return false;
        batch.hasCores=false;
        if(!submit(true,Prim::invalid)) return false;
        batch.hasCores=true;
        list[0].geometry=base+6;
        if(!submit(true,Prim::invalid)) return false;
        list[0].geometry=base;
        list[4].dimensionsRest.y=-.25f;
        if(!submit(true,Prim::invalid)) return false;
        list[4].dimensionsRest.y=.25f;
        if(!submit(true)) return false;
        std::puts("Particle cores: penetration, lower dimensions, mixed tags, diffuse and recovery passed");
        return true;
    }
    bool hulls()
    {
        using Batch=vk::ParticlePrimitiveBatch;
        const PxVec4 identity(0,0,0,1);
        auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
        list[0]={PxVec4(0.f),identity,PxVec4(1,1,1,0),5,11,12,0};
        list[1]={PxVec4(-3,0,0,0),identity,PxVec4(.25f,0,0,0),0,21,22,23};
        list[2]={PxVec4(3,0,0,0),identity,PxVec4(2,1,1,0),5,31,32,1};
        auto* instance=reinterpret_cast<vk::ParticleHull*>(list+3);
        instance[0]={identity,0,0,13,0};
        instance[1]={identity,2,0,33,0};
        // Both instances share one tetrahedron. Only the second stretches X.
        auto* mesh=reinterpret_cast<U*>(instance+2);
        tetra(mesh);
        constexpr U n=7,guard=0x718954af;
        const PxVec4 points[n]={{.015625f,.25f,.25f,1},{-.03f,-.04f,.2f,2},{-.015f,-.02f,-.06f,3},
                                {4.0625f,.25f,.25f,4},{-2.6875f,0,0,5},{-.09f,-.09f,.25f,6},{-.3f,.25f,.25f,7}};
        const PxVec4 expected[]={{-1,0,0,-.015625f},{-.6f,-.8f,0,.05f},{-3.f/13,-4.f/13,-12.f/13,.065f},
                                 {1.f/3,2.f/3,2.f/3,1.f/48},{1,0,0,.0625f},{-1,0,0,.3f}};
        const U tag[]={11,11,11,31,21,11};
        auto* pos=static_cast<PxVec4*>(state.mapped);
        auto* dst=static_cast<U*>(output.mapped);
        auto& error=*static_cast<U*>(status.mapped);
        auto& sentinel=static_cast<U*>(shapes.mapped)[Batch::shapeBytes(3,2,24)/4];
        Batch batch={shapes,3,output,n,2,24};
        auto submit=[&](bool diffuse,bool spec,U fault=0,U prior=0){
            error=prior;
            sentinel=guard;
            std::fill_n(dst,Prim::words(n,n)+1,guard);
            std::copy_n(points,n,pos);
            std::copy_n(points,n,pos+2*cap);
            pos[n-1].x=-.05f;
            const auto last=pos[n-1];
            if(!owner.begin() || !pass.record(owner.cmd,batch,state,status,cap,n,.125f,.0625f,spec,true,diffuse) ||
               !owner.finish() || error!=fault || sentinel!=guard || dst[Prim::words(n,n)]!=guard ||
               std::memcmp(pos+2*cap,points,sizeof(points))) return false;
            if(fault) return !std::memcmp(pos,points,16*(n-1)) && pos[n-1]==last;
            if(dst[1]!=(spec?6u:5u)) return false;
            U row=0;
            for(U i=0;i<n;++i)
            {
                if(dst[4+i]!=row) return false;
                PxVec4 result=i==n-1?last:points[i];
                if(i<5 || (i==6 && spec))
                {
                    const U* pair=dst+Prim::first(n)+8*row;
                    PxVec4 actual,target=expected[row];
                    target.w-=.0625f;
                    std::memcpy(&actual,pair,16);
                    if(pair[4]!=i || pair[5]!=tag[row] || pair[6]!=tag[row]+1 || pair[7]!=tag[row]+2 ||
                       !actual.isFinite() || (actual-target).magnitude()>2.e-6f) return false;
                    if(diffuse) result-=PxVec4(target.getXYZ()*target.w,0);
                    ++row;
                }
                if(!pos[i].isFinite() || (result-pos[i]).magnitude()>2.e-6f || dst[5+i]!=row) return false;
            }
            return true;
        };
        if(!submit(false,false) || !submit(false,true) || !submit(true,true)) return false;
        auto reject=[&](U& value,U bad){
            const U saved=value;
            value=bad;
            const bool ok=submit(true,true,Prim::invalid);
            value=saved;
            return ok;
        };
        if(!reject(instance[0].offset,1) || !reject(instance[1].shapeIndex,0) ||
           !reject(list[0].linkData,2) || !reject(mesh[0],65) || !reject(mesh[63],4) ||
           !reject(batch.topology,23) || !reject(mesh[12],word(NAN))) return false;
        instance[0].scaleRotation.x=NAN;
        if(!submit(true,true,Prim::invalid) || !submit(true,true,4,4)) return false;
        instance[0].scaleRotation=identity;
        batch.limit=5;
        if(!submit(true,true,Prim::overflow)) return false;
        batch.limit=n;
        if(!submit(true,true)) return false;
        // Keep both hulls while switching the sphere to a box core.
        list[1].geometry=vk::ParticlePrimitive::coreBase+2;
        list[1].dimensionsRest=PxVec4(.25f,.25f,.25f,0);
        batch.hasCores=true;
        if(!submit(false,true) || !submit(true,true)) return false;
        std::puts("Particle hulls: shared topology, mixed shapes, CCD, diffuse, rejection and retry passed");
        return true;
    }
    bool bound(bool convex)
    {
        vk::ParticleBindings bindings(owner.ctx);
        auto* user=PxCreateVulkanParticleAndDiffuseBuffer(PxGetPhysics(),1,8,owner.ctx);
        if(!user) return false;
        auto runFrames=[&]() {
            Case c(1,0);
            vk::ParticleStep step={};
            vk::ParticleParameters params;
            vk::ParticleCalibration calibration;
            step.grid={1,groups,materials,stride,0,0,0,0,0,0,0,0,0};
            c.meta[2]=0;
            step.groups=c.meta.data()+2;
            step.materials=step.groups+groups;
            params.x=params.y=params.z=8;
            params.potentials=true;
            params.boundaryScale=1.f;
            params.shapeContactDistance=.125f;
            step.shapeRestOffset=.0625f;
            if(!calibration.configure(step,params,.125f,4,1,true,false)) return false;
            PxDiffuseParticleParams spray;
            spray.lifetime=8;
            spray.airDrag=0;
            spray.threshold=0;
            spray.kineticEnergyWeight=1;
            spray.pressureWeight=spray.divergenceWeight=0;
            user->setDiffuseParticleParams(spray);
            user->setNbActiveParticles(1);
            user->raiseFlags(PxParticleBufferFlag::eALL);
            if(!bindings.add(*user)) return false;
            auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
            list[0]={PxVec4(1.f,0.f,0.f,0.f),PxVec4(0,0,0,1),PxVec4(0.f),1,11,22,0};
            vk::ParticlePrimitiveBatch main={shapes,1,output,1},mist={shapes,1,state,1};
            if(convex)
            {
                // The local x=0 face maps to the wall at world x=1. Both
                // particle banks use the same transformed scratch region.
                list[0]={PxVec4(1,-2,2,0),PxVec4(0,1,0,0),PxVec4(8,8,8,0),5,11,22,0};
                auto* instance=reinterpret_cast<vk::ParticleHull*>(list+1);
                *instance={PxVec4(0,0,0,1),0,0,0,0};
                tetra(reinterpret_cast<U*>(instance+1));
                main.hullCount=mist.hullCount=1;
                main.topology=mist.topology=24;
            }
            step.primitives=&main;
            step.diffusePrimitives=&mist;
            vk::Buffer host;
            if(!host.create(owner.ctx,64,true)) return false;
            auto frames=[&]() {
                auto* values=static_cast<PxVec4*>(host.mapped);
                auto v=user->getVulkanViews();
                PxVec4 baseline[4];
                for(U i=0;i<4;++i)
                {
                    if(!owner.begin()) return false;
                    auto cmd=owner.cmd;
                    if(!i)
                    {
                        const U phase=0x400000u;
                        const PxVec4 pos(0.f,0.f,0.f,1.f),vel(2.f,0.f,0.f,0.f);
                        vkCmdUpdateBuffer(cmd,v.positionInvMass,0,16,&pos);
                        vkCmdUpdateBuffer(cmd,v.velocity,0,16,&vel);
                        vkCmdUpdateBuffer(cmd,v.phase,0,4,&phase);
                    }
                    else
                    {
                        spray.threshold=1.e6f;
                        user->setDiffuseParticleParams(spray);
                    }
                    main.limit=i==1?0:1;
                    mist.limit=i==2?0:1;
                    if(!bindings.recordMain(cmd,step)) return false;
                    vk::particleEventBarrier(cmd);
                    const VkBuffer src[]={v.positionInvMass,v.velocity,v.diffusePositionLife,v.diffuseVelocity};
                    for(U j=0;j<4;++j)
                    {
                        VkBufferCopy copy={0,16ull*j,16};
                        vkCmdCopyBuffer(cmd,src[j],host.handle,1,&copy);
                    }
                    vk::particleEventBarrier(cmd);
                    U fault=0;
                    bool ok=bindings.complete(owner.finish(),fault);
                    const bool fail=i==1 || i==2;
                    if(ok==fail || fault!=(fail?U(Prim::overflow):0u) || user->getNbActiveDiffuseParticles()!=1)
                    {
                        std::printf("Primitive frame %u ok=%u status=%x count=%u\n",i,U(ok),fault,user->getNbActiveDiffuseParticles());
                        return false;
                    }
                    if(!i) std::memcpy(baseline,values,64);
                    if(fail && std::memcmp(baseline,values,64)) return false;
                }
                auto* pairs=static_cast<U*>(output.mapped);
                auto* diffuse=static_cast<U*>(state.mapped);
                // The one-way kernel adds -(oldX - planeX - rest) before
                // reconstructing velocity. Air drag and gravity are zero.
                if(pairs[1]!=1 || diffuse[1]!=1 || values[0].x!=.5f ||
                   std::fabs(values[2].x-1.3125f)>1.e-6f || values[2].w!=baseline[2].w-.125f)
                {
                    std::printf("Primitive frame totals %u %u, x %.8g %.8g life %.8g -> %.8g\n",
                                pairs[1],diffuse[1],values[0].x,values[2].x,baseline[2].w,values[2].w);
                    return false;
                }
                return true;
            };
            const bool passed=frames();
            host.destroy(owner.device);
            return passed;
        };
        bool ok=runFrames();
        user->release();
        if(ok && convex) std::puts("Hull integration: shared primary and diffuse packet, both overflows and retry passed");
        else if(ok) std::puts("Primitive integration: sorted contacts, one-way advection, both overflows and retry passed");
        return ok;
    }
    bool run(const char* reference)
    {
        static_assert(sizeof(Sample)==128,"CUDA record");
        std::string path=reference;
        path.resize(path.find_last_of("/\\")+1);
        std::ifstream input(path+"particle-primitives.ref",std::ios::binary);
        std::vector<Sample> data(32*size);
        constexpr char versionTag[]="PhysX-4f5f4773/Primitives/2";
        char header[sizeof(versionTag)]={};
        std::vector<PxVec4> positions(4*size);
        std::vector<float> density(4*size);
        if(!input.read(header,sizeof(header)) || std::memcmp(header,versionTag,sizeof(header)) ||
           !input.read(reinterpret_cast<char*>(data.data()),sizeof(Sample)*data.size()) ||
           !input.read(reinterpret_cast<char*>(positions.data()),sizeof(PxVec4)*positions.size()) ||
           !input.read(reinterpret_cast<char*>(density.data()),4*density.size()) || input.peek()!=EOF)
        {
            std::puts("Missing or invalid particle-primitives.ref");
            return false;
        }
        if(!boundary.create(owner.ctx,4ull*(cap+5),true) || !shapes.create(owner.ctx,vk::ParticlePrimitiveBatch::shapeBytes(3,2,24)+4,true) || !state.create(owner.ctx,48*cap,true) ||
           !status.create(owner.ctx,4,true) || !output.create(owner.ctx,4*(Prim::words(cap,4*cap)+1),true))
            return false;
        auto* list=static_cast<vk::ParticlePrimitive*>(shapes.mapped);
        auto* particles=static_cast<PxVec4*>(state.mapped);
        auto* dst=static_cast<U*>(output.mapped);
        auto& error=*static_cast<U*>(status.mapped);
        constexpr U guard=0xabcda512;
        auto* rho=static_cast<float*>(boundary.mapped);
        vk::ParticlePrimitiveBoundary config={boundary,3,.078125f,4.f,.71875f,1.25f};
        auto submit=[&](U live,U count,U limit,U mode,U expect=0,U prior=0,bool withDensity=false){
            error=prior;
            auto words=Prim::words(live,limit);
            std::fill_n(dst,words+1,guard);
            vk::ParticlePrimitiveBatch batch={shapes,count,output,limit};
            if(!owner.begin()) return false;
            auto record=[&](){
                return pass.record(owner.cmd,batch,state,status,cap,live,.09375f,.03125f,
                                   (mode&1)!=0,(mode&4)!=0,(mode&2)!=0,withDensity?&config:nullptr);
            };
            batch.contacts.size=4*words-4;
            if(record()) return false;
            batch.contacts=output;
            if(!record()) return false;
            vk::particleEventBarrier(owner.cmd);
            if(!owner.finish() || error!=expect || dst[words]!=guard)
            {
                std::printf("Primitive dispatch live=%u mode=%u expected %x got %x guard %x\n",live,mode,expect,error,dst[words]);
                return false;
            }
            return true;
        };
        U densityCount=0,capped=0,untouched=0,accumulated=0;
        U total=0,hits=0,different[4]={},bad=0,changed=0;
        float maxError[4]={},maxCorrection=0;
        const U types[]={1,0,2,3};
        for(U mode=0;mode<8;++mode) for(U rotated=0;rotated<2;++rotated)
        {
            std::vector<U> indices;
            auto sample=[&](U k,U i)->const Sample& {return data[(8*k+mode)*size+i];};
            for(U i=0;i<size;++i)
            {
                const auto& a=sample(0,i);
                if((a.rotation.w!=1.f)!=bool(rotated)) continue;
                particles[indices.size()]=a.prediction;
                particles[2*cap+indices.size()]=a.point;
                indices.push_back(i);
            }
            for(U k=0;k<4;++k)
            {
                const auto& a=sample(k,indices[0]);
                list[k]={PxVec4(a.pose.getXYZ(),.03125f),a.rotation,PxVec4(a.scale.getXYZ(),.03125f),
                         types[k],29+11*k,k==0?PX_MAX_U32:51-7*k,k>=2?2*(27*k)+1:0};
            }
            U live=U(indices.size());
            particles[live]=PxVec4(17.f);
            std::fill_n(rho,live+4,-99.f);
            for(U i=0;i<live;++i) rho[3+i]=float(indices[i]%11)*.03125f;
            if(!submit(live,4,4*live,mode,0,0,(mode&2)==0) || rho[2]!=-99.f || rho[live+3]!=-99.f || particles[live]!=PxVec4(17.f)) return false;
            U cursor=0;
            for(U i=0;i<live;++i)
            {
                if(dst[4+i]!=cursor) return false;
                const float initial=float(indices[i]%11)*.03125f;
                if(!(mode&2))
                {
                    const float expected=density[((mode&1)+2*(mode>>2))*size+indices[i]];
                    if(word(rho[3+i])!=word(expected))
                    {
                        if(bad++<8) std::printf("Rigid density mode=%u sample=%u %.9g vs %.9g\n",mode,indices[i],rho[3+i],expected);
                    }
                    ++densityCount;
                    if(dst[4+i]==dst[5+i]) ++untouched;
                    else if(expected==1.25f) ++capped;
                    else if(initial>0.f && expected>initial) ++accumulated;
                }
                else if(initial!=rho[3+i]) return false;
                const auto& primary=sample(0,indices[i]);
                const PxVec4 corrected=(mode&2)?positions[((mode&1)+2*(mode>>2))*size+indices[i]]:primary.prediction;
                for(U k=0;k<4;++k)
                {
                    const auto& a=sample(k,indices[i]);
                    if(a.flags[0]!=types[k] || a.flags[1]!=(mode&1) || a.flags[2]!=((mode>>1)&1) ||
                       a.flags[3]!=mode>>2 || a.point!=primary.point || a.prediction!=primary.prediction ||
                       a.pose.getXYZ()!=list[k].centerContact.getXYZ() || a.rotation!=list[k].rotation ||
                       a.scale.getXYZ()!=list[k].dimensionsRest.getXYZ()) return false;
                    ++total;
                    if(a.scale.w==0.f) continue;
                    if(a.scale.w!=1.f) return false;
                    const U* pair=dst+Prim::first(live)+8*cursor++;
                    if(pair[4]!=i || pair[5]!=29+11*k || pair[6]!=list[k].node || pair[7]!=list[k].linkData)
                    {
                        std::printf("Primitive membership mode=%u i=%u shape=%u got %u,%u\n",mode,i,k,pair[4],pair[7]);
                        return false;
                    }
                    for(U c=0;c<4;++c)
                    {
                        float actual;
                        std::memcpy(&actual,pair+c,4);
                        const float expected=a.contact[c];
                        const float e=std::fabs(actual-expected);
                        if(pair[c]!=word(expected)) ++different[k];
                        maxError[k]=std::max(maxError[k],e);
                        if(!std::isfinite(e) || e>8*FLT_EPSILON*std::max(1.f,std::fabs(expected)))
                        {
                            if(bad++<8) std::printf("Primitive %u mode=%u sample=%u channel=%u %.9g vs %.9g\n",
                                                   k,mode,indices[i],c,actual,expected);
                        }
                    }
                }
                if(particles[i].w!=corrected.w || particles[2*cap+i]!=primary.point ||
                   dst[5+i]!=cursor || !particles[i].isFinite()) return false;
                if(std::memcmp(&corrected,&particles[i],16)) ++changed;
                maxCorrection=std::max(maxCorrection,(corrected-particles[i]).getXYZ().abs().maxElement());
            }
            if(cursor!=dst[1]) return false;
            hits+=cursor;
        }
        std::printf("Primitive raw plane/sphere/capsule/box: %u/%u/%u/%u, max %.8g %.8g %.8g %.8g, correction %.8g, bad %u\n",
            different[0],different[1],different[2],different[3],maxError[0],maxError[1],maxError[2],maxError[3],maxCorrection,bad);
        for(U k=0;k<13;++k)
            list[k]={PxVec4(0.f),PxVec4(0,0,0,1),PxVec4(0.f),1,k,0,0};
        std::fill_n(particles,3*cap,PxVec4(0,0,0,1));
        if(!submit(0,1,0,0) || dst[1] || dst[4] ||
           !submit(cap,4,4*cap-1,0,Prim::overflow) ||
           !submit(1,13,13,2,Prim::overflow) || particles[0].x!=0.f ||
           !submit(1,13,13,0) || dst[1]!=13 ||
           !submit(1,12,12,2) || dst[1]!=12 || particles[0].x!=.375f) return false;
        rho[3]=NAN;
        if(!submit(1,1,1,0,Prim::invalid,0,true)) return false;
        rho[3]=0.f;
        if(!submit(1,1,1,0,0,0,true) || !(rho[3]>0.f)) return false;
        list[0].geometry=5;
        if(!submit(1,1,1,0,Prim::invalid) || !submit(1,1,1,0,4,4)) return false;
        list[0].geometry=1;
        list[0].rotation.x=NAN;
        if(!submit(1,1,1,0,Prim::invalid)) return false;
        list[0].rotation.x=0;
        if(!submit(cap,4,4*cap,0) || dst[1]!=4*cap) return false;
        for(U i=0;i<=cap;++i) if(dst[4+i]!=4*i) return false;
        std::printf("Primitive position records: %u changed, 8196 CUDA diffuse positions\n",changed);
        std::printf("Particle rigid density: %u CUDA rows, %u untouched, %u capped, %u with prior contribution\n",
                    densityCount,untouched,capped,accumulated);
        if(densityCount!=8196 || untouched!=2429 || capped!=2301 || accumulated!=3161) return false;
        if(total!=65568 || hits!=21378 || bad || changed ||
           different[0] || different[1] || different[2] || different[3]) return false;
        std::printf("Particle primitives: %u CUDA queries, %u contacts, 131 tiles, overflow, invalid shapes and recovery passed\n",total,hits);
        return cores() && surfaces() && mixedFields() && hulls() && bound(false) && bound(true);
    }
};
