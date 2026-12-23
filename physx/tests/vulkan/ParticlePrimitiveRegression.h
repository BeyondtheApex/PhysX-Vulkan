// SPDX-License-Identifier: Apache-2.0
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
    vk::Buffer shapes,state,status,output,boundary;
    using Prim=vk::ParticlePrimitives;
    explicit PrimitiveChecks(vk::ComputePass& queue):owner(queue),pass(queue.ctx) {}
    ~PrimitiveChecks()
    {
        for(auto* b:{&shapes,&state,&status,&output,&boundary}) b->destroy(owner.device);
    }
    bool bound()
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
        if(ok) std::puts("Primitive integration: sorted contacts, one-way advection, both overflows and retry passed");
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
        if(!boundary.create(owner.ctx,4ull*(cap+5),true) || !shapes.create(owner.ctx,64*13,true) || !state.create(owner.ctx,48*cap,true) ||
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
        return bound();
    }
};
