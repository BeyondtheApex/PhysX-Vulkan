// SPDX-License-Identifier: Apache-2.0
struct ConstraintChecks
{
    using Batch=vk::ParticleConstraintBatch;
    using Pass=vk::ParticleConstraints;
    using Prim=vk::ParticlePrimitives;
    static constexpr U n=11340,bodies=17,slots=18;
    struct Sample { PxVec4 frame[4],point,contact,out[5]; PxU64 node,id; };
    vk::ComputePass& owner;
    Pass pass;
    vk::Buffer ordered,meta,state,work,fluid,contacts,table,rows;
    explicit ConstraintChecks(vk::ComputePass& queue):owner(queue),pass(queue.ctx) {}
    ~ConstraintChecks()
    {
        for(auto* b:{&ordered,&meta,&state,&work,&fluid,&contacts,&table,&rows}) b->destroy(owner.device);
    }
    // Reuse the boundary fixture to time dense contacts on device-local
    // buffers. Hold input positions and body velocities fixed. Exclude
    // preparation, transfer, pipeline creation and queue submission.
    bool measure(const vk::ParticleGrid& grid,const vk::ParticleIteration& it)
    {
        U count=0;
        vkGetPhysicalDeviceQueueFamilyProperties(owner.ctx.physical,&count,nullptr);
        if(owner.ctx.family>=count) return false;
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(owner.ctx.physical,&count,families.data());
        const U bits=families[owner.ctx.family].timestampValidBits;
        if(!bits) return true;
        static constexpr U repeats=8,windows=9;
        VkQueryPoolCreateInfo info={};
        info.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        info.queryType=VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount=windows+1;
        VkQueryPool pool=VK_NULL_HANDLE;
        if(vkCreateQueryPool(owner.device,&info,nullptr,&pool)!=VK_SUCCESS) return false;
        vk::Buffer local[8];
        auto record=[&]() {
            auto cmd=owner.cmd;
            if(!owner.begin()) return false;
            const vk::Buffer* source[]={&ordered,&meta,&state,&work,&fluid,&contacts,&table,&rows};
            for(U i=0;i<8;++i)
            {
                if(!local[i].create(owner.ctx,source[i]->size,false)) return false;
                VkBufferCopy region={0,0,source[i]->size};
                if(i>=2 && i<=4) vkCmdFillBuffer(cmd,local[i].handle,0,region.size,0);
                else if(i!=7) vkCmdCopyBuffer(cmd,source[i]->handle,local[i].handle,1,&region);
            }
            vk::ParticlePrimitiveBatch stream={{},0,local[5],n};
            Batch batch={local[6],local[7],bodies,slots,0};
            if(!pass.prepare(cmd,stream,batch,grid,n,it,.125f,local[0],local[1],local[2],local[3],local[4]))
                return false;
            vkCmdResetQueryPool(cmd,pool,0,windows+1);
            pass.iterate(cmd,false);
            for(U i=0;i<=windows;++i)
            {
                vkCmdWriteTimestamp(cmd,VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,pool,i);
                if(i!=windows)
                    for(U j=0;j<repeats;++j) pass.iterate(cmd,false);
            }
            const VkBufferCopy check={0,0,16};
            vkCmdCopyBuffer(cmd,local[7].handle,rows.handle,1,&check);
            if(!owner.finish()) return false;
            const auto* header=static_cast<U*>(rows.mapped);
            if(header[0] || header[1] || header[2]!=n) return false;
            PxU64 times[windows+1];
            if(vkGetQueryPoolResults(owner.device,pool,0,windows+1,sizeof(times),times,sizeof(PxU64),
               VK_QUERY_RESULT_64_BIT|VK_QUERY_RESULT_WAIT_BIT)!=VK_SUCCESS) return false;
            const PxU64 mask=bits==64?~PxU64(0):(PxU64(1)<<bits)-1;
            double us[windows];
            for(U i=0;i<windows;++i)
                us[i]=double((times[i+1]-times[i])&mask)*owner.ctx.properties.limits.timestampPeriod/(1000.*repeats);
            std::sort(us,us+windows);
            std::printf("Dense particle contacts: %u rows, median %.3f us per GPU solve, range %.3f..%.3f us\n",
                        n,us[windows/2],us[0],us[windows-1]);
            return true;
        };
        bool ok=record();
        for(auto& b:local) b.destroy(owner.device);
        vkDestroyQueryPool(owner.device,pool,nullptr);
        return ok;
    }
    bool box(const std::string& path,bool coupled)
    {
        IslandFixture fixture(owner.ctx);
        if(coupled && !fixture.init()) return false;
        auto& queue=coupled?static_cast<vk::ComputePass&>(fixture.solver):owner;
        constexpr char tag[]="PhysX-4f5f4773/Box/2";
        char boxVersion[sizeof(tag)]={};
        std::ifstream trace(path+"particle-box-v2.ref",std::ios::binary);
        if(!trace.read(boxVersion,sizeof(boxVersion)) || std::memcmp(boxVersion,tag,sizeof(tag))) return false;
        float worst=0,spinWorst=0;
        for(U cfg=0;cfg<(coupled?14u:8u);++cfg)
        {
            vk::ParticleBindings bindings(owner.ctx);
            auto* user=PxCreateVulkanParticleBuffer(PxGetPhysics(),1,owner.ctx);
            if(!user) return false;
            const bool spin=cfg>=8,dynamic=spin || (cfg&2)!=0;
            const bool tgs=spin?(cfg-8)%3!=0:(cfg&1)!=0;
            const bool forces=spin?(cfg-8)%3==1:tgs;
            auto runBox=[&](){
                Case c(1,0);
                vk::ParticleStep step={};
                vk::ParticleParameters params;
                vk::ParticleCalibration calibration;
                step.grid={1,groups,materials,stride,0,0,0,0,0,0,0,0,0};
                c.meta[2]=0;
                const float material[stride]={.2f,0,0,1,0,0,.1f,0,0,0,0,0,1,1,1};
                std::memcpy(c.meta.data()+2+groups,material,sizeof(material));
                step.groups=c.meta.data()+2;
                step.materials=step.groups+groups;
                step.shapeRestOffset=.0625f;
                params.x=params.y=params.z=8;
                params.shapeContactDistance=.125f;
                params.speculative=spin?cfg>=11:(cfg&4)!=0;
                if(spin) { step.grid.gy=-1.f; step.grid.gz=.25f; }
                params.disableSelfCollision=true;
                if(!calibration.configure(step,params,.0625f,4,1,tgs,forces)) return false;
                user->setNbActiveParticles(1);
                user->raiseFlags(PxParticleBufferFlag::eALL);
                if(!bindings.add(*user)) return false;
                const auto v=user->getVulkanViews();
                auto* shape=static_cast<vk::ParticlePrimitive*>(ordered.mapped);
                *shape={PxVec4(0.f,0.f,0.f,.02f),PxVec4(0,0,0,1),PxVec4(.5f,2.f,2.f,0),3,0,dynamic?0u:0xffffffffu,0};
                vk::ParticlePrimitiveBatch stream={ordered,1,contacts,1};
                Batch batch={table,rows,1,2,0};
                if(coupled)
                {
                    fixture.reset(spin);
                    batch.nodes=fixture.capacity;
                    if(dynamic) shape->node=fixture.node;
                }
                step.primitives=&stream;
                step.constraints=&batch;
                float prev[]={.53125f,-.25f,0.f,0.f};
                for(U frame=0;frame<8;++frame)
                {
                    float ref[19]={};
                    if(!trace.read(reinterpret_cast<char*>(ref),spin?sizeof(ref):4*sizeof(float))) return false;
                    auto* mem=static_cast<U*>(table.mapped);
                    constexpr U j=4+32;
                    if(!coupled)
                    {
                        std::memset(mem,0,68*4);
                        mem[0]=mem[1]=1;
                        mem[2]=0xffffffffu;
                        mem[j]=word(prev[2]);
                        mem[j+3]=word(1.f);
                        mem[j+4]=mem[j+9]=mem[j+14]=word(1.f);
                        mem[j+16]=word(prev[3]);
                        shape->centerContact.x=prev[2];
                    }
                    auto submit=[&](U expected) {
                        if(!queue.begin()) return false;
                        auto cmd=queue.cmd;
                        const U phase=0;
                        const PxVec4 pos=spin?PxVec4(.53125f,.25f,-.125f,1):PxVec4(prev[0],0,0,1);
                        const PxVec4 vel=spin?PxVec4(-.5f,.25f,-.375f,0):PxVec4(prev[1],0,0,0);
                        if(!frame)
                        {
                            vkCmdUpdateBuffer(cmd,v.positionInvMass,0,16,&pos);
                            vkCmdUpdateBuffer(cmd,v.velocity,0,16,&vel);
                            vkCmdUpdateBuffer(cmd,v.phase,0,4,&phase);
                        }
                        const bool recorded=coupled?fixture.record(bindings,step,dynamic,tgs):bindings.recordMain(cmd,step);
                        if(!recorded) return false;
                        vk::particleEventBarrier(cmd);
                        const VkBufferCopy a={0,0,16},b={0,16,16};
                        vkCmdCopyBuffer(cmd,v.positionInvMass,state.handle,1,&a);
                        vkCmdCopyBuffer(cmd,v.velocity,state.handle,1,&b);
                        U fault=0;
                        bool done=queue.finish();
                        bool accepted=coupled?fixture.island.complete(done,fault):bindings.complete(done,fault);
                        if(!done || accepted!=(expected==0) || fault!=expected)
                        {
                            std::printf("Box cfg%u frame%u expected %x got %x accepted %u\n",
                                cfg,frame,expected,fault,U(accepted));
                            return false;
                        }
                        return true;
                    };
                    if(coupled && !spin && frame==1)
                    {
                        const auto before=fixture.body();
                        U particle[8];
                        std::memcpy(particle,state.mapped,sizeof(particle));
                        auto unchanged=[&]() {
                            return !std::memcmp(particle,state.mapped,sizeof(particle)) &&
                                   !std::memcmp(&before,&fixture.body(),sizeof(before));
                        };
                        stream.limit=0;
                        if(!submit(Prim::overflow) || !unchanged()) return false;
                        stream.limit=1;
                        shape->node=fixture.node-1;
                        if(!submit(Pass::invalid) || !unchanged()) return false;
                        shape->node=dynamic?fixture.node:0xffffffffu;
                        auto* slot=reinterpret_cast<vk::TgsBodySlot*>(static_cast<U*>(fixture.scene.mapped)+68*fixture.capacity);
                        slot[1].node=fixture.capacity;
                        if(!submit(16384u) || !unchanged()) return false;
                        slot[1].node=fixture.node;
                    }
                    if(!submit(0)) return false;
                    auto* out=static_cast<PxVec4*>(state.mapped);
                    if(spin)
                    {
                        const auto& rb=fixture.body();
                        const auto& p=rb.position;
                        const auto& q=rb.rotation;
                        const auto& l=rb.linearMass;
                        const auto& a=rb.angularClamp;
                        const float full[]={out[0].x,out[0].y,out[0].z,out[1].x,out[1].y,out[1].z,
                            p.x,p.y,p.z,q.x,q.y,q.z,q.w,l.x,l.y,l.z,a.x,a.y,a.z};
                        for(U k=0;k<19;++k)
                        {
                            float diff=std::fabs(full[k]-ref[k]);
                            if(!std::isfinite(diff)) return false;
                            if(diff>1.e-5f)
                                std::printf("Box cfg%u frame%u k%u Vk %.9g CUDA %.9g\n",cfg,frame,k,full[k],ref[k]);
                            spinWorst=std::max(spinWorst,diff);
                        }
                        continue;
                    }
                    float actual[4]={out[0].x,out[1].x,prev[2],0};
                    if(coupled && dynamic)
                    {
                        actual[2]=fixture.body().position.x;
                        actual[3]=fixture.body().linearMass.x;
                    }
                    else if(dynamic)
                    {
                        float motion=0;
                        std::memcpy(&motion,mem+j+24,4);
                        actual[2]+=motion;
                        std::memcpy(actual+3,mem+j+16,4);
                    }
                    for(U k=0;k<4;++k)
                    {
                        float diff=std::fabs(actual[k]-ref[k]);
                        if(diff>1.e-5f || !std::isfinite(diff))
                           std::printf("Box cfg%u frame%u k%u Vk %.9g CUDA %.9g\n",cfg,frame,k,actual[k],ref[k]);
                        if(!std::isfinite(diff)) return false;
                        worst=std::max(worst,diff);
                    }
                    // The standalone fixture owns the pose. The island
                    // continues from its resident scene without host inputs.
                    std::memcpy(prev,actual,sizeof(actual));
                }
                return true;
            };
            bool ok=runBox();
            user->release();
            if(!ok) return false;
        }
        std::printf("%s: 64 frames against CUDA PGS/TGS static/dynamic, speculative off/on, max %.9g\n",
                    coupled?"Particle island":"Particle box",worst);
        if(coupled) std::puts("Particle island rollback: 24 GPU faults, both states retained and retry passed");
        if(coupled) std::printf("Particle island rotation: 48 frames, max %.9g\n",spinWorst);
        return (!coupled || trace.peek()==EOF) && worst<=1.e-5f && spinWorst<=1.e-5f;
    }
    bool wall()
    {
        vk::ParticleBindings bindings(owner.ctx);
        auto* user=PxCreateVulkanParticleBuffer(PxGetPhysics(),1,owner.ctx);
        if(!user) return false;
        auto frames=[&]() {
            Case c(1,0);
            vk::ParticleStep step={};
            vk::ParticleParameters params;
            vk::ParticleCalibration calibration;
            step.grid={1,groups,materials,stride,0,0,0,0,0,0,0,0,0};
            c.meta[2]=0;
            step.groups=c.meta.data()+2;
            step.materials=step.groups+groups;
            step.shapeRestOffset=.0625f;
            params.x=params.y=params.z=8;
            params.shapeContactDistance=.125f;
            user->setNbActiveParticles(1);
            if(!bindings.add(*user)) return false;
            const auto v=user->getVulkanViews();
            // Reuse host-visible test buffers after the previous fence.
            std::memset(table.mapped,0,128);
            auto* shapes=static_cast<vk::ParticlePrimitive*>(ordered.mapped);
            for(U j=0;j<3;++j)
                shapes[j]={PxVec4(float(j)/32.f,0,0,0),PxVec4(0,0,0,1),PxVec4(0.f),1,j,0xffffffffu,0};
            vk::ParticlePrimitiveBatch stream={ordered,3,contacts,3};
            Batch batch={table,rows,0,1,0};
            step.primitives=&stream;
            step.constraints=&batch;
            for(U k=0;k<16;++k)
            {
                const bool tgs=(k&4)!=0,bad=(k&1)==0,dynamic=(k&8)!=0;
                batch.nodes=dynamic?1:0;
                batch.slots=dynamic?2:1;
                auto* bodiesIn=static_cast<U*>(table.mapped);
                std::memset(bodiesIn,0,4*68);
                if(dynamic)
                {
                    bodiesIn[0]=bodiesIn[1]=1;
                    bodiesIn[2]=0xffffffffu;
                    bodiesIn[4+32+3]=word(1.f);
                }
                params.disableSelfCollision=(k&2)!=0;
                if(!calibration.configure(step,params,.125f,1,dynamic?1:0,tgs,false)) return false;
                for(U j=0;j<3;++j) shapes[j].node=dynamic?0:0xffffffffu;
                if(bad) shapes[1].node=1;
                user->raiseFlags(PxParticleBufferFlag::eALL);
                if(!owner.begin()) return false;
                const U phase=0x400000u;
                const PxVec4 pos(0.f,0.f,0.f,1.f),vel(0.f);
                auto cmd=owner.cmd;
                vkCmdUpdateBuffer(cmd,v.positionInvMass,0,16,&pos);
                vkCmdUpdateBuffer(cmd,v.velocity,0,16,&vel);
                vkCmdUpdateBuffer(cmd,v.phase,0,4,&phase);
                if(!bindings.recordMain(cmd,step)) return false;
                vk::particleEventBarrier(cmd);
                const VkBufferCopy a={0,0,16},b={0,16,16};
                vkCmdCopyBuffer(cmd,v.positionInvMass,state.handle,1,&a);
                vkCmdCopyBuffer(cmd,v.velocity,state.handle,1,&b);
                U fault=0;
                bool ok=bindings.complete(owner.finish(),fault);
                auto* out=static_cast<PxVec4*>(state.mapped);
                // Three distinct penetrations. Only active normals count
                // towards the average. Both schedules use bias 0.7 here.
                float x=bad?0.f:.7f*.09375f;
                if(dynamic)
                {
                    // Equal masses. First correction per side is x/2.
                    // The next PGS projection includes body velocity.
                    // TGS includes the motion from the first iteration.
                    x*=.5f;
                    if(!bad) x+=.35f*(.09375f-2*x);
                    float rigid=0;
                    std::memcpy(&rigid,bodiesIn+4+32+16,4);
                    if(!std::isfinite(rigid) || std::fabs(rigid+8*x)>1.e-6f)
                    {
                        std::printf("Constraint rigid %u got %.9g expected %.9g\n",k,rigid,-8*x);
                        return false;
                    }
                }
                if(!out[0].isFinite() || !out[1].isFinite() || ok==bad || fault!=(bad?U(Pass::invalid):0u) || std::fabs(out[0].x-x)>1.e-7f ||
                   std::fabs(out[1].x-8*x)>1.e-6f || out[0].w!=1.f)
                {
                    std::printf("Constraint wall %u status=%x x=%.9g v=%.9g\n",k,fault,out[0].x,out[1].x);
                    return false;
                }
            }
            return true;
        };
        bool ok=frames();
        user->release();
        if(ok) std::puts("Constraint wall: PGS/TGS, self on/off, static/dynamic, three contacts, rollback and retry passed");
        return ok;
    }
    bool run(const char* reference)
    {
        static_assert(sizeof(Sample)==192,"Constraint capture");
        std::string path=reference;
        path.resize(path.find_last_of("/\\")+1);
        std::ifstream input(path+"particle-constraints.ref",std::ios::binary);
        constexpr char versionTag[]="PhysX-4f5f4773/Constraints/2";
        char header[sizeof(versionTag)]={};
        if(!input.read(header,sizeof(header)) || std::memcmp(header,versionTag,sizeof(header))) return false;
        const auto alloc=[&](vk::Buffer& buf,PxU64 words) {
            if(!buf.create(owner.ctx,4*words,true)) return false;
            std::memset(buf.mapped,0,4*words);
            return true;
        };
        if(!alloc(ordered,17*n) || !alloc(meta,n+13) || !alloc(state,16*n) || !alloc(work,1) ||
           !alloc(fluid,3) || !alloc(contacts,Prim::words(n,n)) || !alloc(table,Batch::bodyWords(bodies,slots,bodies)) ||
           !alloc(rows,Batch::words(n,slots)+1)) return false;
        auto* pairs=static_cast<U*>(contacts.mapped);
        auto* info=static_cast<U*>(meta.mapped);
        auto* samples=static_cast<U*>(ordered.mapped);
        auto* body=static_cast<U*>(table.mapped);
        auto* values=static_cast<U*>(rows.mapped);
        auto* status=static_cast<U*>(work.mapped);
        auto* result=static_cast<U*>(fluid.mapped);
        *info=n;
        info[1+n]=1;
        float material[]={.5f,0,.0625f,0,2.f,.25f,0,0,0,1.f};
        std::memcpy(info+3+n,material,sizeof(material));
        pairs[1]=n;
        for(U i=0;i<=n;++i) pairs[4+i]=i;
        values[Batch::words(n,slots)]=0x12345678;
        vk::ParticlePrimitiveBatch stream={{},0,contacts,n};
        Batch batch={table,rows,bodies,slots,bodies};
        vk::ParticleGrid grid={n,2,2,5,0,0,0,0,0,0,0,0,0};
        vk::ParticleIteration it={.015625f,.875f,1.f,2,false};
        auto prepare=[&]() {
            return pass.prepare(owner.cmd,stream,batch,grid,n,it,.125f,ordered,meta,state,work,fluid);
        };
        std::vector<Sample> capture(n);
        std::vector<float> expected(16*n);
        for(U links=0;links<2;++links)
        {
            PxVec4 velocity[4*bodies];
            if(!input.read(reinterpret_cast<char*>(body+4*bodies+32*slots),144*bodies) ||
               !input.read(reinterpret_cast<char*>(capture.data()),sizeof(Sample)*n) ||
               !input.read(reinterpret_cast<char*>(velocity),sizeof(velocity)) ||
               !input.read(reinterpret_cast<char*>(samples+12*n),16*n)) return false;
            for(U j=0;j<bodies;++j)
            {
                body[4*j]=links?1:j;
                body[4*j+1]=links?bodies:1;
                body[4*j+2]=links?0:0xffffffffu;
                U* dst=body+4*bodies+32*(j+links);
                std::memcpy(dst,capture[j].frame,64);
                for(U k=0;k<4;++k) std::memcpy(dst+16+4*k,velocity+j+k*bodies,16);
            }
            for(U i=0;i<n;++i)
            {
                U* dst=pairs+Prim::first(n)+8*i;
                std::memcpy(dst,&capture[i].contact,16);
                dst[4]=i;
                std::memcpy(dst+6,&capture[i].node,8);
                std::memcpy(samples+4*i,&capture[i].point,16);
                samples[16*n+i]=0x400000u|(i%2);
            }
            for(U tgs=0;tgs<2;++tgs)
            {
                grid.flags=tgs;
                for(U iter=0;iter<2;++iter)
                {
                    if(!input.read(reinterpret_cast<char*>(expected.data()),64*n)) return false;
                    std::memset(state.mapped,0,64*n);
                    if(!owner.begin() || (!iter && !prepare())) return false;
                    pass.iterate(owner.cmd,iter!=0);
                    if(!owner.finish() || *status || *result || values[0] || values[2]!=n ||
                       values[Batch::words(n,slots)]!=0x12345678) return false;
                    U changed=0,prep=0,history=0,bad=0;
                    float worst=0;
                    for(U i=0;i<n;++i)
                    {
                        U* r=values+4+40*i;
                        if(r[20]!=i || r[21]!=i%bodies+links || std::memcmp(r+22,&capture[i].node,8)) return false;
                        float output[36]={};
                        std::memcpy(output,r,80);
                        std::memcpy(output+20,r+24,64);
                        float reduced[3];
                        std::memcpy(reduced,static_cast<U*>(state.mapped)+12*n+4*i,12);
                        for(U k=0;k<3;++k) if(reduced[k]!=output[24+k]) return false;
                        float want[36]={};
                        std::memcpy(want,capture[i].out,80);
                        std::memcpy(want+20,expected.data()+2*i,8);
                        std::memcpy(want+22,expected.data()+2*n+2*i,8);
                        for(U k=0;k<3;++k) std::memcpy(want+24+4*k,expected.data()+4*n*(k+1)+4*i,16);
                        for(U k=0;k<36;++k)
                        {
                            float err=std::fabs(output[k]-want[k])/(1.f+std::fabs(want[k]));
                            worst=std::max(worst,err);
                            if(output[k]!=want[k]) { ++changed; if(k<20) ++prep; else if(k<24) ++history; }
                            if(!std::isfinite(err) || err>2.e-6f || ((k==27 || k==31) && output[k]!=want[k]))
                            {
                                if(bad<3) std::printf("row %u component %u, %.10g vs %.10g\n",i,k,output[k],want[k]);
                                ++bad;
                            }
                        }
                    }
                    std::printf("Constraint link=%u tgs=%u iter=%u prep=%u history=%u changed=%u scaled=%.8g bad=%u\n",
                                links,tgs,iter,prep,history,changed,worst,bad);
                    // Every slot must cover a stable, contiguous permutation
                    // of the input. Compare weighted reduction separately
                    // from the per-row CUDA checks, including link signs.
                    float reducedCUDA[bodies][6]={};
                    if(!input.read(reinterpret_cast<char*>(reducedCUDA),sizeof(reducedCUDA))) return false;
                    float maxGroupError=0;
                    U outliers=0;
                    U cursor=0;
                    for(U slot=0;slot<slots;++slot)
                    {
                        const U* range=values+Batch::responses(n)+10*slot;
                        if(range[0]!=cursor) return false;
                        float sum[8]={},actual[8]={};
                        std::memcpy(actual,range+2,32);
                        if(slot>=links)
                        {
                            float partial[128][8]={};
                            for(U i=slot-links;i<n && slot-links<bodies;i+=bodies)
                            {
                                if(cursor>=n || values[4+41*n+cursor++]!=i) return false;
                                float row[8]={};
                                std::memcpy(row,values+4+40*i+32,32);
                                for(U k=0;k<8;++k) partial[(i/bodies)%128][k]+=row[k];
                            }
                            for(U d=64;d;d/=2)
                                for(U lane=0;lane<d;++lane)
                                    for(U k=0;k<8;++k) partial[lane][k]+=partial[lane+d][k];
                            std::memcpy(sum,partial[0],sizeof(sum));
                        }
                        if(range[1]!=cursor || actual[3]!=sum[3]) return false;
                        if(slot>=links && slot-links<bodies)
                        {
                            for(U k=0;k<6;++k)
                            {
                                float value=actual[k+(k>=3)],target=reducedCUDA[slot-links][k];
                                float err=std::fabs(value-target)/(1.f+std::fabs(target));
                                if(!std::isfinite(err) || err>2.e-6f)
                                {
                                    if(outliers<3) std::printf("Reduction slot %u component %u Vk %.9g CUDA %.9g\n",slot,k,value,target);
                                    ++outliers;
                                }
                                maxGroupError=std::max(maxGroupError,err);
                            }
                        }
                        float scale=(links?-1.f:1.f)/std::max(1.f,sum[3]);
                        for(U k=0;k<8;++k)
                        {
                            if(k==3) continue;
                            float want=sum[k]*scale;
                            if(!std::isfinite(actual[k]) || std::fabs(actual[k]-want)>2.e-6f*(1.f+std::fabs(want)))
                                return false;
                        }
                    }
                    std::printf("CUDA grouped link=%u tgs=%u iter=%u max=%.9g outliers=%u\n",
                                links,tgs,iter,maxGroupError,outliers);
                    if(cursor!=n || outliers) return false;
                    if(bad) return false;
                }
            }
        }
        if(input.peek()!=EOF) return false;
        for(U test=0;test<6;++test)
        {
            *result=0;
            *status=test==0?1:0;
            pairs[1]=test==1?n+1:n;
            pairs[Prim::first(n)+7]=test==2?2*bodies+1:1;
            pairs[5]=test==3?0:1;
            samples[16*n]=test==4?2:0;
            if(!owner.begin() || !prepare()) return false;
            pass.iterate(owner.cmd,false);
            U fault=!test?1u:test==5?0u:U(Pass::invalid);
            if(!owner.finish() || *result!=fault || values[0]!=fault || values[Batch::words(n,slots)]!=0x12345678)
                return false;
        }
        // A long range can start immediately before a tile boundary or
        // span many tiles. Give every hit an exact FP32 response and
        // exercise aliased node IDs in a long range before recovery.
        constexpr U rangeLengths[]={0,1,126,128,127,129,255,256,257,0,0,0,0,0,0,0,0,0};
        static_assert(sizeof(rangeLengths)/sizeof(U)==slots,"Slot boundaries");
        batch.links=0;
        grid.flags=0;
        std::memset(body,0,table.size);
        std::memset(samples,0,17*4*n);
        U start=0;
        for(U slot=1;slot<slots;++slot)
        {
            U node=slot-1;
            body[4*node]=slot;
            body[4*node+1]=1;
            body[4*node+2]=0xffffffffu;
            body[4*bodies+32*slot+3]=word(1.f);
            const U end=slot==slots-1?n:start+rangeLengths[slot];
            for(U i=start;i<end;++i)
            {
                U* pair=pairs+Prim::first(n)+8*i;
                pair[0]=word(1.f); pair[1]=pair[2]=0; pair[3]=word(-.0625f);
                pair[6]=node; pair[7]=0;
                samples[4*i+3]=samples[12*n+4*i+3]=word(1.f);
            }
            start=end;
        }
        for(U attempt=0;attempt<2;++attempt)
        {
            *status=*result=0;
            std::memset(state.mapped,0,64*n);
            body[4*9]=attempt?10:slots-1;
            pairs[Prim::first(n)+8*(n-1)+6]=attempt?slots-2:9;
            if(!owner.begin() || !prepare()) return false;
            pass.iterate(owner.cmd,false);
            if(!owner.finish() || *result!=(attempt?0u:U(Pass::invalid)))
            {
                std::printf("Constraint tile attempt=%u status=%x\n",attempt,*result);
                return false;
            }
        }
        start=0;
        for(U slot=0;slot<slots;++slot)
        {
            U* range=values+Batch::responses(n)+10*slot;
            const U count=slot==slots-1?n-start:rangeLengths[slot];
            // The FP32 reciprocal of a non-power-of-two count can
            // round the final product one ULP away from the exact mean.
            float avg=0;
            std::memcpy(&avg,range+2,4);
            const float want=count?-1.75f:0.f;
            if(range[0]!=start || range[1]!=start+count || !std::isfinite(avg) ||
               std::fabs(avg-want)>(count?1.192092896e-7f:0.f) ||
               range[5]!=word(float(count)))
            {
                std::printf("Constraint tile slot=%u range=%u,%u want=%u,%u value=%x weight=%x\n",
                            slot,range[0],range[1],start,start+count,range[2],range[5]);
                return false;
            }
            start+=count;
        }
        if(values[Batch::words(n,slots)]!=0x12345678) return false;
        std::puts("Constraint tile boundaries: short, 128, straddling, dense, aliased nodes and recovery passed");
        std::puts("Constraint stable grouping, signed sums, invalid input, count, link, range, phase, tail and retry passed");
        return measure(grid,it) && wall() && box(path,false) && box(path,true);
    }
};
