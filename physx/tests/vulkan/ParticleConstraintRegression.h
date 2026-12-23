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
                    // A TGS velocity iteration has zero projection dt.
                    x*=.5f;
                    if(!bad) x+=.35f*(.09375f-(tgs?x:2*x));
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
        constexpr char versionTag[]="PhysX-4f5f4773/Constraints/1";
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
                    U cursor=0;
                    for(U slot=0;slot<slots;++slot)
                    {
                        const U* range=values+Batch::responses(n)+10*slot;
                        if(range[0]!=cursor) return false;
                        float sum[8]={},actual[8]={};
                        std::memcpy(actual,range+2,32);
                        if(slot>=links)
                        {
                            for(U i=slot-links;i<n && slot-links<bodies;i+=bodies)
                            {
                                if(cursor>=n || values[4+41*n+cursor++]!=i) return false;
                                float row[8]={};
                                std::memcpy(row,values+4+40*i+32,32);
                                for(U k=0;k<8;++k) sum[k]+=row[k];
                            }
                        }
                        if(range[1]!=cursor || actual[3]!=sum[3]) return false;
                        float scale=(links?-1.f:1.f)/std::max(1.f,sum[3]);
                        for(U k=0;k<8;++k)
                        {
                            if(k==3) continue;
                            float want=sum[k]*scale;
                            if(!std::isfinite(actual[k]) || std::fabs(actual[k]-want)>2.e-6f*(1.f+std::fabs(want)))
                                return false;
                        }
                    }
                    if(cursor!=n) return false;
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
        std::puts("Constraint stable grouping, signed sums, invalid input, count, link, range, phase, tail and retry passed");
        return wall();
    }
};
