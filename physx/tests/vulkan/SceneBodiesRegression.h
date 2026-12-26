// SPDX-License-Identifier: Apache-2.0
#pragma once

// Inspect the complete device array in the test only. The public solver
// reads compact results, so an untouched stale row would escape that check.
static bool testSceneBodies(vk::Context& ctx)
{
    using Body=vk::TgsBodySim;
    using Node=vk::TgsNode;
    constexpr unsigned small=521,large=2053,initial=257;
    vk::SceneBodies storage(ctx);
    Inputs scratch(ctx),commands(ctx);
    vk::DirectRigid direct(ctx);
    if(!storage.init() || !direct.init() ||
       !scratch.v.create(ctx,large*sizeof(Body),true) || !scratch.r.create(ctx,large*sizeof(Node),true) ||
       !scratch.m.create(ctx,large*sizeof(Node),true) ||
       !commands.v.create(ctx,4,true) || !commands.r.create(ctx,12,true) ||
       !commands.m.create(ctx,direct.bytes(large,false),true)) return false;
    const auto source=std::make_unique<regression::DirectCase>();
    std::vector<Body> expected(large);
    std::vector<unsigned> order;
    std::vector<unsigned> last(large,~0u);
    for(unsigned i=0;i<initial;++i)
    {
        unsigned node=(i*29+17)%small;
        order.push_back(node);
        expected[node]=source->bodies[i];
        // No integration is run in this storage test. Keep the force
        // rows as-is, as the solver would for eRETAIN_ACCELERATIONS.
        expected[node].flags|=256;
    }
    // The deactivation report must implement 0 - v for both signs of zero.
    expected[order[1]].linearMass.x=-0.f;
    expected[order[1]].angularClamp.y=0.f;
    unsigned frame=0;
    auto run=[&](unsigned nodes,unsigned rows,unsigned reports,bool write=false)
    {
        const auto count=unsigned(order.size());
        if(!storage.prepare(nodes,1,count+1,reports!=0) || storage.scene().mapped) return false;
        const auto& scene=storage.scene();
        auto* slots=storage.active();
        slots[0].node=~0u;
        auto* accel=static_cast<Node*>(scratch.r.mapped);
        std::vector<unsigned char> active(nodes);
        for(unsigned i=0;i<nodes;++i)
        {
            accel[i]={};
            accel[i].solverIndex=~0u;
            accel[i].linearAcceleration={float(i),float(frame),3,0};
            accel[i].angularAcceleration={-float(i),-float(frame),2,0};
        }
        for(unsigned i=0;i<count;++i)
        {
            const unsigned id=order[i];
            active[id]=1;
            slots[i+1].node=id;
            accel[id].solverIndex=i+1;
            if(!storage.stage(i+1,expected[id])) return false;
        }
        if(storage.uploadedRows()!=rows)
        {
            std::fprintf(stderr,"Resident frame %u: uploaded %u rows instead of %u\n",frame,storage.uploadedRows(),rows);
            return false;
        }
        if(!direct.begin() || !storage.upload(direct.cmd)) return false;
        const VkBufferCopy resetCopy={nodes*sizeof(Body),0,nodes*sizeof(Node)};
        vkCmdCopyBuffer(direct.cmd,scene.handle,scratch.m.handle,1,&resetCopy);
        vkCmdPipelineBarrier(direct.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0,0,nullptr,0,nullptr,0,nullptr);
        const VkBufferCopy nodeCopy={0,nodes*sizeof(Body),nodes*sizeof(Node)};
        vkCmdCopyBuffer(direct.cmd,scratch.r.handle,scene.handle,1,&nodeCopy);
        if(write)
        {
            const unsigned id=order[0];
            *static_cast<unsigned*>(commands.v.mapped)=id;
            static_cast<unsigned*>(commands.m.mapped)[direct.flagsOffset(nodes)/4+id]=direct.live;
            const float v[3]={-3.75f,2.f,7.25f};
            std::memcpy(commands.r.mapped,v,sizeof(v));
            if(!direct.prepare(scene,commands.v,commands.r,commands.m,nodes,false) ||
               !direct.resetStatus(direct.cmd) ||
               !direct.write(direct.cmd,PxRigidDynamicGPUAPIWriteType::eLINEAR_VELOCITY,1,0,0)) return false;
            std::memcpy(&expected[id].linearMass,v,sizeof(v));
        }
        const VkBufferCopy inspect={0,0,nodes*sizeof(Body)};
        vkCmdCopyBuffer(direct.cmd,scene.handle,scratch.v.handle,1,&inspect);
        const float invDt=frame%2 ? 128.f : 64.f;
        storage.download(direct.cmd,1.f/invDt);
        if(!direct.finish() || (write && *static_cast<unsigned*>(commands.m.mapped))) return false;
        storage.publish();
        if(storage.reportedBodies()!=reports || std::memcmp(expected.data(),scratch.v.mapped,nodes*sizeof(Body)))
        {
            std::fprintf(stderr,"Resident frame %u: state mismatch or report count %u/%u\n",
                         frame,storage.reportedBodies(),reports);
            return false;
        }
        for(unsigned i=0;i<nodes;++i)
        {
            const unsigned oldSlot=static_cast<const Node*>(scratch.m.mapped)[i].solverIndex;
            if(oldSlot!=~0u) {
                std::fprintf(stderr,"Resident frame %u: node %u retained slot %u\n",frame,i,oldSlot);
                return false;
            }
            if(active[i] && std::memcmp(&expected[i],&storage.body(i),sizeof(Body))) return false;
            const bool shouldReport=reports && (active[i] || (last[i]==i && storage.hasBody(i)));
            const auto* a=storage.acceleration(i,last[i]);
            if(shouldReport && !active[i])
            {
                auto delta=[&](vk::TgsVector v)->vk::TgsVector {
                    return {(0.f-v.x)*invDt,(0.f-v.y)*invDt,(0.f-v.z)*invDt,0};
                };
                accel[i].linearAcceleration=delta(expected[i].linearMass);
                accel[i].angularAcceleration=delta(expected[i].angularClamp);
            }
            if(bool(a)!=shouldReport || (a && std::memcmp(a,&accel[i].linearAcceleration,32)) ||
               last[i]!=(active[i] && reports ? i : ~0u)) {
                std::fprintf(stderr,"Resident frame %u: node %u report %u expected %u, last %u\n",
                             frame,i,unsigned(a!=nullptr),unsigned(shouldReport),last[i]);
                if(a) {
                    unsigned actual[8],wanted[8];
                    std::memcpy(actual,a,32);
                    std::memcpy(wanted,&accel[i].linearAcceleration,32);
                    for(unsigned j=0;j<8;++j) if(actual[j]!=wanted[j])
                        std::fprintf(stderr,"Component %u got %08x expected %08x\n",j,actual[j],wanted[j]);
                }
                return false;
            }
        }
        ++frame;
        return true;
    };
    if(!run(small,14*initial,initial,true)) return false;
    const auto before=storage.scene().handle;
    std::reverse(order.begin(),order.end());
    if(!run(small,0,initial)) return false;
    expected[order[17]].inverseInertiaThreshold.w=42;
    if(!run(small,1,initial)) return false;
    const unsigned reused=order[2],removed=order[3];
    storage.retire(reused);
    storage.retire(removed);
    storage.retire(removed);
    if(storage.hasBody(reused) || storage.hasBody(removed)) return false;
    expected[removed]={};
    order.erase(order.begin()+3);
    // Recycle the same ID with identical bytes. It still needs a full
    // initialization, even across a migration to a larger device buffer.
    if(!run(large,14,initial-1) || before==storage.scene().handle) return false;
    const auto awake=order;
    order.resize(1);
    if(!run(large,0,initial-1) || !run(large,0,1)) return false;
    order=awake;
    if(!run(large,0,initial-1) || !run(large,0,0)) return false;
    // Moving the node/slot boundary also invalidates the map when the
    // device allocation itself is still large enough.
    const auto allocation=storage.scene().handle;
    if(!run(small,0,initial-1) || !run(large,0,initial-1) || allocation!=storage.scene().handle) return false;
    // Inject solver events into the resident rows, not into the upload
    // shadow. Check the original publish payload, the retained mirror and
    // a separate post-download device copy. Four sparse IDs exchange slots.
    auto frameEvents=[&](bool resident) {
        constexpr unsigned nodes=11, count=4;
        constexpr unsigned ids[count]={9,1,7,3};
        // Freeze, unfreeze, activation and deactivation respectively.
        constexpr unsigned events[count]={2u,4u,8u,16u};
        using Mode=vk::SceneBodies::Motion;
        vk::SceneBodies table(ctx,resident ? Mode::Device : Mode::Mirror);
        if(!table.init()) return false;
        Body stable[nodes]={};
        for(unsigned i=0;i<count;++i)
        {
            Body& b=stable[ids[i]];
            b.flags=0x800001c0u | (i==0 || i==2 ? 1u : 0u);
            b.rotation.w=b.actorRotation.w=1.f;
            b.linearMass.x=float(ids[i]);
            b.locks=PxU16(i+1);
            b.disableGravity=1;
            b.slop=.125f;
            b.externalLinear.y=2.f; // retained by bit 8
        }
        for(unsigned step=0;step<4;++step)
        {
            if(!table.prepare(nodes,1,1+count,false)) return false;
            auto* slots=table.active();
            slots[0].node=~0u;
            Body published[nodes]={};
            for(unsigned i=0;i<count;++i)
            {
                const unsigned node=ids[i];
                const unsigned slot=(step&1u) ? count-i : i+1;
                slots[slot].node=node;
                // A real SDK edit on a shared row must preserve Direct's
                // low bits. In mirror mode explicitly inject the event again.
                if(step==2 && resident) stable[node].flags^=64u;
                published[node]=stable[node];
                if(step==2 && !resident) published[node].flags|=events[i];
            }
            for(unsigned slot=1;slot<=count;++slot)
                if(!table.stage(slot,published[slots[slot].node])) return false;
            const unsigned rows=step==0 ? 14*count : step==2 ? count : 0;
            if(table.uploadedRows()!=rows || !direct.begin() || !table.upload(direct.cmd)) return false;
            const auto buffer=table.scene().handle;
            if(step==0)
            {
                for(unsigned i=0;i<count;++i)
                {
                    const unsigned node=ids[i];
                    published[node].flags|=events[i];
                    vkCmdUpdateBuffer(direct.cmd,buffer,VkDeviceSize(node)*sizeof(Body)+offsetof(Body,flags),
                                      sizeof(PxU32),&published[node].flags);
                }
                VkMemoryBarrier b={};
                b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(direct.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0,1,&b,0,nullptr,0,nullptr);
            }
            table.download(direct.cmd,1.f/64);
            const VkBufferCopy inspect={0,0,nodes*sizeof(Body)};
            vkCmdCopyBuffer(direct.cmd,buffer,scratch.v.handle,1,&inspect);
            if(!direct.finish()) return false;
            bool ok=true;
            unsigned calls=0;
            auto commit=[&](PxU32 slot,PxU32 node,const Body& value) {
                if(slot!=calls+1 || slot>count || node>=nodes || slots[slot].node!=node ||
                   std::memcmp(&value,&published[node],sizeof(Body))) ok=false;
                ++calls;
            };
            if(!resident && step==2)
            {
                table.publishRange<false>(1,3,commit);
                table.publishRange<false>(3,1+count,commit);
                table.finishRanges();
            }
            else table.publish(commit);
            if(!ok || calls!=(resident ? 0u : count)) return false;
            const auto* gpu=static_cast<const Body*>(scratch.v.mapped);
            for(unsigned i=0;i<count;++i)
            {
                const unsigned node=ids[i];
                Body kept=stable[node];
                if(resident) kept.flags|=events[i];
                if(std::memcmp(&kept,gpu+node,sizeof(Body)) ||
                   (!resident && std::memcmp(&kept,&table.body(node),sizeof(Body))))
                {
                    std::fprintf(stderr,"Frame events deviceMode=%u step=%u node=%u flags=%08x expected=%08x\n",
                                 unsigned(resident),step,node,gpu[node].flags,kept.flags);
                    return false;
                }
            }
        }
        return true;
    };
    if(!frameEvents(false) || !frameEvents(true)) return false;
    std::puts("Frame events: mirror commit, consumption, reissue and Direct retention passed");
    // A test-only transfer stands in for the solver modifying a device
    // record. No state read by the test is used to build the next upload.
    vk::SceneBodies device(ctx,vk::SceneBodies::Motion::Device);
    if(!device.init()) return false;
    const unsigned id=order[0];
    Body host=expected[id];
    host.linearMass.w=1.f;
    host.angularClamp.w=-20.f;
    host.thresholds.x=.25f;
    Body solved=host;
    solved.linearMass.x=-7.f;
    solved.angularClamp.y=3.f;
    solved.position.z=42.f;
    solved.rotation={0,1,0,0};
    solved.sleepLinearFreeze.x=1.f;
    solved.sleepAngularScale.w=.25f;
    solved.flags|=1;
    solved.thresholds.y=.5f;
    solved.externalLinear.z=3.f;
    solved.externalAngular.y=7.f;
    for(unsigned step=0;step<5;++step)
    {
        if(step==2)
        {
            // Twice overwrite a larger tentative bank and reject the
            // frame. A read between attempts must see the old allocation.
            const auto prior=device.scene().handle;
            for(unsigned attempt=0;attempt<2;++attempt)
            {
                Body changed=host;
                changed.linearMass.w=10.f;
                if(!device.prepare(large,1,2,true,true)) return false;
                device.active()[0].node=~0u;
                device.active()[1].node=id;
                if(!device.stage(1,changed) || !direct.begin() || !device.upload(direct.cmd)) return false;
                vkCmdUpdateBuffer(direct.cmd,device.scene().handle,VkDeviceSize(id)*sizeof(Body),sizeof(Body),&changed);
                if(!direct.finish()) return false;
                device.reject();
                if(device.scene().handle!=prior || !device.hasBody(id) || device.nodeCapacity()!=small) return false;
            }
            if(!device.prepare(small,1,2,true,true)) return false;
            device.active()[0].node=~0u;
            device.active()[1].node=id;
            if(!device.stage(1,host) || device.uploadedRows()!=8 || !direct.begin() ||
               !device.upload(direct.cmd)) return false;
            const VkBufferCopy check={VkDeviceSize(id)*sizeof(Body),0,sizeof(Body)};
            vkCmdCopyBuffer(direct.cmd,device.scene().handle,scratch.v.handle,1,&check);
            if(!direct.finish() || std::memcmp(scratch.v.mapped,&solved,sizeof(Body))) return false;
            device.publish();
            std::puts("Device motion: two rejected migrations and retry passed");
            // A simultaneous SDK edit to a shared row must not overwrite
            // any of its three device-owned velocity components.
            host.linearMass.w=solved.linearMass.w=2.f;
            host.angularClamp.w=solved.angularClamp.w=-10.f;
            host.thresholds.x=solved.thresholds.x=.125f;
            host.flags^=64u;
            solved.flags^=64u;
        }
        if(step==4) device.retire(id);
        if(!device.prepare(step<2?small:large,1,2,true)) return false;
        auto* active=device.active();
        active[0].node=~0u;
        active[1].node=id;
        if(!device.stage(1,host) || device.uploadedRows()!=(step==0 || step==4?14u:step==2?4u:0u))
        {
            std::fprintf(stderr,"Device motion step %u uploaded %u rows\n",step,device.uploadedRows());
            return false;
        }
        if(!direct.begin() || !device.upload(direct.cmd)) return false;
        const auto& gpu=device.scene();
        const VkDeviceSize offset=VkDeviceSize(id)*sizeof(Body);
        if(!step)
        {
            vkCmdUpdateBuffer(direct.cmd,gpu.handle,offset,sizeof(Body),&solved);
            VkMemoryBarrier b={};
            b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask=VK_ACCESS_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier(direct.cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0,1,&b,0,nullptr,0,nullptr);
        }
        device.download(direct.cmd,1.f/64);
        const VkBufferCopy inspect={offset,0,sizeof(Body)};
        vkCmdCopyBuffer(direct.cmd,gpu.handle,scratch.v.handle,1,&inspect);
        if(!direct.finish()) return false;
        device.publish();
        if(device.reportedBodies() || std::memcmp(scratch.v.mapped,step==4?&host:&solved,sizeof(Body)))
        {
            std::fprintf(stderr,"Device ownership mismatch at step %u\n",step);
            return false;
        }
    }
    std::puts("Device motion: 5 frames, shared rows, migration and node recycling passed");
    std::printf("Resident scene: %u frames, %u bodies, unchanged 0 rows, edit 1 row, recycled 14 rows, migration and sparse reports passed\n",
                frame,initial);
    return true;
}
