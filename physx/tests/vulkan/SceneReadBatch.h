// SPDX-License-Identifier: Apache-2.0
// Included from SceneReadInspection.cpp to share the Direct scene fixture.
struct Batch {
    RegressionAllocation stream,received;
    VkDevice device=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd[3]{};
    VkSemaphore waits[2]{};
    PxVulkanRigidRead rigid;
    PxVulkanContactRead contacts;
    static constexpr PxU32 guard=0xa12d6543u;
    static constexpr PxU32 size=sizeof(Row)+16;
    PxU32* marker() {
        return static_cast<PxU32*>(received.mapped)+size/4;
    }
    void setup(World& w) {
        const auto d=PxGetVulkanDevice(*w.ctx);
        device=d.device;
        VkSemaphoreCreateInfo ci{};
        ci.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for(auto& sem:waits) check(vkCreateSemaphore(device,&ci,nullptr,&sem)==VK_SUCCESS,"binary semaphore");
        check(stream.init(d,4096,true) && received.init(d,size+8,true),"contact data");
        rigid=w.query;
        rigid.data=w.cpu.buffer;
        contacts.data=stream.buffer;contacts.dataBytes=4096;
        VkCommandPoolCreateInfo pi{};
        pi.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex=d.queueFamily;
        check(vkCreateCommandPool(device,&pi,nullptr,&pool)==VK_SUCCESS,"pool");
        VkCommandBufferAllocateInfo bi{};
        bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        bi.commandBufferCount=3;bi.commandPool=pool;bi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        check(vkAllocateCommandBuffers(device,&bi,cmd)==VK_SUCCESS,"commands");
        for(unsigned i=0;i<3;i++) {
            VkCommandBufferBeginInfo begin{};
            begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            check(vkBeginCommandBuffer(cmd[i],&begin)==VK_SUCCESS,"begin");
            if(!i) {
                VkBufferCopy a{0,0,sizeof(Row)},b{0,sizeof(Row),16};
                vkCmdCopyBuffer(cmd[i],rigid.data,received.buffer,1,&a);
                vkCmdCopyBuffer(cmd[i],contacts.data,received.buffer,1,&b);
            } else vkCmdFillBuffer(cmd[i],received.buffer,size+4*(i-1),4,guard+i);
            VkMemoryBarrier barrier{};
            barrier.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            barrier.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cmd[i],VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&barrier,0,nullptr,0,nullptr);
            check(vkEndCommandBuffer(cmd[i])==VK_SUCCESS,"end");
        }
    }
    void run(World& w,PxU32 n=3,bool invalid=false,bool small=false,PxU32 waitCount=PX_MAX_U32) {
        marker()[0]=marker()[1]=guard;
        if(waitCount==PX_MAX_U32)
            check(PxReadVulkanScene(*w.scene,*w.ctx,rigid,contacts,n?cmd:nullptr,n),"combined submission");
        else
            check(PxReadVulkanSceneInputs(*w.scene,*w.ctx,rigid,contacts,waitCount?waits:nullptr,waitCount,nullptr,n?cmd:nullptr,n),
                  "combined submission with waits");
        const auto body=*static_cast<Row*>(w.cpu.mapped);
        const auto header=*static_cast<PxVulkanContactHeader*>(stream.mapped);
        check(body.status==(invalid ? 1u<<24 : 0u),"missing rigid device status");
        check(small ? header.status!=0 : header.status==0 && header.pairCount>0,"wrong contact status or count");
        if(!invalid) {
            const auto async=*static_cast<Row*>(w.views.mapped);
            check(!async.status && async.pose.isValid() && body.pose.isValid() && std::abs(body.pose.p.x-w.x)<.0001f &&
                  (async.pose.p-body.pose.p).magnitude()<.0001f && (async.linear-body.linear).magnitude()<.0001f,
                  "stale or misordered publication");
        }
        if(n) {
            check(!std::memcmp(received.mapped,w.cpu.mapped,sizeof(Row)) &&
                  !std::memcmp(static_cast<unsigned char*>(received.mapped)+sizeof(Row),stream.mapped,16),"stale tail copy");
        }
        check(marker()[0]==(n>1 ? guard+1 : guard) && marker()[1]==(n>2 ? guard+2 : guard),"bad tail count");
    }
    void reject(World& w,const PxVulkanRigidRead& r,const PxVulkanContactRead& c,const VkCommandBuffer* commands,PxU32 n) {
        marker()[0]=marker()[1]=guard;
        std::memset(w.cpu.mapped,0x6d,sizeof(Row));
        std::memset(stream.mapped,0x6d,16);
        check(!PxReadVulkanScene(*w.scene,*w.ctx,r,c,commands,n),"accepted invalid input");
        check(marker()[0]==guard && marker()[1]==guard &&
              static_cast<Row*>(w.cpu.mapped)->status==0x6d6d6d6du &&
              static_cast<PxVulkanContactHeader*>(stream.mapped)->status==0x6d6d6d6du,"invalid input published");
    }
    void malformed(World& w) {
        auto r=rigid;auto c=contacts;
        r.statusOffset=VK_WHOLE_SIZE;reject(w,r,c,cmd,3);
        r=rigid;r.signal=w.semaphore;reject(w,r,c,cmd,3);
        r.signal=VK_NULL_HANDLE;r.wait=w.semaphore;reject(w,r,c,cmd,3);
        r=rigid;r.indexBytes=3;reject(w,r,c,cmd,3);
        r=rigid;c.data=w.cpu.buffer;reject(w,r,c,cmd,3);
        c.data=w.ids.buffer;reject(w,r,c,cmd,3);
        c=contacts;c.signal=w.semaphore;reject(w,r,c,cmd,3);
        c.signal=VK_NULL_HANDLE;c.wait=w.semaphore;reject(w,r,c,cmd,3);
        c=contacts;c.dataBytes=15;reject(w,r,c,cmd,3);
        c=contacts;c.byteOffset=4;reject(w,r,c,cmd,3);
        c=contacts;reject(w,r,c,nullptr,1);reject(w,r,c,cmd,4);
        VkCommandBuffer bad[]={cmd[0],VK_NULL_HANDLE,cmd[1]};
        reject(w,r,c,bad,3);bad[1]=cmd[1];reject(w,r,c,bad,3);
        run(w);
        contacts.maxPairs=0;
        run(w,3,false,true);
        *static_cast<PxU32*>(w.ids.mapped)=PX_MAX_U32;
        const auto before=*static_cast<Row*>(w.cpu.mapped);
        run(w,3,true,true);
        contacts.maxPairs=PX_MAX_U32;
        run(w,3,true,false);
        check((before.pose.p-static_cast<Row*>(w.cpu.mapped)->pose.p).isZero(),"bad rigid clobbered pose");
        *static_cast<PxU32*>(w.ids.mapped)=w.actor->getGPUIndex();
        run(w);
    }
    void signal(World& w,PxU32 n) {
        VkSubmitInfo info{};
        info.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.signalSemaphoreCount=n;
        info.pSignalSemaphores=waits;
        check(PxSubmitVulkan(*w.ctx,info)==VK_SUCCESS,"signal batch inputs");
    }
    void external(World& w,PxU32 iteration) {
        const PxU32 n=iteration%3;
        if(n)signal(w,n);
        const VkSemaphore missing[]={waits[0],VK_NULL_HANDLE};
        const VkSemaphore dupe[]={waits[0],waits[0]};
        const auto rejectWait=[&](const VkSemaphore* signals,PxU32 count,const PxVulkanContactRead& request) {
            marker()[0]=guard;
            check(!PxReadVulkanSceneInputs(*w.scene,*w.ctx,rigid,request,signals,count,nullptr,cmd,3),"invalid wait arguments accepted");
            check(marker()[0]==guard,"tail ran on rejected wait");
        };
        if(n==2) {
            rejectWait(nullptr,1,contacts);
            rejectWait(missing+1,1,contacts);
            rejectWait(missing,2,contacts);
            rejectWait(dupe,2,contacts);
            rejectWait(waits,3,contacts);
            auto c=contacts;
            c.wait=waits[0];
            rejectWait(waits,2,c);
            c=contacts;c.signal=w.semaphore;
            rejectWait(waits,2,c);
            c=contacts;c.dataBytes=15;
            rejectWait(waits,2,c);
        }
        // A failed host request consumes neither wait. A successful
        // submission consumes both even when the output capacity is zero.
        const bool small=(iteration&1u)!=0;
        contacts.maxPairs=small ? 0 : PX_MAX_U32;
        run(w,iteration%4,false,small,n);
        contacts.maxPairs=PX_MAX_U32;
        signal(w,2);
        run(w,3,false,false,2);
    }
    ~Batch(){
        if(pool)vkDestroyCommandPool(device,pool,nullptr);
        for(auto& sem:waits) if(sem)vkDestroySemaphore(device,sem,nullptr);
    }
};
// Keep multiple scene producers outstanding and drain in the opposite order.
// Compare the same solved D6 row through asynchronous and batched requests.
struct JointBatch {
    struct Report { PxVec3 force,torque; PxU32 status; };
    static_assert(sizeof(Report)==28,"D6 output layout");
    World world;
    Batch batch;
    PxRigidStatic* floor=nullptr;
    PxD6Joint* drive=nullptr;
    RegressionAllocation indices,values,previous,tail;
    VkCommandBuffer copy=VK_NULL_HANDLE;
    PxVulkanD6Read joint;
    void attach(Host& host) {
        drive=PxD6JointCreate(*host.sdk,nullptr,PxTransform(PxIdentity),world.actor,PxTransform(PxIdentity));
        check(drive,"D6 setup");
        drive->setConstraintFlag(PxConstraintFlag::eDRIVE_LIMITS_ARE_FORCES,true);
        PxD6JointDrive spring(100.f,4.f,5.f,false);
        spring.flags|=PxD6JointDriveFlag::eOUTPUT_FORCE;
        for(unsigned i=0;i<3;i++)drive->setMotion(PxD6Axis::Enum(i),PxD6Motion::eFREE);
        drive->setDrive(PxD6Drive::eY,spring);
        drive->setDrivePosition(PxTransform(world.x,1.95f,0.f),false);
    }
    void setup(Host& host,PxU32 index) {
        world.create(host,index);
        floor=host.sdk->createRigidStatic(PxTransform(world.x,1.958f,0.f));
        check(floor && PxRigidActorExt::createExclusiveShape(*floor,PxBoxGeometry(.5f,.017f,.5f),*host.mat),"support");
        check(world.scene->addActor(*floor),"support insertion");
        attach(host);
        batch.setup(world);
        auto d=PxGetVulkanDevice(*world.ctx);
        check(indices.init(d,4,true) && values.init(d,28,true) && previous.init(d,28,true) && tail.init(d,28,true),"joint data");
        joint.indices=indices.buffer;joint.indexBytes=4;joint.data=values.buffer;joint.dataBytes=28;
        joint.count=1;joint.offsets[0]=0;joint.offsets[1]=12;joint.statusOffset=24;
        VkCommandBufferAllocateInfo bi{};
        bi.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        bi.commandBufferCount=1;bi.commandPool=batch.pool;bi.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        check(vkAllocateCommandBuffers(world.device,&bi,&copy)==VK_SUCCESS,"joint copy");
        VkCommandBufferBeginInfo begin{};
        begin.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vkBeginCommandBuffer(copy,&begin)==VK_SUCCESS,"begin joint copy");
        const VkBufferCopy region={0,0,28};
        vkCmdCopyBuffer(copy,values.buffer,tail.buffer,1,&region);
        check(vkEndCommandBuffer(copy)==VK_SUCCESS,"end joint copy");
    }
    void begin(PxU32 step) {
        world.publish();
        PxU32 id=drive->getGPUIndex();
        check(id!=PX_MAX_U32,"missing joint ID");
        *static_cast<PxU32*>(indices.mapped)=id;
        if((step&1u)==0)batch.signal(world,2);
        else {
            auto r=joint;
            r.data=previous.buffer;r.signal=batch.waits[1];
            check(PxGetVulkanD6JointData(*world.scene,*world.ctx,r),"async D6");
            batch.signal(world,1);
        }
    }
    void collect(Host& host,PxU32 step) {
        const VkCommandBuffer cmds[]={copy,batch.cmd[0],batch.cmd[1]};
        const auto query=[&](const PxVulkanD6Read& d,const PxVulkanContactRead& c,PxU32 waits) {
            return PxReadVulkanSceneInputs(*world.scene,*world.ctx,batch.rigid,c,batch.waits,waits,&d,cmds,3);
        };
        auto c=batch.contacts;
        auto d=joint;
        std::memset(values.mapped,0x6d,28);
        std::memset(tail.mapped,0x6d,28);
        if((step&1u)==0) {
            d.wait=batch.waits[0];check(!query(d,c,2),"D6 per-request wait accepted");
            d=joint;d.signal=world.semaphore;check(!query(d,c,2),"D6 per-request signal accepted");
            d=joint;d.data=batch.rigid.data;check(!query(d,c,2),"D6 and rigid outputs overlap");
            d=joint;d.indices=c.data;check(!query(d,c,2),"D6 indices alias contacts");
            d=joint;d.statusOffset=VK_WHOLE_SIZE;check(!query(d,c,2),"D6 status missing");
            d=joint;d.dataBytes=24;check(!query(d,c,2),"D6 output too small");
            // Rejection follows D6 recording. It cannot commit the map or
            // consume the waits. The immediate retry must use this frame.
            c.dataBytes=12;
            check(!query(joint,c,2),"invalid contact stream accepted");
            check(static_cast<Report*>(values.mapped)->status==0x6d6d6d6du &&
                  static_cast<Report*>(tail.mapped)->status==0x6d6d6d6du,"rejected D6 published");
            c=batch.contacts;
        }
        if(step%3==2)c.maxPairs=0;
        check(query(joint,c,2),"batched D6 with waits");
        auto result=*static_cast<Report*>(values.mapped);
        check(!result.status && std::abs(result.force.y)>.01f && !std::memcmp(values.mapped,tail.mapped,28),"joint or tail lost");
        check((static_cast<PxVulkanContactHeader*>(batch.stream.mapped)->status!=0)==(c.maxPairs==0),"contact status");
        if((step&1u)==0) {
            d=joint;d.data=previous.buffer;
            check(PxGetVulkanD6JointData(*world.scene,*world.ctx,d),"blocking D6");
        }
        check(!std::memcmp(previous.mapped,values.mapped,28),"async or blocking report mismatch");
        *static_cast<PxU32*>(indices.mapped)=PX_MAX_U32;
        check(query(joint,batch.contacts,0) && static_cast<Report*>(tail.mapped)->status==(1u<<24) &&
              !std::memcmp(previous.mapped,values.mapped,24) && !static_cast<Row*>(world.cpu.mapped)->status &&
              !static_cast<PxVulkanContactHeader*>(batch.stream.mapped)->status,"stale joint damaged another stream");
        if(step==6) {
            const auto retired=drive->getGPUIndex();
            PX_RELEASE(drive);
            *static_cast<PxU32*>(indices.mapped)=retired;
            check(query(joint,batch.contacts,0) && static_cast<Report*>(tail.mapped)->status==(1u<<24),"retired D6 was still live");
            attach(host);
            if(drive->getGPUIndex()!=PX_MAX_U32) {
                *static_cast<PxU32*>(indices.mapped)=drive->getGPUIndex();
                check(query(joint,batch.contacts,0),"read replacement D6");
                result=*static_cast<Report*>(tail.mapped);
                check(!result.status && result.force.isZero() && result.torque.isZero(),"old force leaked to replacement D6");
            }
        }
    }
    ~JointBatch(){PX_RELEASE(drive);PX_RELEASE(floor);}
};
void testBatch() {
    Host host;
    host.open();
    for(PxU32 k=0;k<2;k++) {
        World world;
        world.create(host,k);
        struct Support { PxRigidStatic* actor; ~Support(){PX_RELEASE(actor);} };
        Support floor{host.sdk->createRigidStatic(PxTransform(world.x,1.958f,0.f))};
        check(floor.actor && PxRigidActorExt::createExclusiveShape(*floor.actor,PxBoxGeometry(.5f,.017f,.5f),*host.mat),"floor");
        check(world.scene->addActor(*floor.actor),"add floor");
        Batch batch;
        batch.setup(world);
        for(PxU32 i=0;i<16;i++) {
            world.publish();
            batch.run(world,i%4);
            batch.external(world,i);
            if(!i || i==8)batch.malformed(world);
        }
    }
    JointBatch concurrent[4];
    for(PxU32 i=0;i<4;i++)concurrent[i].setup(host,i);
    for(PxU32 step=0;step<16;step++) {
        for(auto& b:concurrent)b.begin(step);
        for(PxU32 i=4;i>0;--i)concurrent[i-1].collect(host,step);
    }
}
