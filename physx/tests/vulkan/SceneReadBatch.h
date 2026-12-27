// SPDX-License-Identifier: Apache-2.0
// Included from SceneReadInspection.cpp to share the Direct scene fixture.
struct Batch {
    RegressionAllocation stream,received;
    VkDevice device=VK_NULL_HANDLE;
    VkCommandPool pool=VK_NULL_HANDLE;
    VkCommandBuffer cmd[3]{};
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
    void run(World& w,PxU32 n=3,bool invalid=false,bool small=false) {
        marker()[0]=marker()[1]=guard;
        check(PxReadVulkanScene(*w.scene,*w.ctx,rigid,contacts,n?cmd:nullptr,n),"combined submission");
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
    ~Batch(){if(pool)vkDestroyCommandPool(device,pool,nullptr);}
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
            if(!i || i==8)batch.malformed(world);
        }
    }
}
