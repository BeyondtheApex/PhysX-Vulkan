// SPDX-License-Identifier: Apache-2.0
// Included from SceneReadInspection.cpp. Prefix and tail emit different markers.
struct Completion {
    VkDevice device=VK_NULL_HANDLE;
    VkSemaphore timeline=VK_NULL_HANDLE;
    uint64_t value=(uint64_t(1)<<32)+17;
    void create(VkDevice d) {
        device=d;
        VkSemaphoreTypeCreateInfo type{};
        type.sType=VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        type.semaphoreType=VK_SEMAPHORE_TYPE_TIMELINE;
        type.initialValue=value;
        VkSemaphoreCreateInfo info{};
        info.sType=VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        info.pNext=&type;
        check(vkCreateSemaphore(device,&info,nullptr,&timeline)==VK_SUCCESS,"create timeline");
    }
    uint64_t current() const {
        uint64_t actual=0;
        check(vkGetSemaphoreCounterValue(device,timeline,&actual)==VK_SUCCESS,"query timeline");
        return actual;
    }
    void wait() {
        VkSemaphoreWaitInfo input{};
        input.sType=VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        input.semaphoreCount=1;
        input.pSemaphores=&timeline;
        input.pValues=&value;
        check(vkWaitSemaphores(device,&input,UINT64_C(10000000000))==VK_SUCCESS && current()==value,"wait timeline");
    }
    ~Completion() {
        if(device) vkDeviceWaitIdle(device); // Also retire any commands on assertion failure.
        if(timeline) vkDestroySemaphore(device,timeline,nullptr);
    }
};

bool testSceneTimeline() {
    Host host;
    host.open();
    if(!(PxGetVulkanDeviceCapabilities(*host.gpu).enabledFeatures&PxVulkanDeviceFeature::eTIMELINE_SEMAPHORE))
        return false;
    for(PxU32 solver=0;solver<2;++solver) {
        JointBatch j;
        j.setup(host,solver);
        auto& w=j.world;
        auto& b=j.batch;
        Completion done;
        done.create(w.device);
        j.begin(0);
        VkCommandBuffer tail[]={j.copy,b.cmd[0],b.cmd[2]};
        PxVulkanSceneReadSubmission all;
        all.timeline=done.timeline;
        all.value=done.value+1;
        all.waitCount=2;
        all.waits=b.waits;
        all.contacts=&b.contacts;
        all.joints=&j.joint;
        all.prefix=b.cmd[1];
        all.after=tail;
        all.count=3;
        b.marker()[0]=b.marker()[1]=Batch::guard;
        const auto submit=[&](const PxVulkanSceneReadSubmission& sub) {
            return PxReadVulkanSceneBatch(*w.scene,*w.ctx,b.rigid,sub);
        };
        const auto reject=[&](const PxVulkanSceneReadSubmission& sub) {
            check(!submit(sub) && done.current()==done.value &&
                  b.marker()[0]==Batch::guard && b.marker()[1]==Batch::guard,
                  "host rejection signalled, executed, or accepted");
        };
        auto invalid=all;
        invalid.prefix=tail[0];reject(invalid);
        invalid=all;invalid.value=0;reject(invalid);
        invalid=all;invalid.timeline=VK_NULL_HANDLE;reject(invalid);
        invalid=all;invalid.asynchronous=true;reject(invalid);
        invalid=all;invalid.contacts=nullptr;reject(invalid);
        const VkSemaphore waits[]={done.timeline,b.waits[1]};
        invalid=all;invalid.waits=waits;reject(invalid);
        invalid=all;invalid.timeline=VK_NULL_HANDLE;invalid.value=0;
        invalid.contacts=nullptr;invalid.joints=nullptr;invalid.asynchronous=true;reject(invalid);
        // Maximum batch: prefix, three producers, three consumers, two binary
        // inputs and one borrowed timeline signal beyond 32 bits.
        check(submit(all),"blocking timeline batch");
        ++done.value;
        check(done.current()==done.value,"blocking call returned without signal");
        check(!static_cast<Row*>(w.cpu.mapped)->status &&
              !static_cast<PxVulkanContactHeader*>(b.stream.mapped)->status &&
              !static_cast<JointBatch::Report*>(j.values.mapped)->status &&
              std::abs(static_cast<JointBatch::Report*>(j.values.mapped)->force.y)>.01f,
              "invalid batch status");
        check(!std::memcmp(w.cpu.mapped,b.received.mapped,sizeof(Row)) &&
              !std::memcmp(j.tail.mapped,j.values.mapped,sizeof(JointBatch::Report)) &&
              b.marker()[0]==Batch::guard+1 && b.marker()[1]==Batch::guard+2,
              "prefix or tail missing");
        for(unsigned i=0;i<4;++i) {
            const bool stale=i==1;
            const auto id=w.actor->getGPUIndex();
            *static_cast<PxU32*>(w.ids.mapped)=stale ? PX_MAX_U32 : id;
            b.marker()[0]=b.marker()[1]=Batch::guard;
            auto one=all;
            one.value=++done.value;
            one.joints=nullptr;
            one.contacts=nullptr;
            one.asynchronous=i!=2;
            one.waitCount=i%3;
            if(one.waitCount) b.signal(w,one.waitCount);
            one.after=tail+2;
            one.count=1;
            const auto before=*static_cast<const Row*>(w.cpu.mapped);
            check(submit(one),"standalone timeline read");
            if(!one.asynchronous)check(done.current()==done.value,"missing blocking signal");
            if(i==0) {
                auto inspect=w.query;
                inspect.data=w.views.buffer;
                check(PxGetVulkanRigidDynamicData(*w.scene,*w.ctx,inspect),"blocking inspection");
            }
            if(i==3) {
                // Destroy the scene with a potentially outstanding read. All
                // external buffers, commands and semaphores remain live.
                PX_RELEASE(j.drive);
                PX_RELEASE(j.floor);
                PX_RELEASE(w.actor);
                PX_RELEASE(w.scene);
            }
            done.wait();
            const auto body=*static_cast<const Row*>(w.cpu.mapped);
            check(body.status==(stale ? 1u<<24 : 0u),"wrong standalone status");
            check(stale ? !std::memcmp(&body,&before,offsetof(Row,status)) :
                  body.pose.isValid() && std::abs(body.pose.p.x-w.x)<.0001f,
                  "wrong standalone result");
            check(b.marker()[0]==Batch::guard+1 && b.marker()[1]==Batch::guard+2,
                  "timeline signalled before command markers");
        }
    }
    return true;
}
