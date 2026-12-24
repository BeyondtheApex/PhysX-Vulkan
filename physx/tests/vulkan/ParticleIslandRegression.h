// SPDX-License-Identifier: Apache-2.0
// A full solver frame with sparse node IDs. Keep the pose and velocity
// resident for all eight steps, including between separate submissions.
struct IslandFixture
{
    static constexpr U capacity=13,node=11;
    vk::TgsBodies solver;
    vk::ParticleIsland island;
    vk::Buffer scene,frames,vel,refs,active,bodies,status,leaves;
    explicit IslandFixture(vk::Context& c):solver(c),island(c) {}
    ~IslandFixture()
    {
        for(auto* b:{&scene,&frames,&vel,&refs,&active,&bodies,&status,&leaves}) b->destroy(solver.device);
    }
    vk::TgsBodySim& body() { return static_cast<vk::TgsBodySim*>(scene.mapped)[node]; }
    bool init()
    {
        auto make=[&](vk::Buffer& b,PxU64 bytes) { return b.create(solver.ctx,bytes,true); };
        return solver.init() && make(scene,vk::FrameStream::bytes(capacity,2)) &&
               make(frames,2*sizeof(vk::TgsPrepBody)) && make(vel,102*16) && make(refs,4) &&
               make(active,8) && make(bodies,2*sizeof(vk::TgsBodyData)) && make(status,4) && make(leaves,64);
    }
    void reset(bool spin)
    {
        std::memset(scene.mapped,0,scene.size);
        std::memset(frames.mapped,0,frames.size);
        std::memset(active.mapped,0,active.size);
        std::memset(refs.mapped,255,refs.size);
        auto* slots=reinterpret_cast<vk::TgsBodySlot*>(static_cast<U*>(scene.mapped)+68*capacity);
        slots[0].node=0xffffffffu;
        slots[1].node=node;
        slots[1].wakeCounter=1;
        auto& b=body();
        b.linearMass.w=1;
        b.rotation.w=1;
        b.inverseInertiaThreshold={1,1,1,1.e10f};
        b.limitsDamping={1.e10f,1.e10f,0,0};
        b.sleepAngularScale.w=1;
        if(spin)
        {
            b.inverseInertiaThreshold={.25f,1,4,1.e10f};
            b.linearMass={.125f,.0625f,-.25f,1};
            b.angularClamp={.0625f,-.125f,.1875f,0};
        }
    }
    bool record(vk::ParticleBindings& bindings,const vk::ParticleStep& step,bool dynamic,bool tgs)
    {
        const auto cmd=solver.cmd;
        if(dynamic)
        {
            const PxU64 offset=sizeof(vk::TgsBodySim)*node;
            const VkBufferCopy pose[]={{offset+offsetof(vk::TgsBodySim,position),0,12},
                                        {offset+offsetof(vk::TgsBodySim,rotation),16,16}};
            vk::particleEventBarrier(cmd);
            vkCmdCopyBuffer(cmd,scene.handle,step.primitives->shapes.handle,2,pose);
            vk::particleEventBarrier(cmd);
        }
        const vk::AverageParams p={1,1,0,1,0,96,1};
        const bool forces=(step.grid.flags&vk::ParticleGrid::eFORCES_EACH_ITERATION)!=0;
        const vk::FrameStream frame={scene,frames,capacity,.0625f,forces,false,true,true,!tgs};
        const vk::ParticleBatch::Entry entry={bindings,step,0};
        return solver.initialize(p,vel,refs,active,bodies,status,{step.grid.gx,step.grid.gy,step.grid.gz,step.iterations.dt},
                                 16.f,nullptr,nullptr,&frame) &&
               island.record(solver,leaves,&entry,1,4,1,forces);
    }
};
