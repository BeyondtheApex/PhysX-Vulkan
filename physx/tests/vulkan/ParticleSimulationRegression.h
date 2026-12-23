// SPDX-License-Identifier: Apache-2.0
struct ResidentChecks : ParticleUsers
{
    vk::Buffer boundary;
    vk::ParticleSimulation simulation;
    explicit ResidentChecks(vk::Context& context):ParticleUsers(context),simulation(context) {}
    ~ResidentChecks() { boundary.destroy(ctx.device); }

    bool run(vk::ParticlePredict& pass,vk::ParticleDensity& density,const Case& first)
    {
        Case c(first.n,first.mode);
        const U n=c.n;
        if(!setup(c) || !boundary.create(ctx,4*n,true)) return false;
        std::memcpy(boundary.mapped,c.fluid.data()+4+4*groups+7*n,4*n);
        vk::ParticleStep step={
            {n,groups,materials,stride,c.x(),c.y(),c.z(),c.mode,c.gravity.x,c.gravity.y,c.gravity.z,c.dt,c.cell},
            {c.radius(),c.restOffset(),c.restDensity(),c.surfaceScale(),c.spiky1(),c.spiky2(),
             c.lambda(),c.boundary(),c.potentials() && c.enableDiffuse(),c.disabled()},
            {c.step(),c.coefficient(),c.relaxation(),c.iterations(),false},
            {c.step(),c.maxVelocity(),c.mixing(),c.epsilon(),c.locks(),c.steps()},
            c.limit(),.0625f,c.meta.data()+1+n,c.meta.data()+1+n+groups,&boundary
        };
        if(!c.mode && !boundFrame(pass,step,c,first)) return false;
        U status=0;
        auto record=[&]() { return simulation.record(pass.cmd,step,slices,4); };
        auto submit=[&](U expected) {
            if(!pass.begin() || !record() || record()) return false;
            const bool done=pass.finish();
            const bool success=simulation.complete(done,status);
            return done && success==(expected==0) && status==expected;
        };
        if(!pass.begin() || !record() || simulation.complete(false,status) || simulation.committed()) return false;
        if(!submit(0) || !published(first,simulation.committed())) return false;
        auto* committed=simulation.committed();
        auto* phase=static_cast<U*>(slices[2].phases.mapped);
        const U saved=*phase;
        *phase=groups;
        slices[2].flags=4;
        if(!submit(4) || simulation.committed()!=committed || *phase!=groups) return false;
        *phase=saved;
        if(!published(first,committed)) return false;
        slices[2].flags=0;
        // Discard an unflagged user change. The retry must pick up the
        // successful first frame, even after a rejected GPU update.
        std::memset(slices[2].velocities.mapped,0xff,16*slices[2].count);
        Case second(n,c.mode);
        second.state=first.state;
        if(!Batch(pass,density).execute(second,Batch::Frame) || second.fluid[0] ||
           !submit(0) || simulation.committed()==committed || !published(second,simulation.committed())) return false;
        if(!pass.begin()) return false;
        step.grid.capacity=0xffffffff;
        if(record()) return false;
        step.grid.capacity=n;
        const auto* accepted=simulation.committed();
        if(!simulation.record(pass.cmd,step,nullptr,0)) return false;
        if(!simulation.complete(pass.finish(),status) || simulation.committed()->count()) return false;
        return published(second,accepted);
    }
};
