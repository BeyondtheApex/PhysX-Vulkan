// SPDX-License-Identifier: Apache-2.0
#include "SurfaceSimulation.h"
#include <cstring>
namespace physx { namespace vk {
SurfaceSimulation::~SurfaceSimulation()
{
    upload.destroy(ctx.device);
    model.destroy(ctx.device);
    delta.destroy(ctx.device);
    single.work.destroy(ctx.device);
    combined.work.destroy(ctx.device);
    extra.work.destroy(ctx.device);
}
bool SurfaceSimulation::Constraints::build(Context& ctx,VkCommandBuffer cmd,PxU32 n,const SurfaceBatch& batch)
{
    const PxU32 count=batch.count();
    if(!count) return true;
    if(!ends.resize(batch.ends.size())) return false;
    std::memcpy(ends.begin(),batch.ends.begin(),4ull*ends.size());
    const PxU64 bytes=batch.copies?96ull*count+16ull*batch.copies:8ull*count;
    return bytes<=ctx.properties.limits.maxStorageBufferRange && work.create(ctx,bytes,false) &&
           plan.build(cmd,n,count,batch.copies,batch.words.begin(),4ull*batch.words.size(),ends.begin(),ends.size());
}
bool SurfaceSimulation::build(VkCommandBuffer cmd,PxU32 n,const SurfaceTopology& data,PxU32 capacity,Buffer& status)
{
    if(!cmd || !n || vertices || !data.triangles || data.damping.size()!=8ull*(PxU64(data.triangles)+data.pairs) ||
       data.membrane.count()+2ull*data.shared.count()!=data.triangles ||
       data.shared.count()+PxU64(data.bending.count())!=data.pairs) return false;
    if(capacity && !collision.build(cmd,n,data,capacity,status)) return false;
    vertices=n;
    triangles=data.triangles;
    pairs=data.pairs;
    const PxU64 bytes=4ull*data.damping.size();
    if(bytes>ctx.properties.limits.maxStorageBufferRange || 96ull*n>ctx.properties.limits.maxStorageBufferRange ||
       !motion.init() || !damping.init() || !delta.create(ctx,16ull*n,false) ||
       !model.create(ctx,bytes,false) || !upload.create(ctx,bytes,true) ||
       !single.build(ctx,cmd,n,data.membrane) || !combined.build(ctx,cmd,n,data.shared) ||
       !extra.build(ctx,cmd,n,data.bending) || (single.active() && !membrane.init()) ||
       (combined.active() && !shared.init()) || (extra.active() && !bending.init())) return false;
    std::memcpy(upload.mapped,data.damping.begin(),size_t(bytes));
    const VkBufferCopy copy={0,0,bytes};
    vkCmdCopyBuffer(cmd,upload.handle,model.handle,1,&copy);
    return true;
}
void SurfaceSimulation::complete()
{
    collision.complete();
    single.plan.complete();
    combined.plan.complete();
    extra.plan.complete();
    upload.destroy(ctx.device);
}

bool SurfaceSimulation::begin(NpDeformableSurface& actor,VkCommandBuffer cmd,const SurfaceTime& time,PxU32 iterations,PxU32 updates,
                              float filter,Buffer& state,Buffer& status)
{
    const bool tgs=(time.flags&SurfaceTime::Tgs)!=0;
    if(!iterations || !vertices || time.n!=vertices || (tgs && iterations!=time.steps) ||
       !motion.prepare(cmd,time,state,status) || (!tgs && !motion.bounds(updates,status))) return false;
    const float dt=tgs?time.dt/float(iterations):time.dt;
    if(!pins.prepare(cmd,actor,time,state,status)) return false;
    if(single.active() && !membrane.prepare(cmd,single.plan,tgs,dt,state,single.work,status)) return false;
    if(combined.active() && !shared.prepare(cmd,combined.plan,2+PxU32(tgs),dt,state,combined.work,status)) return false;
    if(extra.active() && !bending.prepare(cmd,extra.plan,PxU32(tgs),dt,state,extra.work,status)) return false;
    if(collision.enabled() && !collision.prepare(cmd,state,status,dt,time.offset,filter)) return false;
    if(!damping.prepare(cmd,vertices,triangles,pairs,dt,state,model,delta,status)) return false;
    return true;
}
bool SurfaceSimulation::energy()
{
    for(auto end:single.ends) if(!membrane.partition(end)) return false;
    for(auto end:combined.ends) if(!shared.partition(end)) return false;
    if(combined.active() && !shared.average()) return false;
    for(auto end:extra.ends) if(!bending.partition(end)) return false;
    if(extra.active() && !bending.average()) return false;
    return true;
}
bool SurfaceSimulation::record(NpDeformableSurface& actor,VkCommandBuffer cmd,const SurfaceTime& time,PxU32 iterations,PxU32 updates,
                               PxU32 substeps,float filter,
                               Buffer& state,Buffer& status)
{
    const bool tgs=(time.flags&SurfaceTime::Tgs)!=0;
    if(!begin(actor,cmd,time,iterations,updates,filter,state,status)) return false;
    const PxU32 period=updates?1+(iterations-1)/updates:0;
    for(PxU32 i=0;i<iterations;++i)
    {
        if(tgs && (!motion.advance(period && i%period==0) || !motion.updateHistory() || !motion.bounds(updates,status))) return false;
        if(collision.enabled())
        {
            if(tgs || i==0) collision.update();
            if(!collision.solve(substeps)) return false;
        }
        if(!energy()) return false;
        pins.project(cmd);
        if((tgs || i+1==iterations) && !dampStep()) return false;
    }
    return motion.finalize();
}
} }
