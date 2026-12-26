// SPDX-License-Identifier: Apache-2.0
#include "SurfacePlan.h"
#include <cstring>
#include <cmath>
namespace physx { namespace vk {
SurfacePlan::~SurfacePlan()
{
    upload.destroy(ctx.device);
    model.destroy(ctx.device);
    ctx.release();
}
namespace {
float value(PxU32 word)
{
    float f;
    std::memcpy(&f,&word,4);
    return f;
}
bool material(const PxU32* m)
{
    const float young=value(m[0]),poisson=value(m[1]),thickness=value(m[2]);
    return std::isfinite(young) && young>=0 && poisson>=0 && poisson<.5f &&
           std::isfinite(thickness) && thickness>=0;
}
bool validateAndPack(PxU32* data,PxU32 n,PxU32 count,PxU32 copies,const PxArray<PxU32>& ends)
{
    PxArray<PxU32> last;
    if(!copies)
    {
        if(!last.resize(n,0)) return false;
        PxU32 i=0;
        for(PxU32 end:ends) for(;i<end;++i)
        {
            for(PxU32 j=0;j<3;++j)
            {
                const PxU32 vertex=data[4*i+j];
                if(vertex>=n || last[vertex]==end) return false;
                last[vertex]=end;
            }
            for(PxU32 j=0;j<4;++j) if(!std::isfinite(value(data[4*(count+i)+j]))) return false;
            if(!material(data+4*(2*count+i))) return false;
        }
        return true;
    }
    const auto* prefix=data+28*count;
    if(copies>4*count || prefix[n-1]!=copies) return false;
    for(PxU32 i=1;i<n;++i) if(prefix[i]<prefix[i-1]) return false;

    // One unique writer per output. Earlier partitions alone may forward
    // a vertex into a later solve. Otherwise it must reach its own reduction.
    const PxU32 base=4*count;
    PxArray<PxU8> written;
    if(!written.resize(base+copies,0)) return false;
    PxU32 i=0,terminals=0;
    for(PxU32 end:ends) for(;i<end;++i)
    {
        PxU32 routes[4];
        for(PxU32 j=0;j<4;++j)
        {
            const PxU32 v=data[4*i+j],out=data[base+4*i+j];
            if(v>=n || out>=base+copies || written[out]) return false;
            written[out]=1;
            const PxU32 start=v?prefix[v-1]:0;
            if(prefix[v]==start) return false;
            // A source is either the original vertex or a single predecessor
            // from a strictly earlier partition. Count is bounded by the
            // 112-byte pair layout and maxStorageBufferRange, so 4*count
            // leaves the high bit free. Mass itself remains dynamic.
            routes[j]=(prefix[v]-start) | (written[i+count*j]?0x80000000u:0u);
            if(out<base)
            {
                const PxU32 next=out%count,slot=out/count;
                if(next<end || data[4*next+slot]!=v) return false;
            }
            else
            {
                if(out-base<start || out-base>=prefix[v]) return false;
                ++terminals;
            }
        }
        for(PxU32 j=2;j<=4;++j) for(PxU32 k=0;k<4;++k)
            if(!std::isfinite(value(data[4*(j*count+i)+k]))) return false;
        if(!material(data+4*(5*count+i)) || !material(data+4*(6*count+i))) return false;
        // Only repurpose padding in the private staged shell model after
        // checking the original fields. Keep the separate damping data intact.
        data[4*(2*count+i)+3]=routes[0];
        for(PxU32 k=1;k<4;++k) data[4*(4*count+i)+k]=routes[k];
    }
    return terminals==copies;
}
}

bool SurfacePlan::build(VkCommandBuffer commands,PxU32 n,PxU32 count,PxU32 numCopies,const void* data,
                        PxU64 bytes,const PxU32* boundaries,PxU32 length)
{
    if(model.handle || !commands || !data || !n || !count || !boundaries || !length || length>count ||
       n>ctx.properties.limits.maxStorageBufferRange/48 || bytes>ctx.properties.limits.maxStorageBufferRange ||
       bytes!=(numCopies?112ull*count+4ull*n:48ull*count) || boundaries[length-1]!=count) return false;
    if(!ends.resize(length,0)) return false;
    PxU32 start=0;
    for(PxU32 i=0;i<length;++i)
    {
        if(boundaries[i]<=start || boundaries[i]>count) return false;
        ends[i]=start=boundaries[i];
    }
    // Validation below walks the staged partition graph, including
    // non-sequential successor and prefix reads. Prefer cached coherent
    // memory for that CPU pass. The solver still uses the device copy.
    if(!upload.create(ctx,bytes,true,false,true)) return false;
    std::memcpy(upload.mapped,data,size_t(bytes));
    if(!validateAndPack(static_cast<PxU32*>(upload.mapped),n,count,numCopies,ends) ||
       !model.create(ctx,bytes,false))
    {
        upload.destroy(ctx.device);
        return false;
    }
    vertices=n;
    units=count;
    copies=numCopies;
    const VkBufferCopy copy={0,0,bytes};
    vkCmdCopyBuffer(commands,upload.handle,model.handle,1,&copy);
    return true;
}
} }
