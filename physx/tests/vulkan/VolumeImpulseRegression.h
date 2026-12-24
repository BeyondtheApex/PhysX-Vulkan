// SPDX-License-Identifier: Apache-2.0
#pragma once

// Exercise the production dynamic shader with exact integer contributions.
// Unit mass, identity inertia, a unit lever arm and penetration of 2
// give each active contact a linear and angular increment of +/-1.
// Powers of two keep both the division and its inverse scaling exact.
struct VolumeImpulseChecks : vk::ComputePass
{
    using ComputePass::ComputePass;
    using Word=PxU32;
    static constexpr Word nodes=83,slots=65,sums=nodes+8*slots;
    vk::Buffer model,table,work,contacts;
    ~VolumeImpulseChecks()
    {
        for(auto* b:{&model,&table,&work,&contacts}) b->destroy(device);
    }
    static Word bits(float v)
    {
        Word value;
        std::memcpy(&value,&v,4);
        return value;
    }
    bool run(Word count,Word bodies)
    {
        for(auto* b:{&table,&work,&contacts}) std::memset(b->mapped,0,size_t(b->size));
        Word active=1;
        while(2*active<=count) active*=2;
        bodies=PxMin(active,bodies);
        auto* state=static_cast<Word*>(table.mapped);
        auto* c=static_cast<Word*>(contacts.mapped);
        c[0]=count;
        for(Word j=1;j<=bodies;++j)
        {
            const Word node=nodes-j;
            // ParticleIsland.slang maps an ordinary rigid node to a
            // single slot and marks the link base invalid.
            state[4*node]=j;
            state[4*node+1]=1;
            state[4*node+2]=PX_INVALID_U32;
            const Word a=nodes+8*j;
            state[4*a+3]=bits(1.f);
            for(Word k=0;k<3;++k) state[4*(a+1+k)+k]=bits(1.f);
            c[4*(1+4*count+5*(j-1))+3]=0x80000000u|node;
        }
        for(Word i=0;i<active;++i)
        {
            const Word j=i%bodies;
            // Coprime with each tested length. Include the final lane,
            // and leave empty records among the active contacts.
            const Word index=(count-1+13*i)%count;
            Word* record=c+4*(1+4*index);
            record[1]=2*(1+4*count+5*j);
            record[3]=bits(-4.f);
            record[4]=bits(1.f);
            record[8+j%3]=bits(1.f);
            record[11]=bits(-2.f);
            record[13+(j+1)%3]=bits(1.f);
        }
        if(!begin()) return false;
        bind();
        // VolumeRigid::Push. Use two dispatch rows on large tables.
        const Word dispatchGroups=(count+127)/128,rows=dispatchGroups>1?2u:1u,width=(dispatchGroups+rows-1)/rows;
        Word p[32]={4,1,4,1,0,0,width*128,count,0,0,slots,bits(1.f)};
        p[27]=nodes;
        for(Word stage=1;stage<=2;++stage)
        {
            p[5]=stage;
            vkCmdPushConstants(cmd,pipelineLayout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(p),p);
            vkCmdDispatch(cmd,width,rows,1);
            VkMemoryBarrier b={VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_HOST_BIT,0,1,&b,0,nullptr,0,nullptr);
        }
        if(!finish()) return false;
        const Word error=static_cast<const Word*>(work.mapped)[0];
        if(error)
        {
            std::printf("Volume impulse status=%x count=%u bodies=%u\n",error,count,bodies);
            return false;
        }
        for(Word j=0;j<slots;++j)
        {
            const Word hits=j && j<=bodies?active/bodies:0;
            const Word* actual=state+4*(sums+2*j);
            Word expected[8]={};
            expected[3]=hits;
            if(hits)
            {
                expected[(j-1)%3]=bits(float(hits));
                expected[4+(j+1)%3]=bits(-float(hits));
            }
            if(std::memcmp(actual,expected,sizeof(expected)))
            {
                std::printf("Volume impulse mismatch count %u bodies %u slot %u\n",count,bodies,j);
                return false;
            }
        }
        return true;
    }
    bool check()
    {
        static const Word code[]={
#include "VolumeDynamic.inl"
        };
        if(!create(code,sizeof(code),128,4) || !model.create(ctx,16,true) ||
           !table.create(ctx,16*(sums+2*slots),true) || !work.create(ctx,16*9,true) ||
           !contacts.create(ctx,16*(1+4*4096+5*64),true)) return false;
        for(Word i=0;i<4;++i) static_cast<Word*>(model.mapped)[i]=i;
        const vk::Buffer* buffers[]={&model,&table,&work,&contacts};
        updateBindings(buffers,4);
        for(Word count:{1u,31u,32u,33u,127u,128u,129u,255u,256u,257u,4096u})
            for(Word bodies:{1u,2u,8u,64u})
                if(!run(count,bodies)) return false;
        std::puts("Volume impulses: 44 exact mixed reductions, 1 to 4096 slots, 1 to 64 bodies passed");
        return true;
    }
};
