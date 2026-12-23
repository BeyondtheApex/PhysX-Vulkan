// SPDX-License-Identifier: Apache-2.0
struct BoundsChecks
{
    vk::ParticleBounds bounds;
    vk::ComputePass& owner;
    vk::Buffer banks[7];
    U total=0,different=0,partial=0,frames=0;

    explicit BoundsChecks(vk::ComputePass& pass):bounds(pass.ctx),owner(pass) {}
    ~BoundsChecks() { clear(); }
    void clear() { for(auto& b:banks) b.destroy(owner.device); }

    bool run(std::istream& input)
    {
        using Input=vk::ParticleBounds::Input;
        for(auto size:boundSizes)
        {
            clear();
            BoundCase c(size);
            const U words=10+6*c.tiles;
            const size_t bytes[]={16*c.main.size(),4,4,16*c.diffuse.size(),4,4,4ull*(words+1)};
            for(U i=0;i<7;++i)
                if(!banks[i].create(owner.ctx,bytes[i],true,false,true)) return false;
            std::memcpy(banks[0].mapped,c.main.data(),bytes[0]);
            std::memcpy(banks[3].mapped,c.diffuse.data(),bytes[3]);
            auto wordAt=[&](U i)->U& { return *static_cast<U*>(banks[i].mapped); };
            wordAt(1)=size.count;
            wordAt(4)=size.active;
            wordAt(2)=wordAt(5)=0;
            const Input main={banks[0],banks[1],banks[2],size.count};
            const Input diffuse={banks[3],banks[4],banks[5],size.diffuse};
            auto* output=static_cast<U*>(banks[6].mapped);
            auto record=[&](U mode){
                return bounds.record(owner.cmd,main,size.diffuse?&diffuse:nullptr,mode&1,mode&2,c.distance,banks[6]);
            };
            auto finish=[&](){
                VkMemoryBarrier b={};
                b.sType=VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                b.srcAccessMask=VK_ACCESS_MEMORY_WRITE_BIT;
                b.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(owner.cmd,VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,VK_PIPELINE_STAGE_HOST_BIT,
                                     0,1,&b,0,nullptr,0,nullptr);
                return owner.finish();
            };
            std::vector<U> ref(words-1);
            for(U mode=0;mode<4;++mode)
            {
                if(!input.read(reinterpret_cast<char*>(ref.data()),4*ref.size())) return false;
                std::fill_n(output,words+1,0xa1b2c3d4u);
                if(!owner.begin()) return false;
                banks[6].size-=8;
                if(record(mode)) return false;
                banks[6].size+=8;
                if(bounds.record(owner.cmd,main,nullptr,true,true,-1.f,banks[6]) ||
                   bounds.record(owner.cmd,main,&main,true,true,c.distance,banks[6]) ||
                   !record(mode) || !finish() || output[0] || wordAt(2) || wordAt(5) ||
                   output[words]!=0xa1b2c3d4u) return false;
                for(U i=0;i<words-1;++i)
                {
                    // CUDA emits the final box, all partial boxes, then center.
                    const U at=i<6?1+i:i<words-4?4+i:7+i-(words-4);
                    if(output[at]!=ref[i])
                    {
                        if(at>=10) ++partial;
                        if(different++<8)
                            std::printf("Bounds n=%u mode=%u at=%u %08x vs %08x\n",size.count,mode,at,output[at],ref[i]);
                    }
                    ++total;
                }
                ++frames;
            }
            if(size.count!=129) continue;
            std::vector<U> prior(output+1,output+10);
            auto check=[&](U status) {
                return owner.begin() && record(3) && finish() && wordAt(2)==status && output[0]==status &&
                       std::equal(prior.begin(),prior.end(),output+1);
            };
            wordAt(1)=0;
            if(!check(0)) return false;
            wordAt(1)=size.count+1;
            if(!check(1)) return false;
            wordAt(1)=size.count;
            wordAt(2)=0;
            wordAt(4)=size.diffuse+1;
            if(!check(1)) return false;
            wordAt(4)=size.active;
            wordAt(2)=0;
            wordAt(5)=64;
            if(!check(64)) return false;
            wordAt(5)=wordAt(2)=0;
            auto* positions=static_cast<V*>(banks[0].mapped);
            const V saved=positions[1];
            positions[1].y=INFINITY;
            if(!check(0x40000000)) return false;
            wordAt(2)=0;
            positions[1].y=FLT_MAX;
            if(!check(0x40000000)) return false;
            positions[1]=saved;
            wordAt(2)=0;
            if(!check(0)) return false;
        }
        std::printf("Particle bounds: %u cases, %u/%u words differ (%u partial), invalid inputs and recovery passed\n",
                    frames,different,total,partial);
        return frames && !different;
    }
};
