// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "SDFTextureSamples.h"

namespace volumeTexture {
struct FilterPass : vk::ComputePass
{
    vk::Buffer source,result;
    using ComputePass::ComputePass;
    ~FilterPass() { result.destroy(device); source.destroy(device); }

    bool compare(const std::string& path)
    {
        static const PxU32 code[]={
#include "SDFTexture.inl"
        };
        if(!create(code,sizeof(code),4,2) || !source.create(ctx,count*sizeof(Sample),true) ||
           !result.create(ctx,count*sizeof(float),true)) return false;
        const vk::Buffer* list[]={&source,&result};
        updateBindings(list,2);
        std::ifstream file(path.substr(0,path.find_last_of("/\\")+1)+"sdf-texture-v1.ref",std::ios::binary);
        std::vector<float> ref(count);
        PxU32 failures=0;
        float peak=0;
        for(unsigned batch=0;batch<batches;batch++)
        {
            if(!file.read(reinterpret_cast<char*>(ref.data()),count*sizeof(float))) return false;
            generate(static_cast<Sample*>(source.mapped),batch);
            if(!begin()) return false;
            bind();
            vkCmdDispatch(cmd,count/64,1,1);
            VkMemoryBarrier bar={VK_STRUCTURE_TYPE_MEMORY_BARRIER,nullptr,VK_ACCESS_SHADER_WRITE_BIT,VK_ACCESS_HOST_READ_BIT};
            vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,
                                 1,&bar,0,nullptr,0,nullptr);
            if(!finish()) return false;
            const auto* data=static_cast<const float*>(result.mapped);
            for(unsigned i=0;i<count;i++)
            {
                const float diff=PxAbs(ref[i]-data[i]);
                if(!PxIsFinite(diff)) return false;
                if(diff!=0) failures++;
                peak=PxMax(peak,diff);
            }
        }
        if(file.peek()!=std::char_traits<char>::eof() || file.bad()) return false;
        std::printf("SDF linear texture: %u/%u differences, max %.9g\n",failures,count*batches,peak);
        return failures==0;
    }
};
}
