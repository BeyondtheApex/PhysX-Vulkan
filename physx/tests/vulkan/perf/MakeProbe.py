# SPDX-License-Identifier: Apache-2.0
"""Make a separate, non-distributable diagnostic source tree for pipeline statistics."""
import argparse
from pathlib import Path
import subprocess
import zipfile


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[4]
    folder=args.directory.resolve()
    folder.mkdir(parents=True)
    revision=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()
    archive=folder/(revision+'.zip')
    subprocess.run(['git','-C',root,'archive','-o',archive,revision,'physx'],check=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder/'engine')
    src=folder/'engine/physx/source/vulkan'
    def edit(name,old,new):
        p=src/name
        content=p.read_text('utf8')
        if content.count(old)!=1:
            raise ValueError('Unexpected source '+name)
        p.write_text(content.replace(old,new),encoding='utf8')

    edit('Context.cpp','    di.pNext=&timeline;', '''    di.pNext=&timeline;
    VkPhysicalDeviceFeatures available={},enabled={};
    vkGetPhysicalDeviceFeatures(physical,&available);
    if(!available.pipelineStatisticsQuery) return false;
    enabled.pipelineStatisticsQuery=VK_TRUE;
    di.pEnabledFeatures=&enabled;''')
    edit('ComputePass.cpp','    timed=false;','    timed=false;\n    if(ctx.profiling && ctx.owner) return false;')
    edit('ComputePass.h','    bool timed = false;', '''    bool timed = false;
    VkQueryPool invocations = VK_NULL_HANDLE;''')
    edit('ComputePass.cpp','#include <chrono>','#include <chrono>\n#include <cstdio>')
    edit('ComputePass.cpp','    if(timer) vkDestroyQueryPool','''    if(invocations) vkDestroyQueryPool(device,invocations,NULL);
    if(timer) vkDestroyQueryPool''')
    edit('ComputePass.cpp','            timed=true;', '''            if(!invocations)
            {
                VkQueryPoolCreateInfo stats={};
                stats.sType=VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                stats.queryType=VK_QUERY_TYPE_PIPELINE_STATISTICS;
                stats.queryCount=1;
                stats.pipelineStatistics=VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT;
                if(!checkedOutput(vkCreateQueryPool(device,&stats,NULL,&invocations),invocations,"statistics query")) return false;
            }
            vkCmdResetQueryPool(cmd,invocations,0,1);
            vkCmdBeginQuery(cmd,invocations,0,0);
            timed=true;''')
    edit('ComputePass.cpp','    if(timed) vkCmdWriteTimestamp','    if(timed) vkCmdEndQuery(cmd,invocations,0);\n    if(timed) vkCmdWriteTimestamp')
    edit('ComputePass.cpp','    ++ctx.stats.submissions;', '''    if(measured)
    {
        PxU64 count=0;
        if(vkGetQueryPoolResults(device,invocations,0,1,sizeof(count),&count,
                                 sizeof(count),VK_QUERY_RESULT_64_BIT)!=VK_SUCCESS) return false;
        std::printf("BATCH %llu %llu %llu %u %.9g\\n",ticks[0],ticks[1],count,
            ctx.capabilities.timestampValidBits,ctx.capabilities.timestampPeriod);
    }
    ++ctx.stats.submissions;''')
    print('Diagnostic sources only:',folder,revision)


if __name__=='__main__':
    main()
