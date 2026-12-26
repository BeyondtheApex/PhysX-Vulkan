# SPDX-License-Identifier: Apache-2.0
"""Read Nsight Systems SQLite or Vulkan API Dump JSON. Keep diagnostics separate from time trials."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import statistics


def process_output(path):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        return '\n'.join(r[0] for r in db.execute(
            'SELECT value FROM ProcessStreams JOIN StringIds ON contentId=id ORDER BY ProcessStreams.rowid')
            if r[0]).encode('utf8')


def trace_sqlite(path):
    db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
    tables={r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if 'VULKAN_API' not in tables:
        kernels=db.execute("""select value,count(*),sum(end-start)/1000.,max(registersPerThread),
                max(staticSharedMemory+dynamicSharedMemory)
                from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on shortName=StringIds.id
                group by value order by sum(end-start) desc""").fetchall()
        copies=db.execute("select copyKind,count(*),sum(bytes),sum(end-start)/1000. from CUPTI_ACTIVITY_KIND_MEMCPY group by copyKind").fetchall()
        return dict(kernel_columns=['name','calls','sum_us','max_registers_per_thread','max_shared_B'],
                    kernels=kernels,copy_columns=['kind','calls','bytes','sum_us'],copies=copies)
    times=defaultdict(list)
    for name,start,end in db.execute("select value,start,end from VULKAN_API join StringIds on nameId=StringIds.id order by start"):
        times[name].append((start,end))
    result={name:dict(n=len(spans),sum_us=sum(b-a for a,b in spans)/1000) for name,spans in times.items()}
    workloads=(db.execute("select start,end,correlationId from VULKAN_WORKLOAD order by start").fetchall()
               if 'VULKAN_WORKLOAD' in tables else [])
    # Include only consecutive queue records. Gaps outside traced ranges have unknown utilization.
    gaps=[(c-b)/1000 for (_,b,i),(c,_,j) in zip(workloads,workloads[1:]) if i+1==j and c>=b]
    submits=sorted(times['vkQueueSubmit']+times['vkQueueSubmit2'])
    waits=times['vkWaitForFences']
    cpu=[(s-w[1])/1000 for w,(s,_) in zip(waits,submits[1:]) if s>=w[1]]
    def summary(x):
        return dict(n=len(x),median_us=statistics.median(x),total_us=sum(x)) if x else None
    return dict(apis=result, workload_records=len(workloads),observed_queue_gaps=summary(gaps),
                wait_return_to_next_submit=summary(cpu) if len(waits)==len(submits) else None,
                batch_coverage=len(workloads)/len(submits) if submits else None)


def api_dump(path):
    calls=json.loads(path.read_text('utf8'))
    api=Counter()
    live={}
    mapped=set()
    buffers={}
    types=Counter()
    peak=0
    commands={}
    batches=[]
    def named(items):
        return {a['name']:a for a in items}
    for frame in calls:
        for c in frame['apiCalls']:
            name=c['name']
            api[name]+=1
            a=named(c.get('args',[]))
            def value(k):
                return a[k]['value']
            if name=='vkAllocateMemory' and c['returnValue']=='VK_SUCCESS':
                info=named(a['pAllocateInfo']['members'])
                size=int(info['allocationSize']['value'])
                live[value('pMemory')]=size
                types[info['memoryTypeIndex']['value']]+=size
                peak=max(peak,sum(live.values()))
            if name=='vkFreeMemory':
                live.pop(value('memory'),None)
            if name=='vkMapMemory':
                mapped.add(value('memory'))
            if name=='vkUnmapMemory':
                mapped.discard(value('memory'))
            if name=='vkBindBufferMemory':
                buffers[value('buffer')]=value('memory')
            if name=='vkBeginCommandBuffer':
                commands[value('commandBuffer')]=Counter()
            if name.startswith('vkCmd'):
                record=commands[value('commandBuffer')]
                record[name]+=1
                if name=='vkCmdDispatch':
                    groups=1
                    for axis in 'XYZ':
                        groups*=int(value('groupCount'+axis))
                    record['groups']+=groups
                    if groups==1:
                        record['one_group_dispatches']+=1
                if name=='vkCmdCopyBuffer':
                    direction=''.join('M' if buffers[value(k)] in mapped else 'D' for k in ('srcBuffer','dstBuffer'))
                    for region in a['pRegions']['elements']:
                        record['copy_'+direction+'_B']+=int(named(region['members'])['size']['value'])
            if name in ('vkQueueSubmit','vkQueueSubmit2'):
                batch=Counter()
                for submit in a['pSubmits']['elements']:
                    s=named(submit['members'])
                    if name=='vkQueueSubmit':
                        for b in s['pCommandBuffers'].get('elements',[]):
                            batch.update(commands[b['value']])
                    else:
                        for b in s['pCommandBufferInfos'].get('elements',[]):
                            batch.update(commands[named(b['members'])['commandBuffer']['value']])
                batches.append(batch)
    return dict(api=api,total_recorded_per_submission=sum(batches,Counter()),batches=batches,
                peak_allocated_B=peak,unfreed_B=sum(live.values()),total_allocated_by_memory_type_B=types)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    args=parser.parse_args()
    print(json.dumps((trace_sqlite if args.path.suffix=='.sqlite' else api_dump)(args.path),indent=2))
