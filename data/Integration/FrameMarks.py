# SPDX-License-Identifier: Apache-2.0
"""Add NVTX frame boundaries to isolated clients or read their Nsight Systems exports.

These clients generate diagnostics only. Never copy them into a timing kit.
The optional NVTX 3 header is used for the diagnostic build and is not an SDK dependency.
"""
import argparse
import collections
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess

PERF = Path(__file__).resolve().parents[2] / 'physx/tests/vulkan/perf'
MARK = '''        char frameLabel[48];
        std::snprintf(frameLabel,sizeof(frameLabel),"physx.frame.%u",unsigned(times.size()));
        nvtxRangePushA(frameLabel);
'''


def replace(text, find, replacement):
    if text.count(find) != 1:
        raise ValueError('ambiguous instrumentation point '+repr(find))
    return text.replace(find, replacement)


def build(args):
    headers = args.nvtx.resolve()
    if not (headers/'nvToolsExt.h').is_file():
        raise ValueError('pass the nvtx3 include directory')
    if args.cuda and not args.sdk:
        raise ValueError('pass the original --sdk physx path for CUDA')
    sdk = (args.sdk or PERF.parents[2]).resolve()
    libs = (args.build/'lib/bin/win.x86_64.vc143.md/release').resolve()
    flags = ['/DTEST_CUDA'] if args.cuda else [
        '/DDISABLE_CUDA_PHYSX', '/DPX_SUPPORT_VULKAN_PHYSX=1',
        '/I'+os.environ['VULKAN_SDK']+'/Include', os.environ['VULKAN_SDK']+'/Lib/vulkan-1.lib']
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    source = (PERF/'Bench.h').read_text('utf8')
    source = replace(source, '#include <windows.h>', '#include <windows.h>\n#include <nvToolsExt.h>')
    before = '        cpu.push_back(cpuTicks());'
    after = '        times.push_back(std::chrono::duration<double,std::micro>(finish-start).count());'
    clients = ['DirectBench', 'MixedBench', 'FluidBench']
    includes, link = [], []
    enter, begin, end = '', '', ''
    if args.rigid:
        clients = ['RigidBench']
        home = Path(__file__).parent/'Host'
        inputs = args.rigid.resolve()
        includes = ['/I'+str(inputs), '/I'+str(home), '/Zi']
        link = ['/DEBUG:FULL', '/OPT:REF', '/OPT:ICF']
        source = replace(source, '#include <nvToolsExt.h>', '#include <nvToolsExt.h>\n#include "JointSampler.h"')
        source = replace(source, '    using Clock=', '    cpuTrace::Probe probe;\n    using Clock=')
        enter = ('        if(times.size()==options.warmup && !probe.start("cpu.tsv",1500,60000))'
                 ' std::abort();\n')
        begin = '        if(times.size()>=options.warmup) probe.mark(unsigned(times.size()),0);\n'
        end = '\n        if(times.size()>options.warmup) probe.mark(unsigned(times.size()-1),1);'
        guard = '        if(times.size()!=o.warmup'
        source = replace(source, guard, '        if(!probe.stop()) std::abort();\n'+guard)
    source = replace(source, before, enter+MARK+begin+before)
    source = replace(source, after, after+end+'\n        nvtxRangePop();')
    (out/'Bench.h').write_bytes(source.encode('utf8'))
    for client in clients:
        name = client+'.cpp'
        original = ((inputs if args.rigid else PERF)/name).read_bytes()
        if original.count(b'#include "Bench.h"') != 1:
            raise ValueError(name)
        if client == 'DirectBench':
            # Also log the actual host memory flags for the non-preferring
            # mode. This is the existing setup message, outside frame ranges.
            original = replace(original, b'if(cached) std::printf("Readback flags=',
                               b'std::printf("Readback flags=')
        (out/name).write_bytes(original)
        if client == 'FluidBench':
            subprocess.run(['git', 'apply', '--no-index', '-p5', PERF/'boundary/FluidBoundary.patch'],
                           cwd=out, check=True)
        subprocess.run(['cl.exe', '/nologo', '/utf-8', '/EHsc', '/MD', '/O2', '/std:c++17',
                        '/W4', '/WX', '/DNDEBUG', '/I'+str(sdk/'include'), '/I'+str(PERF.parent),
                        *includes, '/I'+str(PERF), '/external:I'+str(headers), '/external:W0', *flags, name,
                        '/Fe'+client+'.exe', '/link', *link, '/LIBPATH:'+str(libs), 'PhysX_64.lib',
                        'PhysXFoundation_64.lib', 'PhysXCommon_64.lib', 'PhysXCooking_64.lib',
                        'PhysXExtensions_static_64.lib'], cwd=out, check=True)


def union_ns(intervals):
    total, last = 0, None
    for a, b in sorted(intervals):
        if last is None:
            last = a
        total += max(0, b-max(last, a))
        last = max(last, b)
    return total


def setup_pipelines(db):
    """Retain API durations before frame zero without guessing shader names."""
    starts = db.execute("""select start from NVTX_EVENTS n left join StringIds s on n.textId=s.id
                           where coalesce(text,s.value)='physx.frame.0'""").fetchall()
    if len(starts) != 1:
        raise ValueError('expected one first frame')
    origin = starts[0][0]
    calls = db.execute("""select start,end from VULKAN_API a join StringIds s on s.id=a.nameId
                          where value='vkCreateComputePipelines' order by start,a.rowid""").fetchall()
    if not calls or any(b < a for a, b in calls):
        raise ValueError('missing or invalid creation records')
    before = [[a-origin, b-origin] for a, b in calls if b <= origin]
    return dict(total_calls=len(calls), total_duration_ns=sum(b-a for a, b in calls),
                crossing=sum(a < origin < b for a, b in calls),
                setup_ns=before, setup_union_ns=union_ns(before))


def read_frames(db):
    marks = db.execute("""select start,end,coalesce(text,s.value) from NVTX_EVENTS n
        left join StringIds s on n.textId=s.id order by start""")
    windows = []
    for begin, end, name in marks:
        m = re.fullmatch(r'physx\.frame\.(\d+)', name or '')
        if m:
            if (len(windows) != int(m[1]) or end is None or end <= begin or
                    windows and begin < windows[-1][1]):
                raise ValueError('overlapping, missing or reordered NVTX frame')
            windows.append((begin, end))
    if not windows:
        raise ValueError('no marked frames')
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if 'VULKAN_WORKLOAD' in tables:
        devices = db.execute('select distinct gpu,contextId,globalTid from VULKAN_WORKLOAD').fetchall()
        if len(devices) > 1:
            raise ValueError('multiple Vulkan activity tracks')
    if 'CUPTI_ACTIVITY_KIND_KERNEL' in tables:
        devices = db.execute('select distinct deviceId,contextId from CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
        if len(devices) > 1:
            raise ValueError('multiple CUDA contexts')
    api_tables = ['VULKAN_API', 'CUPTI_ACTIVITY_KIND_RUNTIME', 'CUPTI_ACTIVITY_KIND_DRIVER']
    work_tables = ['VULKAN_WORKLOAD', 'CUPTI_ACTIVITY_KIND_KERNEL',
                   'CUPTI_ACTIVITY_KIND_MEMCPY', 'CUPTI_ACTIVITY_KIND_MEMSET']
    cpu, gpu = [], []
    for key in api_tables:
        if key in tables:
            cpu.extend(db.execute('select start,end,value from '+key+' a join StringIds s on s.id=a.nameId'))
    for key in work_tables:
        if key in tables:
            gpu.extend(db.execute('select start,end from '+key))
    if not cpu:
        raise ValueError('no API events')
    rows = []
    for index, (start, end) in enumerate(windows):
        ranges = collections.defaultdict(list)
        for a, b, name in cpu:
            if a < end and b > start:
                ranges[name].append((max(a, start), min(b, end)))
        work = [(max(a, start), min(b, end)) for a, b in gpu if a < end and b > start]
        all_api = [interval for group in ranges.values() for interval in group]
        rows.append(dict(frame=index, wall_ns=end-start, api_union_ns=union_ns(all_api) if all_api else None,
                         api_events=len(all_api), observed_work_events=len(work),
                         observed_sum_ns=sum(b-a for a,b in work) if work else None,
                         observed_work_ns=union_ns(work) if work else None,
                         api={key: [len(group), union_ns(group)] for key, group in sorted(ranges.items())}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest='mode', required=True)
    b = cmds.add_parser('build')
    for name in ['build', 'out', 'nvtx']:
        b.add_argument('--'+name, type=Path, required=True)
    b.add_argument('--sdk', type=Path)
    b.add_argument('--rigid', type=Path, help='build one sampled RigidBench from the supplied source folder')
    b.add_argument('--cuda', action='store_true')
    read = cmds.add_parser('read')
    read.add_argument('sqlite', type=Path)
    read.add_argument('--setup-pipelines', action='store_true', help='only pre-frame pipeline creation calls')
    args = p.parse_args()
    if args.mode == 'build':
        build(args)
    else:
        with closing(sqlite3.connect(args.sqlite.resolve().as_uri()+'?mode=ro', uri=True)) as db:
            data = setup_pipelines(db) if args.setup_pipelines else read_frames(db)
            print(json.dumps(data, separators=(',', ':')))


if __name__ == '__main__':
    main()
