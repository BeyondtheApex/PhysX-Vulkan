# SPDX-License-Identifier: Apache-2.0
"""Create readable comparative results for a completed campaign (including failed steps)."""
from pathlib import Path
import argparse
import statistics
import json
import csv
from decimal import Decimal


def load(p):
    return json.loads(p.read_text('utf8'))


def num(x):
    return '—' if x is None else f'{x:.2f}'


def table(path,rows):
    if not rows:
        return
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    d=args.folder
    history=load(d/'history.json')
    out=['# 同场景性能对照','',
         '时间单位为 µs。每次独立进程先预热再计帧，表中每项取各轮该统计量的中位数。'
         '区间为各轮均值的最小值和最大值。负百分数表示候选耗时较低。'
         '两版均值区间重叠时标为重叠，区间分离也不等于统计显著性。任一轮失败均不出版该端汇总。'
         '单轮诊断、验证层和逐帧读回另列。完整逐轮与逐帧数据分别见各组 result.json 和日志。',
         '', '## 无插桩帧时间','',
         '|场景|规模|求解|预热+采样|CUDA 均值|M210 均值 [范围]|候选均值 [范围]|变化|区间|候选 P50 / P95 / P99|',
         '|---|---:|---|---|---:|---:|---:|---:|---|---|']
    def span(x):
        if 'mean_us' not in x:
            return '—'
        return f"{num(x['mean_us'])} [{num(x['range_us'][0])}, {num(x['range_us'][1])}]"
    complete=[]
    for key,row in history.items():
        scene,n,solver,mode,warm,frames=key.split('/')
        for b,v in row.items():
            complete.append(dict(case=key,backend=b,**v))
        if mode!='time':
            continue
        c,a,b=[row.get(k,{}) for k in ('cuda','m210','candidate')]
        pct='—'
        overlap='—'
        if 'relative_to_local_m210' in b:
            pct=f"{(b['relative_to_local_m210']-1)*100:+.1f}%"
            overlap='重叠' if b['range_overlap'] else '分离'
        q=' / '.join(num(b.get(k)) for k in ('p50_us','p95_us','p99_us'))
        if scene in ('smooth','fine','direct','directcached'):
            solver='—'
        out.append(f"|{scene}|{n}|{solver}|{warm}+{frames}|{num(c.get('mean_us'))}|{span(a)}|{span(b)}|{pct}|{overlap}|{q}|")
    if any('m216' in row for row in history.values()):
        out+=['','## 上一冻结版对照','',
              '下表以 M216 为基准。末列大于 1 表示候选耗时高于 CUDA。','',
              '|场景/规模/求解/模式/预热/采样|M216 均值 [范围]|候选均值 [范围]|变化|区间|候选 / CUDA|',
              '|---|---:|---:|---:|---|---:|']
        for key,row in history.items():
            a,b,c=[row.get(k,{}) for k in ('m216','candidate','cuda')]
            if '/time/' not in key or not (a.get('mean_us') and b.get('mean_us')):
                continue
            pct=(b['mean_us']/a['mean_us']-1)*100
            overlap=max(a['range_us'][0],b['range_us'][0])<=min(a['range_us'][1],b['range_us'][1])
            ratio=num(b['mean_us']/c['mean_us']) if c.get('mean_us') else '—'
            out.append(f"|{key}|{span(a)}|{span(b)}|{pct:+.1f}%|{'重叠' if overlap else '分离'}|{ratio}|")
    if (d/'archive-history.json').is_file():
        out+=['','## 相对存档耗时','',
              '本机候选均值除以存档的均值，仅列相同场景、规模、求解器及帧数。跨设备比值不能归因于代码变化。','',
              '|场景|除以历史 CUDA|除以历史 M210|除以历史 M216|除以历史候选|','|---|---:|---:|---:|---:|']
        for key,row in history.items():
            if '/time/' in key:
                ratios=row.get('candidate',{}).get('relative_to_archive',{})
                out.append('|'+key+'|'+'|'.join(num(ratios.get(k)) for k in ('cuda','m210','m216','candidate'))+'|')
    out+=['','## 同步计算诊断和长跑','',
          '仅列候选。GPU 是计时命令缓冲区的区间之和，与围栏等待重叠。'
          '显存和映射内存是内部 Buffer 高水位，两者可能重叠。Direct、应用提交及未计时路径以空值报告。'
          'field 的规模是模式号，包含显式读回。','',
          '|场景|规模|求解|帧数|均值|GPU|CPU 等待|提交/帧|设备 B|映射 B|',
          '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,row in history.items():
        scene,n,solver,mode,warm,frames=key.split('/')
        if mode!='diag':
            continue
        x=row['candidate']
        stats='|'.join(num(x.get(k)) for k in ('mean_us','gpu_us','wait_us','submits_per_frame','device_B','mapped_B'))
        out.append(f'|{scene}|{n}|{solver}|{frames}|{stats}|')
    table(d/'metrics.tsv',complete)
    if (d/'access.json').is_file():
        access=load(d/'access.json')
        out+=['','## 多关节体 Direct 访问','',
              '同一场景 1024 棵八连杆树。每个操作预热 16 次，计 101 次阻塞调用，取各轮分位数中位数，单位 µs。','',
              '|每批树数|操作|CUDA P50 / P95|M210 P50 / P95|候选 P50 / P95|','|---:|---|---:|---:|---:|']
        for n in (1,64,1024):
            for op,name in enumerate(('姿态','雅可比','质量','速度偏置','重力')):
                values=[]
                for backend in ('cuda','m210','candidate'):
                    x=[s for r in access if r['backend']==backend for s in r.get('samples',[]) if s[:2]==[n,op]]
                    values.append(' / '.join(num(statistics.median(s[i] for s in x)) for i in (2,3)) if len(x)==3 else '—')
                out.append(f"|{n}|{name}|"+'|'.join(values)+'|')
    errors=[]
    rows=[]
    changes=[]
    compared=0
    for path in sorted(d.glob('*/result.json')):
        data=load(path)
        pairs={}
        for r in data.get('runs',[]):
            rows.append(dict(group=path.parent.name,log=r['log'],exit=r['exit'],passed=r['passed'],
                             **r.get('state',{})))
            if not r['passed']:
                errors.append(f"- {path.parent.name}/{r['log']}，退出 {r['exit']}，{r.get('error','检查原始日志')}")
            else:
                key=(r['scene'],r['count'],r['solver'])
                pairs.setdefault(key,{}).setdefault(r['backend'],[]).append(r['state'])
        for key,backends in pairs.items():
            if 'candidate' not in backends or 'm210' not in backends:
                continue
            compared+=1
            for field in sorted(set().union(*(s.keys() for states in backends.values() for s in states))):
                values={b:[Decimal(s[field]) for s in states if field in s] for b,states in backends.items()}
                if not all(values[b] for b in ('candidate','m210')):
                    continue
                lo,hi=[(min(values[b]),max(values[b])) for b in ('m210','candidate')]
                if lo[0]==lo[1]==hi[0]==hi[1]:
                    continue
                changes.append(dict(group=path.parent.name,scene=key[0],count=key[1],solver=key[2],
                                    field=field,m210_min=lo[0],m210_max=lo[1],candidate_min=hi[0],candidate_max=hi[1],
                                    disjoint=lo[1]<hi[0] or hi[1]<lo[0]))
    table(d/'states.tsv',rows)
    table(d/'state-ranges.tsv',changes)
    out+=['','## 数值筛查','',
          f'有 {compared} 组在两版 Vulkan 均有成功进程，共 {len(changes)} 个字段在进程间有变化。'
          'states.tsv 保留各端打印精度下的终态或峰值。有变化时另见 state-ranges.tsv，列出两版范围与是否分离。'
          '这项筛查不代替 CUDA 严格参考对照或逐帧比较。']
    out+=['','## 未通过的基准进程','',*(errors or ['基准进程全部完成。CUDA 参考容差验收按独立的验证报告判定。'])]
    out+=['','## 组退出状态','', '零为该组脚本成功，非零须核对日志。CUDA 严格对照有已知差异。','',
          *[f'- {k} = {v}' for k,v in load(d/'status.json').items()]]
    (d/'Comparison.zh-CN.md').write_text('\n'.join(out)+'\n','utf8')


if __name__=='__main__':
    main()
