# SPDX-License-Identifier: Apache-2.0
"""Join the uninstrumented measurements, separate diagnostics, and individual SDK client records."""
import argparse
import csv
import json
from pathlib import Path
import re

# The first matching rule specifies the primary owner. Several tests exercise multiple modules.
GROUPS = [
    ('resources','设备、队列与外部共享','stack','Context 和资源池复用。保留队列互斥、借用约束和显式完成点，其他队列族间交接待渲染器验证'),
    ('scene_lifecycle','场景复建、并发与恢复','mixed','独立上下文和代次，排空冲突访问。频繁销毁会损失缓存，不能跨设备持有管线'),
    ('(bp|compare)$','场景与轨迹、回调、缓存','stack','主机回读改用可缓存内存。保留刚体与应用修改、原始冲量顺序。compare 是离线轨迹比较'),
    ('(aggregate|broad_phase|particle_broad_phase|volume_sdk_broad_phase)','宽相、增量、聚合体','broad','更新树与配对回读。采用缓存偏好，放弃未见稳定收益的组内合并。高重叠配对仍受容量约束'),
    ('(mesh_|convex_core_)','窄相、凸核、网格与高度场','mesh terrain','候选遍历和流形输出长度变化大。保持浮点次序、深度重建和溢出恢复'),
    ('sdf_builder','SDF 构建与场景查询','sdf dual','单场和双场须分别关注候选队列、镜像和零法线。构建另见客户端日志内各例毫秒数'),
    ('(ccd|direct_ccd)','扫掠、推测接触与历史','ccd','按原 SDK 保留公共扫掠和设备状态发布。重发球仅代表扫掠，Direct 推测历史看寿命与重绑控制'),
    ('(contact_mask|rigid_pair_flags)','接触、过滤与事件','stack','刚体报告及过滤影响 CPU 往返。不能跳过通知和修改窗口'),
    ('tgs$','PGS、TGS、摩擦、积分、岛与关节','stack trees','保留分区和速度轮依赖。长树传播及稀疏岛并行度有限，关节时钟另见 tgs.log'),
    ('(articulation|link_contact)','关节树、肌腱、访问及事件','trees','Direct 矩阵和缓存有代次依赖，保留批量及异步完成机制。另见 access.json'),
    ('direct_','Direct 刚体和异步访问','direct','读写提交依赖缓冲区寿命。测量为应用端到端，内部同步计数不完整'),
    ('(sparse_isosurface|isosurface|sparse_capacity)','等值面和稀疏网格','','头部与网格容量检查独立，保持截断检测及拓扑对照。不能用平滑时间推算提取耗时'),
    ('(anisotropy|smoothing)','点云邻域、平滑和各向异性','smooth fine','细网格跳过不相交行，保留累加顺序。同一格过密仍可近二次，协方差和主轴另计'),
    ('(array_converter|skinning)','数组转换和形变蒙皮','','布局、映射和写入顺序是公共契约。保留设备端输出，单独关注跨设备带宽'),
    ('particle_(callback|buffer)','粒子回调、缓冲区与失败恢复','fluid','逐阶段可见性和失败重试要求独立检查。不得为合并提交越过回调'),
    ('particle_diffuse','弥散粒子','fluid','产生次序与寿命、地形和前态耦合。保留稳定选择和容量核验'),
    ('particle_(joint|terrain|mixed)','粒子对地形和关节反馈','mixed','混合相邻域长度不均，保持反馈归约和路由顺序'),
    ('(particle_|particles$)','PBD、流体、固体和综合内核','fluid granular','仅暂存可变邻居力后缀。全固体需留意分支代价，大规模需检查存储缓冲区范围'),
    ('(volume_particle|surface_particle)','粒子与体积、表面及刚体','mixed','保留多四面体、附件、网格路由和禁用语义。联合接触首次建管线可产生尖峰'),
    ('surface_volume','表面与体积耦合','mixed','接触过滤和双向响应需明确反馈点，保持检查点和约束容量'),
    ('(volume_link|surface_link)','形变体与多关节体','mixed','保留重绑、多重命中、上传与过滤处理，独立客户端覆盖关节路径'),
    ('(fem_.*sleep|fem_transition)','休眠、唤醒和自碰转换','self','按岛和驱动状态判定，不能因部分休眠静默省略接触'),
    ('(fem_filter|fem_trigger|fem_.*flags|fem_batch)','过滤、附件与触发','mixed','保持回调代次和应用更新窗口，冲突更新需先完成在途使用'),
    ('fem_post_solve','求解后设备输出','mixed','同步提交补充主机可见性。保留外部读取和释放顺序'),
    ('(surface_|fem_driver)','FEM 表面、布料及自碰','cloth self','修正长边键冲突，完整保留约束。自碰密度和配对不均仍会影响扩展性'),
    ('volume_','FEM 体积、软体与地形','solid','体积伴随接触和过滤具有串行阶段。高度场另做四模式长跑，保留明确差异'),
]


def read(p):
    return json.loads(p.read_text('utf8'))


def report(history, validation, out):
    steps=validation['steps']
    rows=[]
    buckets={name:[] for _,name,*_ in GROUPS}
    for key,r in steps.items():
        name=next((name for pattern,name,*_ in GROUPS if re.match(pattern,key)),None)
        if name is None:
            raise ValueError('Unassigned client '+key)
        buckets[name].append(r)
        rows.append([name,key,r['seconds'],int(r['passed']),r['exit'],r['validation_markers'],str(r['missing_output'])])
    with (out/'clients.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow(['模块','客户端','验证进程秒','严格通过','退出码','验证错误','缺失标记'])
        w.writerows(rows)
    lines=['# 实测覆盖矩阵','',
           f"验证包共 {len(rows)} 项。按首要职责归类，完整清单见 clients.tsv。失败计入总数。"
           "验证秒为验证器逐项实测墙钟时间之和，包括程序启动、驱动建管线、验证层、主体与比较开销。"
           "聚合程序还覆盖其他模块，不能按此时间评价内核速度。参照帧给出同一功能族的独立无插桩工作负载，"
           "只列候选 PGS 或无求解器场景的每轮帧均中位数，单位 ms。它不等于该行每条分支的独立耗时。"
           "三端、两求解器、全部规模及分位数见 Comparison.zh-CN.md。空白表示没有独立帧基准。",
           '', '|模块|项数 / 严格未过|验证秒|参照帧及规模|处置与风险|','|---|---:|---:|---|---|']
    for pattern,name,scenes,decision in GROUPS:
        measurements=[]
        for key,backends in history.items():
            scene,n,solver,mode,*_=key.split('/')
            metric=backends.get('candidate',{}).get('mean_us')
            if scene in scenes.split() and solver=='pgs' and mode=='time' and metric:
                measurements.append(f'{scene} {n}  {metric/1000:.3f}')
        tests=buckets[name]
        if tests:
            lines.append(f"|{name}|{len(tests)} / {sum(not t['passed'] for t in tests)}|"
                         f"{sum(t['seconds'] for t in tests):.3f}|{'<br>'.join(measurements)}|{decision}|")
    (out/'Coverage.zh-CN.md').write_text('\n'.join(lines)+'\n','utf8')


def diagnostic(folder,out):
    groups=read(folder/'profile/summary.json')
    replay=folder/'nsight/replay.json'
    nsight=read(replay if replay.exists() else folder/'nsight/summary.json')
    for name in ('nsight-long','nsight-more'):
        extended=folder/name/'summary.json'
        if extended.exists():
            nsight.update({k:v for k,v in read(extended).items() if 'trace' in v and 'error' not in v})
    rows=[]
    for label,r in groups.items():
        if not label.startswith('dump-') or 'error' in r:
            continue
        _,scene,count,version=label.split('-')
        t=r['trace']
        s=t['total_recorded_per_submission']
        a=t['api']
        q=groups.get(f'query-{scene}-{count}-probe',{}) if version=='candidate' else {}
        capture=nsight.get(f'nsys-{scene}-{count}-{version}',{})
        n=capture.get('trace',{})
        def get(k):
            return (n.get(k) or {}).get('median_us')
        def api(k):
            return n.get('apis',{}).get(k,{}).get('sum_us')
        rows.append([scene,count,version,r['frames'],a.get('vkQueueSubmit',0)+a.get('vkQueueSubmit2',0),
                     a.get('vkWaitForFences',0),s.get('vkCmdDispatch',0),s.get('one_group_dispatches',0),
                     s.get('vkCmdPipelineBarrier',0)+s.get('vkCmdPipelineBarrier2',0),
                     a.get('vkUpdateDescriptorSets',0),a.get('vkCreateComputePipelines',0),
                     a.get('vkAllocateMemory',0),a.get('vkFreeMemory',0),t['peak_allocated_B'],t['unfreed_B'],
                     *(s.get('copy_'+d+'_B',0) for d in ('MD','DM','DD','MM')),
                     q.get('invocations_per_frame'),q.get('batch_gap_median_us'),capture.get('frames'),n.get('batch_coverage'),
                     get('observed_queue_gaps'),get('wait_return_to_next_submit'),api('vkCreateComputePipelines'),
                     api('vkWaitForFences')])
    with (out/'diagnostic.tsv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter='\t')
        w.writerow('scene count version frames submit wait dispatch single_group barrier descriptors pipelines alloc free peak_B live_B copy_MD_B copy_DM_B copy_DD_B copy_MM_B invocations_per_frame probe_gap_us nsys_frames nsys_coverage nsys_gap_us nsys_wait_to_submit_us nsys_pipelines_us nsys_wait_us'.split())
        w.writerows(rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('validation',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--diagnostics',type=Path)
    args=parser.parse_args()
    report(read(args.results/'history.json'),read(args.validation/'result.json'),args.output)
    if args.diagnostics:
        diagnostic(args.diagnostics,args.output)
