# SPDX-License-Identifier: Apache-2.0
"""Identify SPIR-V for each DirectBench compute pipeline in Vulkan API dump text.

Times measure the distance between two logged calls, never GPU execution time.
Raw logs can include addresses, shader code and machine identifiers. Keep local.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

HERE = Path(__file__).resolve().parent
DATA = HERE/'evidence'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads((DATA/(name+'.json')).read_bytes())


def field(body, key, kind):
    match, = re.findall(r'^\s*'+key+r':\s*'+re.escape(kind)+r' = (\S+)\s*$', body, re.M)
    return match


def parse(path, version):
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    modules = read('builds')['inputs'][version]['shaders']
    names = {sha: name for name, sha in modules.items()}
    require(len(names) == len(modules), 'ambiguous SPIR-V fingerprint')
    parts = re.split(r'^Thread (\d+), Frame (\d+), Time (\d+) us:\n', text.replace('\r\n', '\n'), flags=re.M)
    records = []
    for i in range(4, len(parts), 4):
        body = parts[i]
        if not body.startswith('vkCreateComputePipelines('):
            continue
        require(i >= 8 and i+4 < len(parts) and
                parts[i-7:i-5] == parts[i-3:i-1] == parts[i+1:i+3], 'unexpected call order')
        before, after = parts[i-4], parts[i+4]
        require(before.startswith('vkCreateShaderModule(') and after.startswith('vkDestroyShaderModule(')
                and all('VK_SUCCESS' in call.splitlines()[0] for call in (before, body))
                and field(body, 'createInfoCount', 'uint32_t') == '1', 'expected single pipeline')
        handle = field(before, 'pShaderModule', 'VkShaderModule*')
        require(handle == field(body, 'module', 'VkShaderModule')
                == field(after, 'shaderModule', 'VkShaderModule'), 'shader module handles differ')
        size = int(field(before, 'codeSize', 'size_t'))
        words = [int(v, 16) for v in re.findall(r'\b0x([0-9a-fA-F]{8})\b', before)]
        require(4*len(words) == size and words[0] == 0x07230203, 'enable show_shader')
        sha = hashlib.sha256(struct.pack('<%dI' % len(words), *words)).hexdigest()
        require(sha in names, 'module missing from this build '+sha)
        start, end = int(parts[i-1]), int(parts[i+3])
        require(end >= start, 'nonmonotonic timestamps')
        records.append(dict(module=names[sha], sha256=sha, size=size, thread=int(parts[i-3]),
                            pipeline_us=start, destroy_us=end, interval_us=end-start))
    require(records and len(records) == text.count('vkCreateComputePipelines('), 'incomplete API dump')
    return dict(log=hashlib.sha256(raw).hexdigest(), calls=records)


def verify():
    sets = read('direct-modules')['captures']
    builds = read('builds')['inputs']
    pair = read('post')['final20']
    expected = ['main', 'final', 'final', 'main']
    require([row['build'] for row in sets] == expected, 'unexpected capture order')
    order = [r['module'] for r in sets[0]['calls']]
    require(len(order) == 20 and order[-2:] == ['SceneShapes.spv', 'SceneMotion.spv'], 'wrong input')
    result = []
    for row in sets:
        tag = row['build']
        binary = 'preview-89cc79b' if tag == 'main' else pair['label']
        require(row['exit'] == 0 and row['client'] == pair['pair'][binary+'/DirectBench.exe']
                and row['dll'] == pair['pair'][binary+'/PhysX_64.dll'], 'different binaries')
        require([c['module'] for c in row['calls']] == order, 'different programs')
        for c in row['calls']:
            require(c['sha256'] == builds[tag]['shaders'][c['module']] and
                    c['destroy_us']-c['pipeline_us'] == c['interval_us'] >= 0, 'inconsistent capture')
        result.append((binary, row['calls'][-2]['interval_us']))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--log', type=Path)
    cli.add_argument('--build', choices=('main', 'final'), help='SPIR-V inventory for preview or rebuilt SDK')
    args = cli.parse_args()
    if bool(args.log) != bool(args.build):
        cli.error('use --log and --build together')
    print(json.dumps(parse(args.log, args.build) if args.log else verify(), indent=2))
