# SPDX-License-Identifier: Apache-2.0
"""Build an isolated dense-grid diagnostic. Never use its output as a stock reference."""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil

from SurfaceSdfDiagnostic import build_gpu_probe


def replace_one(text, key, value):
    if text.count(key) != 1:
        raise ValueError(f'Expected one occurrence of {key!r}')
    return text.replace(key, value)


def edges(text):
    # Keep all triangle code and sparse bounds checks intact. Only dense
    # lattice-edge enumeration needs to include the last plane on each axis.
    start = text.index('template<typename T>\n__device__ void countCellVerts(')
    text = text[:start] + """
__device__ bool invalidSite(PxDenseGridData&, const int4&) { return false; }
__device__ bool invalidSite(PxSparseGridData& g, const int4& v) { return outOfBounds(g,v); }
__device__ bool hasEdge(PxSparseGridData&, const int4&, int) { return true; }
__device__ bool hasEdge(PxDenseGridData& g, const int4& v, int d)
{
    return d == 0 ? v.x + 1 < g.mGridParams.numCellsX :
           d == 1 ? v.y + 1 < g.mGridParams.numCellsY : v.z + 1 < g.mGridParams.numCellsZ;
}
""" + text[start:]
    for name in ('countCellVerts', 'createVerts'):
        start = text.index('__device__ void ' + name + '(')
        end = text.index('extern "C"', start)
        kernel = replace_one(text[start:end], 'outOfBounds(data.mGrid, xyz)', 'invalidSite(data.mGrid, xyz)')
        for axis in range(3):
            key = f'ds[{axis}] = '
            kernel = replace_one(kernel, key, key + f'!hasEdge(data.mGrid, xyz, {axis}) ? 0.f : ')
        kernel = replace_one(kernel, 'PxReal d = ds[dim];',
                             'if (!hasEdge(data.mGrid, xyz, dim)) continue;\n\t\tPxReal d = ds[dim];')
        text = text[:start] + kernel + text[end:]
    return text


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('build', type=Path)
    parser.add_argument('client', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arch', type=int)
    parser.add_argument('--edges', action='store_true')
    parser.add_argument('--counts', action='store_true')
    args = parser.parse_args()
    if not (args.edges or args.counts):
        parser.error('Select at least one diagnostic')
    folder = args.output.resolve()
    build = args.build.resolve(strict=True)
    client = args.client.resolve(strict=True)
    units = json.loads((build / 'compile_commands.json').read_text(encoding='utf8'))
    unit, = (u for u in units if Path(u['file']).name == 'isosurfaceExtraction.cu')
    source = Path(unit['file'])
    text = source.read_text(encoding='utf8')
    folder.mkdir(parents=True)
    if args.edges:
        text = edges(text)
    if args.counts:
        header = source.parent / 'denseGridStandalone.cuh'
        code = replace_one(header.read_text(encoding='utf8'),
                           '(data.mGridParams.numCellsX - 1)*(data.mGridParams.numCellsY - 1)*(data.mGridParams.numCellsZ - 1) - 1',
                           'data.maxNumCells() - 1')
        (folder / header.name).write_text(code, encoding='utf8')
    build_gpu_probe(build, folder, unit, text, args.arch)
    for name in ('PhysX_64.dll', 'PhysXCommon_64.dll', 'PhysXFoundation_64.dll', 'PhysXCooking_64.dll'):
        shutil.copy2(client.parent / name, folder)
    shutil.copy2(client, folder)


if __name__ == '__main__':
    main()
