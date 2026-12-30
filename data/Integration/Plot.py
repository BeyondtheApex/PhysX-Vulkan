# SPDX-License-Identifier: Apache-2.0
"""Generate the two panels of paired frame-time ratios using only the sealed timing groups."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
STUDY = runpy.run_path(str(HERE/'Study.py'))
require = STUDY['require']
LABELS = dict(animation='Animation', animstack='Animation + stack', stack='Rigid stack', sdf='SDF',
              mixed='Mixed systems', solid='FEM volume', cloth='Cloth', self='Self-contact', fluid='Fluid',
              direct='Direct', directcached='Direct cached')


def results(folder):
    index = json.loads((folder/'index.json').read_bytes())
    rows = []
    for key in ('motion', 'paired', 'production', 'cached'):
        group = 'full-'+key
        raw = (folder/(group+'.json')).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == index['sha256'][group], group)
        jobs = STUDY['verify'](json.loads(raw))
        a, b = [STUDY['compare'](jobs, base, index['reviewed'], 'mean_us') for base in ('main', 'cuda')]
        for name in jobs:
            scene, count, solver = name.split('/')
            rows.append((scene, int(count), solver.upper(), a[name], b[name]))
    require(len(rows) == 20, 'missing scenes')
    return sorted(rows, key=lambda row: (list(LABELS).index(row[0]), row[1], row[2]))


def chart(rows):
    ink, muted, teal, amber = '#162f46', '#51657b', '#007065', '#b54417'
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="836" viewBox="0 0 1120 836" role="img">',
           '<title>RTX 3070 Laptop. Paired mean frame times for 20 workloads, with 95% intervals.</title>',
           '<rect width="1120" height="836" fill="#fff"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="'+ink+'">']
    def text(x, y, s, size=15, weight=400, color=ink, anchor='start'):
        out.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x, y, u, v, color, width=1, dashed=False):
        extra = ' stroke-dasharray="4 4"' if dashed else ''
        out.append(f'<path d="M{x:.2f} {y} L{u:.2f} {v}" stroke="{color}" stroke-width="{width}"{extra}/>')
    text(24, 34, 'Vulkan on RTX 3070 Laptop', 24, 650)
    text(1095, 32, 'Mean frame time ratio   /   95% paired interval   /   lower is faster', 16, 500, muted, 'end')
    line(24, 51, 1096, 51, '#b6c5d0')
    text(24, 80, 'Workload', 17, 650)
    text(334, 80, 'Initial review (health) / previous main', 17, 650)
    text(730, 80, 'Initial review (health) / CUDA', 17, 650)
    text(24, 105, 'Scene', 14, 500, muted)
    text(235, 105, 'Size', 14, 500, muted, 'end')
    text(254, 105, 'Solver', 14, 500, muted)
    for i in range(len(rows)):
        if not i % 2:
            out.append(f'<rect x="16" y="{114+32*i}" width="1088" height="32" fill="#f1f5f8"/>')
    panels = [(334, 632, [.7, .8, .9, 1., 1.1, 1.2]), (730, 1028, [.6, .8, 1., 1.5, 2., 3.])]
    for panel, (x0, x1, ticks) in enumerate(panels):
        def scale(x):
            return x0+(x1-x0)*math.log(x/ticks[0])/math.log(ticks[-1]/ticks[0])
        for t in ticks:
            line(scale(t), 114, scale(t), 754, '#698094' if t == 1 else '#d3dfe7', 1.5 if t == 1 else 1)
            text(scale(t), 105, f'{t:.1f}', 14, 500, muted, 'middle')
        if panel:
            line(scale(1.1), 114, scale(1.1), 754, amber, 1.3, True)
        for i, (scene, n, solver, old, cuda) in enumerate(rows):
            y = 130+32*i
            if panel == 0:
                text(24, y+5, LABELS[scene]+(' *' if old['changed_rounds'] else ''))
                text(235, y+5, f'{n:,}', anchor='end')
                text(254, y+5, solver, color=muted)
            r = cuda if panel else old
            bound = 1.1 if panel else 1.
            color = teal if r['hi'] < bound else amber if r['lo'] > bound else muted
            lo, point, hi = [scale(r[k]) for k in ('lo', 'ratio', 'hi')]
            require(x0 <= lo <= point <= hi <= x1, 'interval outside plot')
            line(lo, y, hi, y, color, 2)
            for end in (lo, hi):
                line(end, y-4, end, y+4, color, 1.5)
            out.append(f'<circle cx="{point:.2f}" cy="{y}" r="4.8" fill="{color}" stroke="#fff" stroke-width="1"/>')
            text(x1+66, y+5, f"{r['ratio']:.3f}", 15, 600, color, 'end')
    text(24, 782, 'Solid line = parity.   Dashed line = 1.10 CUDA target.   Log axes have different ranges.', 15, 500)
    text(24, 810, '* Final state summary changed in at least one pair against previous main. See the separate trajectory checks.', 15, 400, muted)
    return ('\n'.join(out+['</g></svg>'])+'\n').encode('utf8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, help='write a new SVG file instead of verifying the published chart')
    args = p.parse_args()
    svg = chart(results(HERE/'timings'))
    if args.out:
        with args.out.open('xb') as f:
            f.write(svg)
    else:
        require((HERE/'Ratios.svg').read_bytes().replace(b'\r\n', b'\n') == svg, 'chart differs from timing records')
        print('Verified 40 paired confidence intervals.')


if __name__ == '__main__':
    main()
