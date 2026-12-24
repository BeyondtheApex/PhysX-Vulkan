# SPDX-License-Identifier: Apache-2.0
"""Replay the public particle callback chain against stock and private CUDA controls."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from SurfaceSdfDiagnostic import build_gpu_probe

CASE_BYTES = 2100 * 4


def control(source, clear):
    first = source.index("void ps_stepParticlesLaunch(")
    last = source.index("void ps_updateUnsortedArrayLaunch(", first)
    step = source[first:last]
    key = "const PxgParticleSystem& particleSystem = particleSystems[blockIdx.y];"
    if step.count(key) != 1:
        raise ValueError("Unexpected TGS particle system lookup")
    step = step.replace(key, "const PxgParticleSystem& particleSystem = "
                        "particleSystems[activeParticleSystems[blockIdx.y]];")
    source = source[:first] + step + source[last:]
    if clear:
        first = source.index("void ps_preIntegrateLaunch(")
        last = source.index("void ps_preDiffuseIntegrateLaunch(", first)
        pre = source[first:last]
        key = "contactCounts[globalThreadIndex] = 0;"
        if pre.count(key) != 1:
            raise ValueError("Unexpected particle contact initialization")
        pre = pre.replace(key, key + "\n\t\tif (particleSystem.mData.mFlags & "
                          "PxParticleFlag::eDISABLE_SELF_COLLISION) "
                          "particleSystem.mParticleSelfCollisionCount[globalThreadIndex] = 0;")
        source = source[:first] + pre + source[last:]
    return source


def capture(program, ref, log, compare=False):
    result = subprocess.run([program, ref], cwd=program.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log.write_bytes(result.stdout)
    if result.returncode not in ((0, 2) if compare else (0,)):
        raise RuntimeError(f"Failed with exit code {result.returncode}, see {log}")
    if ref.stat().st_size != 10 * CASE_BYTES:
        raise ValueError(f"Incomplete trace at {ref}")
    print(log.name, result.stdout.decode(errors="replace").strip().splitlines()[-1])
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "cuda", "vulkan", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    parser.add_argument("--arch", type=int, default=0, help="optional local SM target, e.g. 86")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    units = json.loads((args.build / "compile_commands.json").read_text(encoding="utf8"))
    unit, = (u for u in units if Path(u["file"]).name == "particlesystem.cu")
    source = Path(unit["file"]).read_text(encoding="utf8")
    traces = []
    status = 0
    for name in ("stock", "active", "clear"):
        ref = args.output / f"particle-callback-{name}-v1.ref"
        log = args.output / f"{name}.log"
        if name == "stock":
            capture(args.cuda, ref, log)
        else:
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                folder = Path(tmp)
                build_gpu_probe(args.build, folder, unit, control(source, name == "clear"), args.arch)
                for file in (args.cuda.name, "PhysX_64.dll", "PhysXFoundation_64.dll",
                             "PhysXCommon_64.dll", "PhysXCooking_64.dll"):
                    shutil.copy2(args.cuda.parent / file, folder)
                capture(folder / args.cuda.name, ref, log)
        status |= capture(args.vulkan, ref, args.output / f"vulkan-{name}.log", True)
        traces.append(ref.read_bytes())
    stock, active, clear = traces
    end = 4 * CASE_BYTES
    if stock[:end] != active[:end] or active[end:] != clear[end:]:
        raise RuntimeError("A control changed an unrelated mode")
    for case in (4, 6, 8):
        row = slice(case * CASE_BYTES, (case + 1) * CASE_BYTES)
        if stock[row] != active[row]:
            raise RuntimeError("The TGS control affected PGS")
    # Keep the stock mismatch visible even if both controls explain it.
    return status


if __name__ == "__main__":
    sys.exit(main())
