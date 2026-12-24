# SPDX-License-Identifier: Apache-2.0
"""Replay two public particle state changes against stock and private CUDA controls."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from SurfaceSdfDiagnostic import build_gpu_probe

CASE_BYTES = 864 * 4


def control(source, refresh):
    start = source.index("void ps_vorticityConfinementLaunch(")
    key = "contactCount = shParticleSystem.mParticleSelfCollisionCount[p];"
    if source[start:].count(key) != 2:
        raise ValueError("Expected both vorticity readers")
    replace = ("contactCount = (data.mFlags & PxParticleFlag::eDISABLE_SELF_COLLISION) "
               "? 0 : shParticleSystem.mParticleSelfCollisionCount[p];")
    source = source[:start] + source[start:].replace(key, replace)
    if refresh:
        # The public test does no unmarked user writes. Re-import all
        # primary channels so changed offsets cannot expose prior slots.
        key = "const PxU32 flags = buffer.mFlags;"
        if source.count(key) != 1:
            raise ValueError("Unexpected particle gather")
        source = source.replace(key, "const PxU32 flags = buffer.mFlags | "
                                "PxParticleBufferFlag::eUPDATE_POSITION | "
                                "PxParticleBufferFlag::eUPDATE_VELOCITY | "
                                "PxParticleBufferFlag::eUPDATE_PHASE;")
    return source


def capture(program, ref, log, compare=False):
    result = subprocess.run([program, ref], cwd=program.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log.write_bytes(result.stdout)
    if result.returncode not in ((0, 2) if compare else (0,)):
        raise RuntimeError(f"Failed with exit code {result.returncode}, see {log}")
    if ref.stat().st_size != 8 * CASE_BYTES:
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
    for name in ("stock", "no-stale-neighbors", "refresh"):
        ref = args.output / f"particle-phase-{name}-v1.ref"
        log = args.output / f"{name}.log"
        if name == "stock":
            capture(args.cuda, ref, log)
        else:
            with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                folder = Path(tmp)
                build_gpu_probe(args.build, folder, unit, control(source, name == "refresh"), args.arch)
                for file in (args.cuda.name, "PhysX_64.dll", "PhysXFoundation_64.dll",
                             "PhysXCommon_64.dll", "PhysXCooking_64.dll"):
                    shutil.copy2(args.cuda.parent / file, folder)
                capture(folder / args.cuda.name, ref, log)
        status |= capture(args.vulkan, ref, args.output / f"vulkan-{name}.log", True)
        traces.append(ref.read_bytes())
    stock, clean, refresh = traces
    end = 4 * CASE_BYTES
    if stock[:end] != clean[:end] or clean[end:] != refresh[end:]:
        raise RuntimeError("A control changed an unrelated mode")
    if refresh[:2*CASE_BYTES] != refresh[2*CASE_BYTES:end]:
        raise RuntimeError("Shifted buffers disagree with explicit public refresh")
    # Keep the stock mismatch visible even if both controls explain it.
    return status


if __name__ == "__main__":
    sys.exit(main())
