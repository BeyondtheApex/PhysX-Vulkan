# SPDX-License-Identifier: Apache-2.0
"""Compare stock and privately instrumented CUDA child-link traces against Vulkan."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ParticleLinkDiagnostic import build_diagnostic


def run(client, reference, log, comparing):
    result = subprocess.run([client, reference], cwd=client.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log.write_bytes(result.stdout)
    if any(x in result.stdout for x in (b"VUID-", b"SYNC-HAZARD", b"Validation Error")):
        raise RuntimeError(f"Validation failed, see {log}")
    if result.returncode not in ((0, 2) if comparing else (0,)):
        raise RuntimeError(f"Client failed with {result.returncode}, see {log}")
    if reference.stat().st_size != 8192 * 4:
        raise ValueError(f"Incomplete child-link trace {reference}")
    print(log.name, result.stdout.decode(errors="replace").strip().splitlines()[-1])
    return result.returncode


def main(build, cuda, vulkan, output):
    output.mkdir(parents=True, exist_ok=False)
    stock = output / "particle-joint-child-stock-v1.ref"
    propagated = output / "particle-joint-child-propagated-v1.ref"
    run(cuda, stock, output / "stock.log", False)
    stock_result = run(vulkan, stock, output / "vulkan-stock.log", True)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        build_diagnostic(build, folder)
        for name in (cuda.name, "PhysX_64.dll", "PhysXCommon_64.dll",
                     "PhysXFoundation_64.dll", "PhysXCooking_64.dll"):
            shutil.copy2(cuda.parent / name, folder)
        run(folder / cuda.name, propagated, output / "propagated.log", False)
    probe_result = run(vulkan, propagated, output / "vulkan-propagated.log", True)
    # A passing control never hides disagreement with the unmodified SDK.
    return stock_result or probe_result


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("Usage: ParticleJointDiagnostic.py CUDA_BUILD CUDA_EXE VULKAN_EXE NEW_OUTPUT")
    sys.exit(main(*(Path(arg).resolve() for arg in sys.argv[1:])))
