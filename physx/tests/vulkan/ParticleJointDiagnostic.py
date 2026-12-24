# SPDX-License-Identifier: Apache-2.0
"""Compare stock and privately instrumented CUDA child-link traces against Vulkan."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ParticleLinkDiagnostic import build_diagnostic


def run(client, reference, log, comparing, components):
    result = subprocess.run([client, reference], cwd=client.parent, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log.write_bytes(result.stdout)
    if any(x in result.stdout for x in (b"VUID-", b"SYNC-HAZARD", b"Validation Error")):
        raise RuntimeError(f"Validation failed, see {log}")
    if result.returncode not in ((0, 2) if comparing else (0,)):
        raise RuntimeError(f"Client failed with {result.returncode}, see {log}")
    if reference.stat().st_size != components * 4:
        raise ValueError(f"Incomplete child-link trace {reference}")
    print(log.name, result.stdout.decode(errors="replace").strip().splitlines()[-1])
    return result.returncode


def check_surface(stock, propagated):
    # Each row holds a cloth snapshot and reports (44 floats), two links
    # (16 each), an optional body and one or two two-particle systems.
    modes = (0, 1, 2, 3, 6, 7, 14, 15, 38, 39, 70, 71, 274, 275, 342, 343, 130, 131,
             2050, 2051, 2054, 2055, 6150, 6151, 6422, 6423, 6486, 6487)
    original, probe = stock.read_bytes(), propagated.read_bytes()
    start = 0
    for mode in modes:
        row = 4 * (92 + 16 * bool(mode & 16) + 16 * bool(mode & 64))
        end = start + 16 * row
        if not (mode & 4):
            if original[start:end] != probe[start:end]:
                raise RuntimeError(f"Propagation changed a root control, mode {mode}")
        else:
            # Only the link linear and angular velocities may differ in
            # the first frame. Later frames can also diverge in position.
            a, b = original[start:start + row], probe[start:start + row]
            if a == b or (a[:208], a[240:272], a[304:]) != (b[:208], b[240:272], b[304:]):
                raise RuntimeError(f"Unexpected first-frame propagation, mode {mode}")
        start = end
    if start != len(original):
        raise ValueError("Unexpected surface trace length")


def main(build, cuda, vulkan, output, surface=False):
    output.mkdir(parents=True, exist_ok=False)
    prefix = "surface-particle-link" if surface else "particle-joint-child"
    components = 44800 if surface else 8192
    stock = output / f"{prefix}-stock-v1.ref"
    propagated = output / f"{prefix}-propagated-v1.ref"
    run(cuda, stock, output / "stock.log", False, components)
    stock_result = run(vulkan, stock, output / "vulkan-stock.log", True, components)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        build_diagnostic(build, folder)
        for name in (cuda.name, "PhysX_64.dll", "PhysXCommon_64.dll",
                     "PhysXFoundation_64.dll", "PhysXCooking_64.dll"):
            shutil.copy2(cuda.parent / name, folder)
        run(folder / cuda.name, propagated, output / "propagated.log", False, components)
    probe_result = run(vulkan, propagated, output / "vulkan-propagated.log", True, components)
    if surface:
        check_surface(stock, propagated)
    # A passing control never hides disagreement with the unmodified SDK.
    return stock_result or probe_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("build", "cuda", "vulkan", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    parser.add_argument("--surface", action="store_true", help="use SurfaceParticleLinkClient")
    sys.exit(main(**vars(parser.parse_args())))
