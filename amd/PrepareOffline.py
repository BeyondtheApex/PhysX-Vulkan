# SPDX-License-Identifier: Apache-2.0
"""Prepare a transport directory from the public GitHub repository and release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

PROJECT = "BeyondtheApex/PhysX-Vulkan"
RELEASE = "vulkan-89cc79b-preview"
DATA = Path(__file__).resolve().parents[1] / "data"
PREVIEW_TREE = "21fb7e982506874b5d74adcb72576ce5c2282136"
# Keep checking the source separately from the published preview binaries.
# Update this pin only after testing a change to the physx/ tree.
REVIEWED_TREE = "5ef3160935a1c3b18f812c79055299e5d91ebad2"
INTEGRATION = "5d320257710faff0d0d3ea2a980b6590d0b1afbf"
DEVELOPMENT = ("dev-residency", "exp-sparse-contacts", "exp-particle-vector",
               "amd-parity-9070", "integration-vulkan")
FIXED = {
    "heads/upstream-5.9.1": "4f5f47733d72bc0966af6b1e469eb76acbae7d69",
    "heads/vulkan-frame-m220": "89cc79bd14f1e1fe8383c3ef4e688fe4ce28cb34",
    "heads/vulkan-resident-m220": "01b26fe17a1bf93a2584d27df00856bdaf7e9551",
    "tags/physx-5.9.1-vulkan-baseline-m210": "f776ebeb0183a3f36ca3ec36cd8d4d9a29a772b3",
    "tags/physx-5.9.1-vulkan-perf-m216": "1ef5e0f62c84a7855a0bf51fa7dfe9157641d0b6",
    "tags/physx-5.9.1-vulkan-residency-m217": "921de9a0d488e4624654723edd49ca747b747104",
    "tags/physx-5.9.1-vulkan-hotpath-m218": "e89b97a136c710d97740202aa7f2a9e41a1cdf2c",
    "tags/physx-5.9.1-vulkan-packed-m219": "4131c34bd1768d437754110647b6e24fbcd6038d",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()


def verify_trees(repo):
    trees = {"main": REVIEWED_TREE, "vulkan-frame-m220": PREVIEW_TREE}
    for branch, expected in trees.items():
        if git(repo, "rev-parse", "refs/heads/" + branch + ":physx") != expected:
            raise ValueError("unexpected physx tree on " + branch)
    git(repo, "merge-base", "--is-ancestor", INTEGRATION, "refs/heads/main")
    return trees


def collect(folder, assets, development):
    folder.mkdir(parents=True, exist_ok=False)
    target = folder / "assets"
    target.mkdir()
    files = {}
    for name in ("SHA256SUMS.txt", "HOLDOUTS.sha256"):
        for line in (DATA / name).read_text("utf8").splitlines():
            sha, filename = line.split()
            if filename != Path(filename).name or filename in files or not filename.endswith(".zip"):
                raise ValueError(filename)
            files[filename] = sha
        files[name] = None
    if len(files) != 6:
        raise ValueError("unexpected release manifest")
    if assets:
        for name in files:
            shutil.copyfile(assets / name, target / name)
    else:
        patterns = [arg for name in files for arg in ("--pattern", name)]
        subprocess.run(["gh", "release", "download", RELEASE, "--repo", PROJECT,
                        "--dir", target, *patterns], check=True)
    for name, sha in files.items():
        path = target / name
        if sha is None:
            if path.read_text("utf8") != (DATA / name).read_text("utf8"):
                raise ValueError(name)
        elif digest(path) != sha:
            raise ValueError(name)
        print("Verified", name, flush=True)

    bundle = folder / "PhysX-Vulkan.bundle"
    refs = ["refs/" + key for key in [*FIXED, "heads/main"]]
    if development:
        refs.extend("refs/heads/" + branch for branch in DEVELOPMENT)
    with tempfile.TemporaryDirectory() as tmp:
        git(tmp, "init", "--bare", "--quiet")
        git(tmp, "symbolic-ref", "HEAD", "refs/heads/main")
        git(tmp, "fetch", "--quiet", "--no-tags", "https://github.com/" + PROJECT + ".git",
            *(ref + ":" + ref for ref in refs))
        for ref, oid in FIXED.items():
            if git(tmp, "rev-parse", "refs/" + ref + "^{commit}") != oid:
                raise ValueError("unexpected revision " + ref)
        trees = verify_trees(tmp)
        for name in ("SHA256SUMS.txt", "HOLDOUTS.sha256"):
            if git(tmp, "show", "main:data/" + name) != (DATA / name).read_text("utf8").strip():
                raise ValueError("bundled manifest differs " + name)
        git(tmp, "bundle", "create", bundle, "HEAD", *refs)
        versions = {ref: git(tmp, "rev-parse", ref + "^{commit}") for ref in refs}
    # Verify the complete object graph without access to the fetch repository.
    with tempfile.TemporaryDirectory() as check:
        git(check, "clone", "--quiet", "--bare", bundle, ".")
        git(check, "fsck", "--connectivity-only")
        verify_trees(check)
        for ref, version in versions.items():
            if git(check, "rev-parse", ref + "^{commit}") != version:
                raise ValueError(ref)
    info = {"project": PROJECT, "release": RELEASE, "commits": versions,
            "physx_trees": trees, "binary_source": FIXED["heads/vulkan-frame-m220"],
            "sha256": {path.relative_to(folder).as_posix(): digest(path)
                       for path in [bundle, *sorted(target.iterdir())]}}
    receipt = folder / "transport.json"
    receipt.write_text(json.dumps(info, indent=2) + "\n", "utf8")
    print("Ready. Record the transport.json SHA-256 separately:", digest(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("--assets", type=Path, help="reuse six downloaded assets instead of gh")
    parser.add_argument("--development", action="store_true", help="also fetch " + ", ".join(DEVELOPMENT))
    args = parser.parse_args()
    collect(args.out.resolve(), args.assets, args.development)
