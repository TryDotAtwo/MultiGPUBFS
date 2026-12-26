"""Prepare both wheels before starting the lease. No provider credentials required."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
BENCH = ("unitriangular.py", "verify_unitriangular.py", "pilot_transfer.py", "rapaport_auto.py")


def image():
    with urlopen("https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/python:pull",
                 timeout=30) as response:
        bearer = json.load(response)["token"]
    req = Request("https://registry-1.docker.io/v2/library/python/manifests/3.11-bookworm", headers={
        "Authorization": "Bearer " + bearer,
        "Accept": "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json",
    })
    with urlopen(req, timeout=30) as response:
        manifests = json.load(response)["manifests"]
    matching = [m["digest"] for m in manifests
                if m["platform"]["os"] == "linux" and m["platform"]["architecture"] == "amd64"]
    if len(matching) != 1:
        raise RuntimeError("ambiguous Python image")
    return "python@" + matching[0]


def rebuild(source, target, cache):
    # Same inputs as the linked CLI test. CUDA sources must still match the wheel index.
    sys.path.insert(0, str(source))
    from multigpubfs.native_assets import AssetManager, index_path
    from scripts.package_diagnostic_variants import cuda_source_identity

    index = json.loads(index_path().read_text())
    sm = index["production"]["86"]
    if (cuda_source_identity(source, "HEAD")["cuda_kernel_source_sha256"]
            != index["components"][sm]["build"]["cuda_kernel_source_sha256"]):
        raise RuntimeError("CUDA kernel inputs changed, build a matching library first")
    names = [index["common"], sm]
    components = AssetManager(index, cache / "assets")._components(names, time.monotonic() + 600)
    libs = cache / "libs"
    libs.mkdir()
    for name in ("libcudart.so.12", "libnccl.so.2"):
        (libs / name).symlink_to(components[names[0]] / "lib" / name)
    (libs / "libcudart.so").symlink_to("libcudart.so.12")
    env = dict(os.environ, MGBFS_CUDA_LIB_DIR=str(components[sm]), MGBFS_CUDART_LIB_DIR=str(libs),
               LD_LIBRARY_PATH=f"{components[sm]}:{libs}", CARGO_TARGET_DIR=str(cache / "target"))
    subprocess.run(["rustup", "toolchain", "install", "1.75.0", "--profile", "minimal"], check=True)
    subprocess.run(["cargo", "+1.75.0", "build", "--locked", "--release", "-p", "mgbfs-cli", "--features", "cuda"],
                   env=env, cwd=source, check=True)
    shutil.copyfile(cache / "target/release/mgbfs", target)


def make(root, dest):
    stage = dest / "stage"
    stage.mkdir(parents=True)
    spec = {"image": image()}
    # The only experimental factor is whether Python negotiates and
    # prices the alternate map. Share every byte of the native engine.
    inputs = ["git", "ls-tree", "HEAD", "--", "crates", "cuda", "Cargo.toml", "Cargo.lock", ".cargo"]
    control = subprocess.check_output(inputs, cwd=root / "before")
    if not control or control != subprocess.check_output(inputs, cwd=root / "after"):
        raise ValueError("shared binary requires identical native sources")
    for name in ("before", "after"):
        source = root / name
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=source).strip()
        if commit != os.environ[name.upper() + "_SHA"]:
            raise ValueError("unexpected revision")
        spec[name] = commit
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(stage / name), "."],
                       cwd=source, check=True)
        (wheel,) = (stage / name).glob("multigpubfs-*.whl")
        with zipfile.ZipFile(wheel) as archive:
            minimum = json.loads(archive.read("multigpubfs/native_assets.json"))["driver_minimum"]
        if type(minimum) is not int or minimum <= 0:
            raise RuntimeError("invalid minimum CUDA driver API")
        spec["driver_minimum"] = max(spec.get("driver_minimum", 0), minimum)
    bench = stage / "bench"
    bench.mkdir()
    for name in BENCH:
        shutil.copyfile(root / "after/benchmarks/preset-capacity" / name, bench / name)
    shutil.copyfile(HERE / "worker.py", stage / "worker.py")
    binary = stage / "mgbfs"
    rebuild(root / "after", binary, dest)
    spec["shared_native"] = True
    binary.chmod(0o755)
    spec["new_cli_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
    (stage / "inputs.json").write_text(json.dumps(spec))
    payload = dest / "payload.tgz"
    with tarfile.open(payload, "w:gz") as tar:
        for item in sorted(stage.rglob("*")):
            if item.is_file():
                tar.add(item, arcname=str(item.relative_to(stage)), recursive=False)
    spec["payload_sha256"] = hashlib.sha256(payload.read_bytes()).hexdigest()
    (dest / "binding.json").write_text(json.dumps(spec))
    print("STAGED", spec, payload.stat().st_size, flush=True)


if __name__ == "__main__":
    destination = Path(sys.argv[1]).resolve()
    if (destination / "binding.json").is_file():
        spec = json.loads((destination / "binding.json").read_text())
        if (any(spec.get(side) != os.environ[side.upper() + "_SHA"] for side in ("before", "after"))
                or not spec.get("shared_native")
                or hashlib.sha256((destination / "payload.tgz").read_bytes()).hexdigest() != spec["payload_sha256"]):
            raise ValueError("controller preparation mismatch")
        print("REUSED_PARENT_BUNDLE", spec["payload_sha256"])
    else:
        make(Path.cwd(), destination)
