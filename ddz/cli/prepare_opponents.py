"""Install pinned evaluation assets in third_party only. Run explicitly on Linux/WSL x86-64."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from ddz.eval import assets

PY37 = "python-3.7.16-h7a1cb2a_0.tar.bz2"
PY37_HASH = "e151c370b49bc7b8970ada28d3094bab8c4b0be0a8a0771e6de19f414bd258a6"
ORT_ORIGINAL = "6b2bcd69b2cdd043e09ac89ef29731855b02c8b16d0eb68d7902b9aec886207f"


def download(url: str, path: Path, expected: str):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            target = Path(td) / path.name
            with urlopen(url, timeout=90) as response, target.open("xb") as out:
                shutil.copyfileobj(response, out)
            assets.verify(target, expected)
            target.rename(path)
    assets.verify(path, expected)


def runtime(archive: Path | None):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The released PerfectDou encoder requires Linux x86-64")
    dest = assets.PERFECT_PYTHON.parents[1]
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=assets.ROOT) as td:
            folder = Path(td) / "runtime"
            if archive is None:
                archive = Path(td) / PY37
                download(f"https://repo.anaconda.com/pkgs/main/linux-64/{PY37}", archive, PY37_HASH)
            assets.verify(archive, PY37_HASH)
            # Only the interpreter and the standard library, no activation scripts.
            with tarfile.open(archive, "r:bz2") as tar:
                for f in tar:
                    if f.isfile() and (f.name == "bin/python3.7" or (
                            f.name.startswith("lib/python3.7/") and
                            "/test/" not in f.name and f.name.endswith((".py", ".so")))):
                        tar.extract(f, folder, filter="data")
            site = folder / "lib/python3.7/site-packages"
            subprocess.run(["uv", "pip", "install", "--link-mode=copy", "--target", str(site), "--python-version", "3.7",
                            "--only-binary", ":all:", "--no-deps", "numpy==1.21.6",
                            "onnxruntime==1.7.0", "protobuf==3.20.3", "flatbuffers==1.12",
                            "six==1.16.0"], check=True)
            lib = next((site / "onnxruntime/capi").glob("onnxruntime_pybind11_state*.so"))
            # The 1.7 Linux wheel requests an executable stack. Remove PF_X from
            # PT_GNU_STACK for recent glibc. Verify both exact binaries.
            if assets.digest(lib) == ORT_ORIGINAL:
                data = bytearray(lib.read_bytes())
                if data[512:520] != bytes.fromhex("51e5746407000000"):
                    raise RuntimeError("Unexpected ELF header")
                data[516] = 6
                lib.write_bytes(data)
            assets.verify(lib, assets.ORT_NX)
            assets.verify(folder / "bin/python3.7", assets.PYTHON_SHA256)
            folder.rename(dest)
    assets.perfect_runtime()
    subprocess.run([str(assets.PERFECT_PYTHON), "-I", "-B", "-c",
                    "import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)"],
                   check=True, env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-perfect-runtime", action="store_true")
    parser.add_argument("--python-archive", type=Path, help="Optional local copy of " + PY37)
    args = parser.parse_args(argv)
    root = assets.ROOT
    root.mkdir(exist_ok=True)
    for name, (repo, commit, _) in assets.SOURCES.items():
        path = root / name
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root) as td:
                staged = Path(td) / name
                subprocess.run(["git", "init", "-q", str(staged)], check=True)
                subprocess.run(["git", "-C", str(staged), "fetch", "--depth=1",
                                f"https://github.com/{repo}.git", commit], check=True)
                subprocess.run(["git", "-C", str(staged), "checkout", "--detach", commit], check=True)
                staged.rename(path)
        print(name, assets.source(name)["sha256"], flush=True)
    for role, expected in zip(assets.ROLES, assets.WEIGHTS["douzero-wp"][2], strict=True):
        rel = f"douzero_WP/{role}.ckpt"
        download(f"https://raw.githubusercontent.com/{assets.WP_MIRROR}/baselines/{rel}", root / rel, expected)
    for name in assets.WEIGHTS:
        print(name, assets.weights(name)[1]["sha256"], flush=True)
    if not args.skip_perfect_runtime:
        runtime(args.python_archive)


if __name__ == "__main__":
    main()
