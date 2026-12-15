"""Content pins for the three external reference players (Linux x86-64)."""
from __future__ import annotations

from hashlib import file_digest, sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / "third_party"
ROLES = ("landlord", "landlord_down", "landlord_up")
SOURCES = {
    "DouZero": ("kwai/DouZero", "718a5c920bf3361e34178a38f3b80458e176b351",
                "046162b0fea023635186b220f00fa2a26f23f8b9b88323a107fb03e4f7b69549"),
    "PerfectDou": ("Netease-Games-AI-Lab-Guangzhou/PerfectDou",
                   "594404922ee3810e2d84b80bb2c2846cb20e5390",
                   "20127c3cd41a51e1ab09cacaa8fb684061f368fd2165961a3e23e452467bca5c"),
}
WP_MIRROR = "pineoncellar/DouZero_API/ca8c841552e08d602ad326d2c7450b683bf41226"
WEIGHTS = {
    "douzero-adp": ("PerfectDou/perfectdou/model/douzero/douzero_ADP", "ckpt", (
        "6f2971813495e9c509cbd4a101213c49587472942fa0f018d04c139a6a647c2d",
        "c173dbe30258f19b6392c30ab1e330b6b3090bbd9ccdc89a9b18123a6ab6e2d9",
        "7fb7c495ff095db2ddadd8f9f8fd53cad840211578dabc83bbcc8d75085f843e",
    )),
    "douzero-wp": ("douzero_WP", "ckpt", (
        "132e26479fcb69f457ddbf1ad32a7bdc3aa73cde80a28cc91f29a62c6075955a",
        "964720faf583f4905662c94aaf73b1a97352b76ae3686fcc949beabbacdd95d1",
        "b849ea518e66f088d635d3a29956da880f7b5ca89fabc5f70fc356c106ca6a15",
    )),
    "perfectdou": ("PerfectDou/perfectdou/model/perfectdou", "onnx", (
        "f0b7d00830416be5d99972199efc196261e1e7bb8337601ae5e4b0fbf937991c",
        "c7c19f44961dc2c9614b6f9261bc803fbc9e4fc7131f6df2d7b00bbc380562e2",
        "74a8e25e01916272e3473161226cb6d4ef7b83fdd0a7305dccc73d0d66ae0b42",
    )),
}
PERFECT_PYTHON = ROOT / "perfect-py37/bin/python3.7"
PYTHON_SHA256 = "dbe0e76486f4ca152d9ade432f8cffc636be013994346afe18e9b6e4f2aa2a80"
ORT_NX = "3357b35e03ae524b0beb0c5de9aab886992b9ba29d533990cba8ef0a62ea62af"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def verify(path: Path, expected: str):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or incorrect SHA-256 for {path}. Run python -m ddz.cli.prepare_opponents")


def perfect_runtime() -> dict:
    """Check the exact interpreter and patched inference engine before launching either."""
    verify(PERFECT_PYTHON, PYTHON_SHA256)
    capi = PERFECT_PYTHON.parents[1] / "lib/python3.7/site-packages/onnxruntime/capi"
    verify(capi / "onnxruntime_pybind11_state.cpython-37m-x86_64-linux-gnu.so", ORT_NX)
    return dict(python=PYTHON_SHA256, onnxruntime=ORT_NX)


def source(name: str) -> dict:
    repo, commit, expected = SOURCES[name]
    root = ROOT / name
    pkg = root / name.lower()
    # Includes the feature libraries and their lookup tables, even in a git-less copy.
    files = sorted([*pkg.rglob("*.py"), *pkg.rglob("*.so"), *root.glob("*.so"), *root.glob("*.json")])
    manifest = {p.relative_to(root).as_posix(): digest(p) for p in files}
    actual = sha256("".join(f"{p} {h}\n" for p, h in manifest.items()).encode()).hexdigest()
    if actual != expected:
        raise ValueError(f"Missing or modified {name} at {root}. Run python -m ddz.cli.prepare_opponents")
    return dict(repo=repo, commit=commit, sha256=actual, files=manifest)


def use_douzero() -> dict:
    meta = source("DouZero")
    base = ROOT / "DouZero"
    for mod, obj in tuple(sys.modules.items()):
        if mod == "douzero" or mod.startswith("douzero."):
            if not Path(obj.__file__).resolve().is_relative_to(base):
                raise RuntimeError(f"Unexpected preloaded {mod} from {obj.__file__}")
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    return meta


def weights(name: str):
    rel, suffix, hashes = WEIGHTS[name]
    paths = {role: ROOT / rel / f"{role}.{suffix}" for role in ROLES}
    for path, expected in zip(paths.values(), hashes, strict=True):
        verify(path, expected)
    return paths, dict(name=name, weights_sha256=dict(zip(ROLES, hashes, strict=True)),
                       sha256=sha256("".join(hashes).encode()).hexdigest(),
                       weights_source=WP_MIRROR if name == "douzero-wp" else SOURCES["PerfectDou"][1])
