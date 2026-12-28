"""Check this VTC install and run the PyTorch example without installing packages."""

from importlib import metadata
import os
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    print(f"Python {sys.version.split()[0]} at {sys.executable}", flush=True)
    if sys.version_info < (3, 11):
        sys.exit("Use Python 3.11 or later and check the compiler wheel's Python tag.")

    import tomllib

    versions = {}
    for name in ("vtc", "enzyme-ad", "torch", "triton"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
        print(f"{name} {versions[name] or 'missing'}", flush=True)

    project = ROOT / "pyproject.toml"
    if project.exists():
        with project.open("rb") as file:
            config = tomllib.load(file)["project"]
        target = config["version"]
        requirements = config["dependencies"]
    else:
        pins = (ROOT / "requirements.txt").read_text().splitlines()
        target, = (line.removeprefix("vtc==") for line in pins if line.startswith("vtc=="))
        requirements = metadata.requires("vtc") if versions["vtc"] else []

    if versions["vtc"] != target:
        sys.exit(f"Expected vtc=={target}. Follow this distribution's README with this Python.")
    if not all(versions.values()):
        sys.exit("Install the missing packages using this distribution's README.")

    try:
        from packaging.requirements import Requirement
    except ModuleNotFoundError:
        sys.exit("Install packaging in this Python to check dependency versions.")

    for dependency in requirements:
        req = Requirement(dependency)
        if req.name in versions and not req.marker and versions[req.name] not in req.specifier:
            sys.exit(f"Expected {req}. Use the matching environment and compiler wheel.")

    try:
        import torch
        import vtc
        import enzyme_ad.jax.enzyme_call  # noqa: F401
    except (ImportError, OSError) as exc:
        sys.exit(f"Import failed in {sys.executable}: {exc}")

    print(f"Imported VTC from {vtc.__file__}", flush=True)
    if torch.version.cuda is None or not torch.cuda.is_available():
        sys.exit("CUDA unavailable to PyTorch. Check the CUDA build, device visibility and "
                 "driver in this environment. No GPU checks ran.")

    print(f"Testing on {torch.cuda.get_device_name()}", flush=True)
    print("TRITON_PTXAS_PATH =", os.environ.get("TRITON_PTXAS_PATH", "Triton default"), flush=True)
    runpy.run_path(str(ROOT / "examples/torch_square.py"), run_name="__main__")
    print("PASS: square forward, backward and JVP")


if __name__ == "__main__":
    main()
