"""Build VTC's pinned Enzyme-JAX wheel and install it into the running Python."""

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


REPOSITORY = "https://github.com/EnzymeAD/Enzyme-JAX.git"
BRANCH = "vim/triton-ad-wheel"
REVISION = "4c6af6976713fcd16328916bae26b5df0a722fa0"
ROOT = Path(__file__).resolve().parents[1]


def checkout(source):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=source, text=True).strip()

    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "--no-tags",
                        REPOSITORY, source], check=True)
        # The staging branch can advance independently of VTC's wheel pin.
        if git("rev-parse", "HEAD") != REVISION:
            git("fetch", "--depth", "1", "origin", REVISION)
            git("checkout", "--detach", REVISION)

    if not (source / ".git").exists() or git("rev-parse", "HEAD") != REVISION or git("status", "--porcelain"):
        raise SystemExit(f"Expected a clean checkout of {REVISION} at {source}. "
                         "Choose a new directory with --source-dir.")


def main():
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", action="store_true", help="install with uv pip instead of python -m pip")
    parser.add_argument("--source-dir", type=Path, default=cache / "vtc" / f"Enzyme-JAX-{REVISION[:12]}",
                        help="directory to clone into or reuse for incremental builds")
    parser.add_argument("bazel_args", nargs="*", help="extra Bazel build flags after --")
    args = parser.parse_args()
    tools = ["git", "bazel"]
    if args.uv:
        tools.append("uv")
    elif find_spec("pip") is None:
        parser.error("This Python has no pip. Use --uv to install with uv.")
    for tool in tools:
        if not shutil.which(tool):
            parser.error(f"{tool} is required on PATH")

    with (ROOT / "pyproject.toml").open("rb") as metadata:
        deps = tomllib.load(metadata)["project"]["dependencies"]
    (version,) = (dep.removeprefix("enzyme-ad==") for dep in deps if dep.startswith("enzyme-ad=="))
    source = args.source_dir.resolve()
    checkout(source)
    major, minor = sys.version_info[:2]
    subprocess.run(["bazel", "build", "--config=public_cache", *args.bazel_args,
                    f"--repo_env=HERMETIC_PYTHON_VERSION={major}.{minor}", "//:wheel"],
                   cwd=source, check=True)

    pattern = f"enzyme_ad-{version}-py{major}{minor}-*.whl"
    wheels = list((source / "bazel-bin").glob(pattern))
    if len(wheels) != 1:
        raise SystemExit(f"Expected one {pattern} in {source / 'bazel-bin'}, found {len(wheels)}")
    if args.uv:
        installer = ["uv", "pip", "install", "--python", sys.executable]
    else:
        installer = [sys.executable, "-m", "pip", "install"]
    subprocess.run([*installer, wheels[0]], check=True)


if __name__ == "__main__":
    main()
