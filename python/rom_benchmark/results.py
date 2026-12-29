"""Results files that always say where their numbers came from."""

import json
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LIBRARIES = ("numpy", "scipy", "scikit-learn", "pydmd", "torch")
GENERATED = (":!results", ":!docs/figures")
PROVENANCE_KEYS = ("seed", "git", "python", "libraries", "cpp", "hardware")


def _run(*command):
    return subprocess.run(
        command, cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.strip()


def _library_versions():
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _cpu_name():
    if platform.system() == "Darwin":
        return _run("sysctl", "-n", "machdep.cpu.brand_string")
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def _hardware():
    # The hostname is left out on purpose: it identifies a person, not a machine type.
    return {
        "system": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "logical_cores": os.cpu_count(),
        "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
    }


def cpp_program(name, build_dir=None):
    """Path of a program from the C++ build."""
    build = Path(build_dir or os.environ.get("ROM_BUILD_DIR", REPO / "build"))
    return str(build.resolve() / name)


def cpp_build_info(build_dir=None):
    """What the C++ build says about itself, from the build_info program."""
    return json.loads(_run(cpp_program("build_info", build_dir)))


def provenance(seed, build_dir=None):
    return {
        "seed": seed,
        "git": {
            # The tree, not the commit: merging by rebase rewrites commit hashes
            # but keeps the tree, which identifies the source files themselves.
            "tree": _run("git", "rev-parse", "HEAD^{tree}"),
            # Numbers from uncommitted code cannot be traced back, so say so.
            # Generated files do not count, or a second script would always be dirty.
            "dirty": bool(_run("git", "status", "--porcelain", "--", ".", *GENERATED)),
        },
        "python": platform.python_version(),
        "libraries": _library_versions(),
        "cpp": cpp_build_info(build_dir),
        "hardware": _hardware(),
    }


def write_results(path, data, *, seed, build_dir=None):
    """Write data as JSON with its provenance. NaN and infinity are refused.

    A failed run must be recorded as an explicit status, because NaN is not
    valid JSON and is easy to drop without noticing.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    content = {"provenance": provenance(seed, build_dir), "data": data}
    text = json.dumps(content, indent=2, sort_keys=True, allow_nan=False)
    Path(path).write_text(text + "\n")


def read_results(path):
    """Read a results file, refusing one without complete provenance."""
    content = json.loads(Path(path).read_text())
    missing = [k for k in PROVENANCE_KEYS if k not in content.get("provenance", {})]
    if missing:
        raise ValueError(f"{path} has no provenance for: {', '.join(missing)}")
    return content
