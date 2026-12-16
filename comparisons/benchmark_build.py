"""Record the framework actually selected by a comparison's CMake configuration."""
import hashlib
from pathlib import Path


def framework_build_metadata(build):
    cache = {}
    for line in (Path(build) / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(("#", "//")) or "=" not in line or ":" not in line:
            continue
        key, value = line.split("=", 1)
        cache[key.split(":", 1)[0]] = value
    package = cache.get("mlxf_DIR")
    artifacts = {}
    if package:
        directory = Path(package).resolve()
        # Installed packages live under <prefix>/lib[64]/cmake/mlxf.
        if directory.name == "mlxf" and directory.parent.name == "cmake":
            prefix = directory.parents[2]
            candidates = list(prefix.glob("lib*/libmlxf.*")) + list(prefix.rglob("mlxf.mod"))
            for candidate in candidates:
                if candidate.is_file():
                    artifacts[str(candidate.resolve())] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    return {
        "framework_cmake_package": package,
        "framework_artifacts": artifacts,
        "dependency_cmake_packages": {
            key: cache[key] for key in ("MLXC_ROOT", "MLXC_DIR", "MLX_DIR", "OpenCV_DIR") if key in cache
        },
        "build_metadata_helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
