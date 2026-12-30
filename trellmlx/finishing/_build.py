"""Build the small host bridges lazily. No Python or MLX ABI linkage."""
from __future__ import annotations

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile


@lru_cache
def native_library(directory: str, sources: tuple[str, ...]) -> ctypes.CDLL:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("MLX remeshing needs an Apple Silicon Mac")
    root = Path(__file__).resolve().parent / directory
    flags = ["-std=c++17", "-O3", "-dynamiclib"]
    if any(src.endswith(".mm") for src in sources):
        flags += ["-fobjc-arc", "-framework", "Metal", "-framework", "Foundation"]
    key = hashlib.sha256(repr((platform.mac_ver(), flags, sources)).encode())
    key.update(Path(__file__).read_bytes())
    for path in sorted(root.iterdir()):
        if path.suffix in {".cpp", ".mm", ".h", ".hpp", ".metal"}:
            key.update(path.name.encode())
            key.update(path.read_bytes())
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / "Library/Caches")) / "trellis2mlx"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    lib = cache / f"{directory}-{key.hexdigest()}.dylib"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            build = Path(tmp)
            if directory == "mesh_native":
                # Build one translation unit for runtime Metal compilation. This
                # works with the Command Line Tools alone, without xcrun metal.
                shaders = [root / "dtypes.metal", *sorted(set(root.glob("*.metal")) - {root / "dtypes.metal"})]
                msl = "\n".join(p.read_text().replace('#include "dtypes.metal"', '') for p in shaders)
                (build / "shaders.h").write_text('static constexpr char source[] = R"MSL(' + msl + ')MSL";\n')
            cmd = ["/usr/bin/clang++", *flags, "-I", tmp, *sources, "-o", str(build / lib.name)]
            try:
                subprocess.run(cmd, cwd=root, check=True, stderr=subprocess.PIPE, text=True)
            except (OSError, subprocess.CalledProcessError) as e:
                detail = e.stderr if isinstance(e, subprocess.CalledProcessError) else str(e)
                raise RuntimeError(f"Could not build {directory} with Apple Command Line Tools.\n{detail}") from e
            os.replace(build / lib.name, lib)
    return ctypes.CDLL(str(lib))
