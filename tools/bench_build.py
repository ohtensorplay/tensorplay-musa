#!/usr/bin/env python3
"""Benchmark tensorplay-musa CMake + Ninja + ccache build times.

Measures:
  1. Cold clean build (fresh build dir + fresh ccache)
  2. Warm no-op build (proves zero unnecessary rebuilds)
  3. 1-file incremental rebuild (modifies 1 real symbol in a .cpp TU, verifying
     only the edited TU and fast relink run)
  4. Warm-ccache clean build (wiped build dir, hot ccache — verifies ccache hit rate)
  5. Depfile health check (`tools/check_depfiles.py` == 0 frozen objects)

Usage:
    python tools/bench_build.py --preset musa-perf-mp22
    python tools/bench_build.py --preset musa-dev-mp22 --target-cpp MusaRuntime.cpp
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], env: dict[str, str], verbose: bool) -> tuple[float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if verbose:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
        )
    return elapsed, proc.stdout + proc.stderr


def _edit_and_restore(cpp_path: Path, fn):
    original = cpp_path.read_text(encoding="utf-8")
    marker = f'\nextern "C" int _tp_musa_bench_nonce_{time.time_ns()}(void) {{ return 42; }}\n'
    try:
        cpp_path.write_text(original + marker, encoding="utf-8")
        return fn()
    finally:
        cpp_path.write_text(original, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="musa-dev-mp31", help="CMake preset to benchmark")
    parser.add_argument(
        "--target-cpp",
        default="MusaRuntime.cpp",
        help="tensorplay_musa/csrc/*.cpp file to mutate for 1-file incremental timing",
    )
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    target_cpp = REPO_ROOT / "tensorplay_musa" / "csrc" / args.target_cpp
    if not target_cpp.is_file():
        raise SystemExit(f"Target file not found: {target_cpp}")

    scratch = Path(tempfile.mkdtemp(prefix="tp_musa_bench_"))
    build_dir = scratch / "build"
    ccache_dir = scratch / "ccache"
    ccache_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "TENSORPLAY_DEVICE_BACKEND_AUTOLOAD": "0",
            "CCACHE_DIR": str(ccache_dir),
            "CCACHE_COMPILERCHECK": "content",
            "CCACHE_SLOPPINESS": "pch_defines,time_macros,include_file_mtime",
            "CCACHE_COMPRESS": "1",
            "CCACHE_COMPRESSLEVEL": "1",
            "CCACHE_NOHASHDIR": "1",
            "MAX_JOBS": str(args.jobs),
        }
    )

    results: list[tuple[str, float]] = []
    try:
        print(f"[1/5] Configure + cold clean build (preset={args.preset}, -j{args.jobs})...", flush=True)
        t_cfg, _ = _run(["cmake", "--preset", args.preset, "-B", str(build_dir)], env, args.verbose)
        t_cold, _ = _run(["cmake", "--build", str(build_dir), f"-j{args.jobs}"], env, args.verbose)
        results.append(("Configure", t_cfg))
        results.append(("Cold clean build", t_cold))
        print(f"      -> configure={t_cfg:.2f}s, build={t_cold:.2f}s", flush=True)

        print("[2/5] Warm no-op rebuild...", flush=True)
        t_noop, noop_out = _run(["cmake", "--build", str(build_dir), f"-j{args.jobs}"], env, args.verbose)
        results.append(("Warm no-op build", t_noop))
        print(f"      -> {t_noop:.3f}s ({noop_out.strip().splitlines()[-1] if noop_out.strip() else 'ok'})", flush=True)

        print(f"[3/5] 1-file incremental rebuild ({args.target_cpp})...", flush=True)
        t_inc, inc_out = _edit_and_restore(
            target_cpp,
            lambda: _run(["cmake", "--build", str(build_dir), f"-j{args.jobs}"], env, args.verbose),
        )
        results.append((f"1-file inc ({args.target_cpp})", t_inc))
        edges = [ln for ln in inc_out.splitlines() if ln.strip().startswith("[")]
        print(f"      -> {t_inc:.2f}s ({len(edges)} Ninja step(s) executed)", flush=True)

        print("[4/5] Warm-ccache clean build (wiped build dir, hot ccache)...", flush=True)
        shutil.rmtree(build_dir, ignore_errors=True)
        if shutil.which("ccache"):
            subprocess.run(["ccache", "-z"], env=env, capture_output=True, check=False)
        _run(["cmake", "--preset", args.preset, "-B", str(build_dir)], env, args.verbose)
        t_warm, _ = _run(["cmake", "--build", str(build_dir), f"-j{args.jobs}"], env, args.verbose)
        results.append(("Warm-ccache clean build", t_warm))
        hit_summary = ""
        if shutil.which("ccache"):
            st = subprocess.run(["ccache", "-s"], env=env, capture_output=True, text=True, check=False)
            hit_summary = next((ln.strip() for ln in st.stdout.splitlines() if "Hits:" in ln), "")
        print(f"      -> {t_warm:.2f}s  ({hit_summary})", flush=True)

        print("[5/5] Depfile health verification (0 frozen objects)...", flush=True)
        t_dep, dep_out = _run(
            [sys.executable, str(REPO_ROOT / "tools" / "check_depfiles.py"), "--build-dir", str(build_dir)],
            env,
            args.verbose,
        )
        print(f"      -> {dep_out.strip()} ({t_dep:.2f}s)", flush=True)

        print("\n=== TENSORPLAY-MUSA BUILD BENCHMARK SUMMARY ===")
        for label, secs in results:
            speedup = f" ({t_cold / secs:.1f}x vs cold)" if secs > 0 and label != "Cold clean build" else ""
            print(f"  {label:<32s} {secs:6.2f}s{speedup}")
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
