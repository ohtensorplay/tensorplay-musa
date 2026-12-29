#!/usr/bin/env python3
"""Verify every built object in a Ninja build directory has learned its headers.

Adapted from tensorplay-main/tools/check_depfiles.py.  A compiler cache that
drops `-MMD -MF` depfiles on hits (such as sccache) leaves objects with
`#deps 0` ("frozen objects") so header edits silently become no-ops.  `ccache`
4.x and our fallback `musa_obj_cache.sh` both preserve depfiles; this script
enforces that invariant in CI and local dev builds.

Usage:
    python tools/check_depfiles.py --build-dir build/musa-dev-mp31
    python tools/check_depfiles.py --build-dir build/musa-dev-mp31 --target _C_musa
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_DEPS_LINE = re.compile(r"#deps (\d+)(INVALID)?")

FROZEN = "frozen"
LEARNED = "learned"
STALE = "stale"


def objects_under(build_dir: Path, target: str | None) -> list[str]:
    if target:
        roots = list(build_dir.rglob(f"{target}.dir"))
        if not roots:
            # Also scan all object libraries if target is a top-level shared lib
            objs = sorted(
                str(p.relative_to(build_dir))
                for p in build_dir.rglob("*.o")
                if "CMakeFiles" in p.parts and "CompilerId" not in str(p)
            )
            if not objs:
                sys.exit(f"no object files found under {build_dir} for target {target}")
            return objs
        found: list[str] = []
        for root in roots:
            found.extend(str(p.relative_to(build_dir)) for p in root.rglob("*.o"))
        if found:
            return sorted(found)
    objs = sorted(
        str(p.relative_to(build_dir))
        for p in build_dir.rglob("*.o")
        if ("CMakeFiles" in p.parts or "musa_device_objects" in p.parts)
        and "CompilerId" not in str(p)
        and "CMakeTmp" not in str(p)
    )
    if not objs:
        sys.exit(f"no built object files found under {build_dir}")
    return objs


def classify(build_dir: Path, obj: str) -> tuple[str, bool]:
    proc = subprocess.run(
        ["ninja", "-t", "deps", obj],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    first = proc.stdout.splitlines()[0] if proc.stdout else ""
    match = _DEPS_LINE.search(first)
    if proc.returncode != 0 or match is None:
        return STALE, False
    return (FROZEN if int(match.group(1)) == 0 else LEARNED), bool(match.group(2))


def source_of(build_dir: Path, obj: str) -> str | None:
    proc = subprocess.run(
        ["ninja", "-t", "commands", obj],
        cwd=build_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    for line in reversed(proc.stdout.splitlines()):
        argv = shlex.split(line)
        if "-c" in argv:
            idx = argv.index("-c")
            if idx + 1 < len(argv):
                return argv[idx + 1]
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build/musa-dev-mp31"))
    parser.add_argument("--target", default=None)
    parser.add_argument("--sources", action="store_true")
    args = parser.parse_args(argv)

    build_dir = args.build_dir
    if not (build_dir / "build.ninja").is_file():
        sys.exit(f"{build_dir} is not a Ninja build directory")

    every = objects_under(build_dir, args.target)
    with ThreadPoolExecutor(max_workers=8) as pool:
        states = list(pool.map(lambda obj: classify(build_dir, obj), every))

    frozen: list[str] = []
    stale: list[str] = []
    broken: list[str] = []
    for obj, (state, dep_missing) in zip(every, states):
        if state == FROZEN:
            frozen.append(obj)
        elif state == STALE:
            stale.append(obj)
        elif dep_missing:
            broken.append(obj)

    label = args.target or "all"
    learned = len(every) - len(frozen) - len(stale)
    print(
        f"{label}: {len(frozen)} frozen (0-dep), {learned} learned, "
        f"{len(stale)} stale out of {len(every)} objects"
    )
    if broken:
        print(f"  {len(broken)} objects reference deleted headers (will rebuild on next pass)")

    if not frozen:
        return 0

    for obj in frozen:
        print(f"  FROZEN: {obj}")
        if args.sources:
            print(f"      <- {source_of(build_dir, obj) or 'unknown source'}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
