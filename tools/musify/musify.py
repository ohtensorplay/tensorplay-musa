#!/usr/bin/env python3
"""Deterministic, token-aware, two-level incremental CUDA -> MUSA stager.

Design principles (inspired by tensorplay-main/tools/amd_build/build_amd.py):
  1. Token-aware lexing: separates comments, string/char literals, `#include`
     directives, and standalone identifiers so translations NEVER corrupt
     comments, error messages, or partial identifier substrings.
  2. Arch-safe warp-size handling: never hardcodes warpSize=32 across fatbins
     (`mp_22` S4000 uses warpSize=128; `mp_31`/`mp_32` S5000+ use warpSize=32).
  3. Two-level incremental caching (100% Ninja + ccache hot):
     - L1 fast-skip stamp (`.tp_musify_stamp.json`): hashes tool/mapping/compat
       bytes + input `(relpath, size, mtime_ns)`. Unchanged inputs -> 0 ms skip.
     - L2 byte-diff sync: stages into a temp directory and writes destination
       files ONLY when bytes differ, preserving mtimes on every untouched file.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from .mappings import INCLUDE_MAP, PASSTHROUGH_IDENTIFIERS, PREFIX_RULES, SYMBOL_MAP
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mappings import INCLUDE_MAP, PASSTHROUGH_IDENTIFIERS, PREFIX_RULES, SYMBOL_MAP

_STAMP_FILENAME = ".tp_musify_stamp.json"
_TEXT_SUFFIXES = {".h", ".hpp", ".cuh", ".muh", ".cpp", ".cc", ".cu", ".mu", ".in"}

# Single-pass C++ lexer capturing comments, raw/normal strings, chars,
# `#include` lines, and identifiers with zero catastrophic backtracking.
_TOKEN_RE = re.compile(
    r"""
    (?P<line_comment>//[^\n]*)
  | (?P<block_comment>/\*[^*]*(?:\*(?!/)[^*]*)*\*/)
  | (?P<include>^[ \t]*\#[ \t]*include[ \t]*(?P<inc_open>[<"])(?P<inc_path>[^">]+)(?P<inc_close>[">]))
  | (?P<string>"[^"\\]*(?:\\.[^"\\]*)*")
  | (?P<char>'[^'\\]*(?:\\.[^'\\]*)*')
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.MULTILINE | re.VERBOSE,
)


def _translate_identifier(ident: str) -> str:
    if ident in PASSTHROUGH_IDENTIFIERS:
        return ident
    mapped = SYMBOL_MAP.get(ident)
    if mapped is not None:
        return mapped
    for prefix, replacement in PREFIX_RULES:
        if ident.startswith(prefix) and len(ident) > len(prefix):
            return replacement + ident[len(prefix) :]
    return ident


def _translate_include_path(inc_open: str, inc_path: str, inc_close: str) -> str:
    exact = INCLUDE_MAP.get(inc_path)
    if exact is not None:
        delim, target = exact
        close = ">" if delim == "<" else '"'
        return f"{delim}{target}{close}"
    # Local/project headers: rename cuda/CUDA path components and .cuh -> .muh
    parts = inc_path.split("/")
    new_parts = []
    for i, part in enumerate(parts):
        if i == len(parts) - 1:
            stem, dot, ext = part.rpartition(".")
            if not dot:
                stem, ext = part, ""
            new_stem = stem.replace("cuda", "musa").replace("CUDA", "MUSA")
            new_ext = "muh" if ext == "cuh" else ext
            new_parts.append(f"{new_stem}.{new_ext}" if dot else new_stem)
        else:
            new_parts.append(part.replace("cuda", "musa").replace("CUDA", "MUSA"))
    return f"{inc_open}{'/'.join(new_parts)}{inc_close}"


def musify_text(text: str) -> str:
    """Translate one C++/CUDA source string to MUSA deterministically."""

    def _replace(match: re.Match[str]) -> str:
        if match.group("ident") is not None:
            return _translate_identifier(match.group("ident"))
        if match.group("include") is not None:
            full = match.group("include")
            inc_open = match.group("inc_open")
            inc_path = match.group("inc_path")
            inc_close = match.group("inc_close")
            prefix_end = match.start("inc_open") - match.start("include")
            prefix = full[:prefix_end]
            return prefix + _translate_include_path(inc_open, inc_path, inc_close)
        # Comments, string literals, and character literals pass through untouched!
        return match.group(0)

    return _TOKEN_RE.sub(_replace, text)


def musify_path(rel_path: str) -> str:
    """Apply deterministic CUDA -> MUSA path & extension renaming."""
    p = Path(rel_path)
    parts = list(p.parts)
    if not parts:
        return rel_path
    new_dirs = [part.replace("cuda", "musa").replace("CUDA", "MUSA") for part in parts[:-1]]
    fname = parts[-1]
    stem, dot, ext = fname.rpartition(".")
    if not dot:
        stem, ext = fname, ""
    new_stem = stem.replace("cuda", "musa").replace("CUDA", "MUSA")
    if ext == "cu":
        new_ext = "mu"
    elif ext == "cuh":
        new_ext = "muh"
    else:
        new_ext = ext
    new_fname = f"{new_stem}.{new_ext}" if dot else new_stem
    return "/".join([*new_dirs, new_fname])


def _write_compat_shims(staging_root: Path) -> None:
    compat_src = Path(__file__).resolve().parent / "compat"
    if not compat_src.is_dir():
        return
    compat_dst = staging_root / "tp_musa_compat"
    compat_dst.mkdir(parents=True, exist_ok=True)
    for item in sorted(compat_src.iterdir()):
        if item.is_file():
            (compat_dst / item.name).write_bytes(item.read_bytes())


def _is_ignored(name: str, ignore_patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in ignore_patterns)


def _compute_fingerprint(
    input_root: Path, subdirs: list[str], ignore_patterns: list[str]
) -> str:
    h = hashlib.sha256()
    tool_dir = Path(__file__).resolve().parent
    for tool_file in sorted(tool_dir.rglob("*")):
        if tool_file.is_file() and "__pycache__" not in tool_file.parts:
            rel = tool_file.relative_to(tool_dir).as_posix()
            h.update(f"TOOL:{rel}:".encode())
            h.update(tool_file.read_bytes())
            h.update(b"\n")

    h.update(f"SUBS:{','.join(sorted(subdirs))}|IGN:{','.join(sorted(ignore_patterns))}\n".encode())
    entries: list[str] = []
    for sub in sorted(subdirs):
        base = input_root / sub if sub != "." else input_root
        if not base.exists():
            continue
        for cur_root, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not _is_ignored(d, ignore_patterns))
            for fname in sorted(filenames):
                if _is_ignored(fname, ignore_patterns):
                    continue
                fpath = Path(cur_root) / fname
                if fpath.suffix not in _TEXT_SUFFIXES:
                    continue
                st = fpath.stat()
                rel = fpath.relative_to(input_root).as_posix()
                entries.append(f"{rel}:{st.st_mtime_ns}:{st.st_size}")
    h.update("\n".join(entries).encode())
    return h.hexdigest()


def _stage_into(
    input_root: Path, work_dir: Path, subdirs: list[str], ignore_patterns: list[str]
) -> dict[str, str]:
    """Translate all matching files into `work_dir` and return `{out_rel: sha256}`."""
    _write_compat_shims(work_dir)
    manifest: dict[str, str] = {}

    for sub in sorted(subdirs):
        base = input_root / sub if sub != "." else input_root
        if not base.exists():
            continue
        for cur_root, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not _is_ignored(d, ignore_patterns))
            for fname in sorted(filenames):
                if _is_ignored(fname, ignore_patterns):
                    continue
                src_path = Path(cur_root) / fname
                if src_path.suffix not in _TEXT_SUFFIXES:
                    continue
                rel = src_path.relative_to(input_root).as_posix()
                dst_rel = musify_path(rel)
                dst_path = work_dir / dst_rel
                dst_path.parent.mkdir(parents=True, exist_ok=True)
                raw = src_path.read_text(encoding="utf-8", errors="surrogateescape")
                translated = musify_text(raw)
                data = translated.encode("utf-8", errors="surrogateescape")
                dst_path.write_bytes(data)
                manifest[dst_rel] = hashlib.sha256(data).hexdigest()

    return manifest


def _sync_incremental(src_root: Path, dst_root: Path) -> tuple[int, int, int]:
    """Sync files from `src_root` -> `dst_root` by byte diff, preserving mtimes."""
    dst_root.mkdir(parents=True, exist_ok=True)
    produced: set[str] = set()
    written = 0
    unchanged = 0
    removed = 0

    for src_path in sorted(src_root.rglob("*")):
        if not src_path.is_file():
            continue
        rel = src_path.relative_to(src_root)
        produced.add(rel.as_posix())
        dst_path = dst_root / rel
        new_bytes = src_path.read_bytes()
        if dst_path.is_file():
            try:
                if dst_path.read_bytes() == new_bytes:
                    unchanged += 1
                    continue
            except OSError:
                pass
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")
        tmp.write_bytes(new_bytes)
        os.replace(tmp, dst_path)
        written += 1

    for dst_path in list(dst_root.rglob("*")):
        if not dst_path.is_file():
            continue
        if dst_path.parent == dst_root and dst_path.name in (_STAMP_FILENAME, "musify_manifest.json"):
            continue
        rel_posix = dst_path.relative_to(dst_root).as_posix()
        if rel_posix not in produced:
            dst_path.unlink()
            removed += 1

    for dst_dir in sorted(
        (p for p in dst_root.rglob("*") if p.is_dir()),
        key=lambda p: len(p.parts),
        reverse=True,
    ):
        try:
            dst_dir.rmdir()
        except OSError:
            pass

    return written, unchanged, removed


def stage_incremental(
    input_root: Path,
    output_dir: Path,
    subdirs: list[str],
    ignore_patterns: list[str] | None = None,
    *,
    incremental: bool = True,
) -> dict[str, int | bool]:
    ignore = list(ignore_patterns or [])
    input_root = input_root.resolve()
    output_dir = output_dir.resolve()
    stamp_path = output_dir / _STAMP_FILENAME

    if incremental:
        fp = _compute_fingerprint(input_root, subdirs, ignore)
        if stamp_path.is_file():
            try:
                old = json.loads(stamp_path.read_text(encoding="utf-8"))
                if old.get("fingerprint") == fp:
                    return {"fast_skip": True, "written": 0, "unchanged": 0, "removed": 0}
            except (OSError, ValueError, TypeError):
                pass
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=".musify.tmp.", dir=str(output_dir.parent)))
        try:
            manifest = _stage_into(input_root, tmp_dir, subdirs, ignore)
            written, unchanged, removed = _sync_incremental(tmp_dir, output_dir)
            (output_dir / "musify_manifest.json").write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            stamp_path.write_text(
                json.dumps({"fingerprint": fp}, sort_keys=True) + "\n", encoding="utf-8"
            )
            return {
                "fast_skip": False,
                "written": written,
                "unchanged": unchanged,
                "removed": removed,
            }
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _stage_into(input_root, output_dir, subdirs, ignore)
    (output_dir / "musify_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {"fast_skip": False, "written": len(manifest), "unchanged": 0, "removed": 0}


def check_determinism(
    input_root: Path, subdirs: list[str], ignore_patterns: list[str]
) -> bool:
    """Run musify twice into fresh temp dirs and assert byte-identical manifests."""
    with tempfile.TemporaryDirectory(prefix="musify_det_") as td:
        d1 = Path(td) / "run1"
        d2 = Path(td) / "run2"
        stage_incremental(input_root, d1, subdirs, ignore_patterns, incremental=False)
        stage_incremental(input_root, d2, subdirs, ignore_patterns, incremental=False)
        m1 = (d1 / "musify_manifest.json").read_text(encoding="utf-8")
        m2 = (d2 / "musify_manifest.json").read_text(encoding="utf-8")
        return m1 == m2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic CUDA -> MUSA source stager")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--subdir", action="append", default=None)
    parser.add_argument("--ignore", action="append", default=None)
    parser.add_argument("--incremental", action="store_true")
    parser.add_argument("--check-determinism", action="store_true")
    args = parser.parse_args(argv)

    subdirs = args.subdir or ["."]
    ignores = args.ignore or []
    if args.check_determinism:
        ok = check_determinism(args.input_root, subdirs, ignores)
        print("musify determinism: OK" if ok else "musify determinism: MISMATCH")
        return 0 if ok else 1

    res = stage_incremental(
        args.input_root,
        args.output_dir,
        subdirs,
        ignores,
        incremental=args.incremental,
    )
    if res["fast_skip"]:
        print("Incremental musify: 0 updated (inputs unchanged, fast skip)")
    else:
        print(
            f"Incremental musify: {res['written']} updated, "
            f"{res['unchanged']} unchanged, {res['removed']} removed"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
