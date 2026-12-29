#!/usr/bin/env python3
"""Static C ABI & device kernel symbol contract verifier.

Checks two strict invariants without needing MUSA hardware or a compiler:
  1. Every `tp_musa_*` C function bound through `ctypes` in Python
     (`tensorplay_musa/*.py`) is exported as `extern "C"` in
     `tensorplay_musa/csrc/*.cpp`.
  2. Every `extern "C" tp_musa_*` device kernel declared in
     `tensorplay_musa/csrc/MusaKernels.h` has a matching definition in
     `tensorplay_musa/kernels/*.mu`.

Usage:
    python tools/check_symbol_contract.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = REPO_ROOT / "tensorplay_musa"
CSRC_DIR = PKG_ROOT / "csrc"
KERNELS_DIR = PKG_ROOT / "kernels"

_FUNC_DEF_RE = re.compile(
    r"\b(?:int|void|float|double|int64_t|uint64_t|const\s+char\s*\*|void\s*\*)\s+"
    r"(tp_musa_[A-Za-z0-9_]+)\s*\([^;{]*\)\s*\{"
)
_FUNC_DECL_RE = re.compile(
    r"\b(?:int|void|float|double|int64_t|uint64_t|const\s+char\s*\*|void\s*\*)\s+"
    r"(tp_musa_[A-Za-z0-9_]+)\s*\([^;{]*\)\s*;"
)
_PY_CTYPES_REF_RE = re.compile(r"\b(?:lib|_lib|library\(\))\.(tp_musa_[A-Za-z0-9_]+)\b")
_PY_GETATTR_REF_RE = re.compile(r'getattr\([^,]+,\s*["\'](tp_musa_[A-Za-z0-9_]+)["\']')


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", " ", text)
    text = re.sub(r"//[^\n]*", " ", text)
    return text


def _collect_csrc_exports() -> set[str]:
    exports: set[str] = set()
    for path in sorted(CSRC_DIR.glob("*.cpp")):
        clean = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        exports.update(_FUNC_DEF_RE.findall(clean))
    return exports


def _collect_python_ctypes_refs() -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for path in sorted(PKG_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        found = set(_PY_CTYPES_REF_RE.findall(text)) | set(_PY_GETATTR_REF_RE.findall(text))
        for sym in found:
            refs.setdefault(sym, set()).add(path.relative_to(REPO_ROOT).as_posix())
    return refs


def _collect_device_kernel_decls() -> set[str]:
    hdr = CSRC_DIR / "MusaKernels.h"
    if not hdr.is_file():
        return set()
    clean = _strip_comments(hdr.read_text(encoding="utf-8", errors="replace"))
    return set(_FUNC_DECL_RE.findall(clean))


def _collect_mu_defs() -> set[str]:
    defs: set[str] = set()
    for path in sorted(KERNELS_DIR.glob("*.mu")):
        clean = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        defs.update(_FUNC_DEF_RE.findall(clean))
    return defs


def main() -> int:
    errors: list[str] = []

    csrc_exports = _collect_csrc_exports()
    py_refs = _collect_python_ctypes_refs()
    missing_py = sorted(sym for sym in py_refs if sym not in csrc_exports)
    if missing_py:
        for sym in missing_py:
            where = ", ".join(sorted(py_refs[sym]))
            errors.append(f"Python ctypes references missing C export `{sym}` (in {where})")

    decls = _collect_device_kernel_decls()
    mu_defs = _collect_mu_defs()

    missing_mu = sorted(decls - mu_defs)
    if missing_mu:
        errors.append(
            f"MusaKernels.h declares {len(missing_mu)} kernel(s) missing from kernels/*.mu: "
            + ", ".join(missing_mu)
        )

    print(
        f"Symbol contract summary: {len(csrc_exports)} C exports, "
        f"{len(py_refs)} Python ctypes refs, {len(decls)} device kernel decls, "
        f"{len(mu_defs)} .mu defs."
    )

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("Symbol contract: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
