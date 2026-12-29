"""Custom operator extension contract for the MUSA backend.

Build-only: no device is touched, but the MUSA SDK and TensorPlay runtime
must be installed.  The heavy end-to-end kernel execution lives in
``test_musa_production.py``.
"""

import ctypes
import os
import subprocess
import sys
import textwrap

import pytest

from tests.conftest import has_real_musa_sdk

if not has_real_musa_sdk():
    pytest.skip("Real MUSA SDK required (hardware tier)", allow_module_level=True)

tp = pytest.importorskip("tensorplay")
tensorplay_musa = pytest.importorskip("tensorplay_musa")

from tensorplay_musa.utils import cpp_extension as ext
from tensorplay_musa.utils.cpp_extension import (
    load_custom_ops,
    load_inline,
    resolve_symbol,
)


def test_arch_list_is_validated(monkeypatch):
    monkeypatch.setenv("TP_MUSA_ARCH_LIST", "22;31")
    assert tensorplay_musa._build.arch_flags() == [
        "--offload-arch=mp_22",
        "--offload-arch=mp_31",
    ]
    assert tensorplay_musa._build.march_type() == 310
    monkeypatch.setenv("TP_MUSA_ARCH_LIST", "99")
    with pytest.raises(ValueError):
        tensorplay_musa._build.arch_flags()


def test_depfile_parser_handles_escaped_spaces():
    assert ext._parse_depfile("obj.o: a.cpp /tmp/x\\ y.h b.h\n") == [
        "a.cpp",
        "/tmp/x y.h",
        "b.h",
    ]


def test_load_inline_header_edit_rebuilds(tmp_path):
    header = tmp_path / "value.h"
    header.write_text("#define TP_TEST_VALUE 1\n")
    source = '#include "value.h"\nextern "C" int tp_value() { return TP_TEST_VALUE; }\n'

    first = load_inline(
        name="tp_musa_ext_header",
        musa_sources=source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    first.tp_value.restype = ctypes.c_int
    assert first.tp_value() == 1

    header.write_text("#define TP_TEST_VALUE 2\n")
    second = load_inline(
        name="tp_musa_ext_header",
        musa_sources=source,
        extra_include_paths=[str(tmp_path)],
        build_directory=str(tmp_path / "build"),
        is_python_module=False,
    )
    second.tp_value.restype = ctypes.c_int
    assert second.tp_value() == 2


def test_load_custom_ops_and_global_resolution(tmp_path):
    source = tmp_path / "custom.cpp"
    source.write_text('extern "C" int tp_musa_custom_marker() { return 7; }\n')
    library = tmp_path / "libcust_ops.so"
    subprocess.run(
        ["g++", "-shared", "-fPIC", "-o", str(library), str(source)], check=True
    )
    assert load_custom_ops(str(library)) == [str(library)]
    symbol = resolve_symbol("tp_musa_custom_marker")
    symbol.restype = ctypes.c_int
    assert symbol() == 7


def test_build_extension_compiles_mu_and_cpp(tmp_path):
    (tmp_path / "kern.h").write_text("#define TP_AOT_VALUE 5\n")
    (tmp_path / "kern.mu").write_text(
        '#include "kern.h"\nextern "C" int tp_aot_mu() { return TP_AOT_VALUE; }\n'
    )
    (tmp_path / "kern.cpp").write_text('extern "C" int tp_aot_cpp() { return 3; }\n')
    (tmp_path / "setup.py").write_text(
        textwrap.dedent(
            """
            from setuptools import setup
            from tensorplay_musa.utils.cpp_extension import MUSAExtension, BuildExtension

            setup(
                name="tp_musa_aot_test",
                version="0.0.0",
                ext_modules=[
                    MUSAExtension(
                        "tp_musa_aot_test",
                        sources=["kern.cpp", "kern.mu"],
                        extra_compile_args={"cxx": ["-O1"], "mcc": ["-O1"]},
                    )
                ],
                cmdclass={"build_ext": BuildExtension},
            )
            """
        )
    )
    environment = dict(os.environ)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(ext.__file__))))
    environment["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(tmp_path), repo_root, environment.get("PYTHONPATH", "")])
    )
    subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    built = next(tmp_path.glob("tp_musa_aot_test*.so"))
    library = ctypes.CDLL(str(built))
    assert library.tp_aot_mu() == 5
    assert library.tp_aot_cpp() == 3
