"""AST/runtime import guards, sanitized numpy facade, and Windows 11 Job Object sandbox."""

from __future__ import annotations

import ast
import base64
import builtins as _builtins_mod
import ctypes
import ctypes.wintypes as wt
import dataclasses
import hashlib
import importlib.abc
import importlib.machinery
import io
import json
import msvcrt
import os
import struct
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType, MethodType, ModuleType
from typing import Any, Mapping, Sequence

# Pre-import real numpy + submodules BEFORE any worker purges sys.modules["numpy.*"] (R4).
import numpy as _real_np
import numpy.fft as _real_np_fft
import numpy.random as _real_np_random

from testbed.ledger import PriorVerificationError, PriorVerifier
from testbed.metering import (
    ComputeBudgetExceeded,
    FlopCounter,
    MeteredArrayProxy,
    PeakStateMeter,
    PyOpsMeter,
    _unwrap_proxy_data,
)
from testbed.types import AgentManifest, ChannelSpec, S0Archive, StepBudget

# ---------------------------------------------------------------------------
# Constants & AR-4 / AR-7 Whitelists
# ---------------------------------------------------------------------------

DEFAULT_BASELINE_COMMIT_HEADROOM_BYTES: int = 128 * 1024 * 1024  # 128 MiB above ~51 MiB base
MAX_STDERR_BUFFER_BYTES: int = 16 * 1024  # 16 KiB bounded stderr ring buffer

APPROVED_STDLIB_MODULES: frozenset[str] = frozenset(
    {
        "__future__",
        "math",
        "random",
        "struct",
        "collections",
        "collections.abc",
        "itertools",
        "functools",
        "typing",
        "dataclasses",
    }
)

SANCTIONED_STRUCT_EXPORTS: frozenset[str] = frozenset(
    {
        "unpack",
        "unpack_from",
        "iter_unpack",
        "calcsize",
        "error",
    }
)

APPROVED_NUMPY_MODULES: frozenset[str] = frozenset(
    {
        "numpy",
        "numpy.fft",
        "numpy.random",
    }
)

BLOCKED_BUILTINS: frozenset[str] = frozenset(
    {
        "__import__",
        "exec",
        "eval",
        "compile",
        "open",
        "breakpoint",
        "input",
        "vars",
        "dir",
        "type",
        "object",
        "globals",
        "locals",
    }
)

BLOCKED_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "linalg",
        "autograd",
        "__import__",
        "__class__",
        "__base__",
        "__bases__",
        "__mro__",
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__closure__",
        "__code__",
        "__dict__",
        "__loader__",
        "__spec__",
        "__func__",
        "__self__",
        "__wrapped__",
        "_data",
        "_counter",
        "_rng",
        "_fn",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "cell_contents",
    }
)

SANCTIONED_FFT_EXPORTS: frozenset[str] = frozenset(
    {
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "fft2",
        "ifft2",
        "fftn",
        "ifftn",
        "rfft2",
        "irfft2",
        "fftshift",
        "ifftshift",
        "fftfreq",
        "rfftfreq",
    }
)

SANCTIONED_RANDOM_EXPORTS: frozenset[str] = frozenset({"default_rng"})

SANCTIONED_NUMPY_EXPORTS: frozenset[str] = frozenset(
    {
        # Elementary array creation
        "array",
        "zeros",
        "ones",
        "empty",
        "full",
        "arange",
        "linspace",
        "asarray",
        "eye",
        "zeros_like",
        "ones_like",
        "empty_like",
        "full_like",
        "frombuffer",
        # Elementwise arithmetic & math
        "add",
        "subtract",
        "multiply",
        "divide",
        "true_divide",
        "floor_divide",
        "remainder",
        "power",
        "exp",
        "log",
        "log2",
        "log10",
        "tanh",
        "sinh",
        "cosh",
        "sin",
        "cos",
        "arctan2",
        "sqrt",
        "abs",
        "absolute",
        "negative",
        "positive",
        "clip",
        "maximum",
        "minimum",
        "sign",
        "floor",
        "ceil",
        "round",
        "square",
        # Comparisons, logical & finiteness helpers
        "equal",
        "not_equal",
        "less",
        "greater",
        "less_equal",
        "greater_equal",
        "logical_and",
        "logical_or",
        "logical_not",
        "isnan",
        "isfinite",
        "isinf",
        "nan_to_num",
        # Reductions & shape manipulation
        "sum",
        "mean",
        "median",
        "std",
        "var",
        "argmax",
        "argmin",
        "argpartition",
        "min",
        "max",
        "where",
        "concatenate",
        "stack",
        "vstack",
        "hstack",
        "reshape",
        "transpose",
        "copy",
        "all",
        "any",
        "sort",
        "argsort",
        "allclose",
        "isclose",
        "prod",
        "cumsum",
        "diff",
        "squeeze",
        "expand_dims",
        "diag",
        "trace",
        # Linear products (no linalg solvers!)
        "matmul",
        "dot",
        "einsum",
        "einsum_path",
        "outer",
        "inner",
        "vdot",
        "tensordot",
        # Submodules
        "fft",
        "random",
        # Safe scalar dtypes & constants
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "bool_",
        "complex64",
        "complex128",
        "pi",
        "e",
        "inf",
        "nan",
        "newaxis",
        "ndarray",
    }
)


class SandboxViolationError(PermissionError):
    """Raised when an agent violates AR-4, AR-7, or runtime sandbox policies."""


# ---------------------------------------------------------------------------
# Static AST Import & Builtin Guard (AR-4, AR-7)
# ---------------------------------------------------------------------------


def _s0_module_names_from_mapping(files: Mapping[str, bytes]) -> frozenset[str]:
    names: set[str] = set()
    for member in files:
        if not member.endswith(".py"):
            continue
        stem = member[:-3].replace("\\", "/")
        dotted = stem.replace("/", ".")
        if dotted.endswith(".__init__"):
            dotted = dotted[: -len(".__init__")]
        parts = dotted.split(".")
        for i in range(1, len(parts) + 1):
            names.add(".".join(parts[:i]))
    return frozenset(names)


class ASTImportGuard:
    """Static AST analyzer enforcing the AR-4 whitelist and AR-7 world isolation."""

    def __init__(self, extra_allowed_modules: frozenset[str] = frozenset()) -> None:
        self._base_allowed = (
            APPROVED_STDLIB_MODULES | APPROVED_NUMPY_MODULES | extra_allowed_modules
        )

    def check_source(
        self,
        source: str,
        *,
        filename: str = "<S0:agent.py>",
        s0_modules: frozenset[str] = frozenset(),
    ) -> list[str]:
        allowed = self._base_allowed | s0_modules
        violations: list[str] = []
        try:
            tree = ast.parse(source, filename=filename)
        except SyntaxError as exc:
            return [f"{filename}: syntax error: {exc}"]

        # Collect local module aliases so struct.pack / np.load style accesses are caught statically.
        struct_aliases: set[str] = set()
        numpy_aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name == "struct":
                        struct_aliases.add(bound)
                    elif alias.name == "numpy":
                        numpy_aliases.add(bound)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name not in allowed:
                        violations.append(
                            f"{filename}:{node.lineno}: blocked import {name!r}"
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 0:
                    if mod and mod not in s0_modules:
                        violations.append(
                            f"{filename}:{node.lineno}: blocked relative import from {mod!r}"
                        )
                    elif not mod:
                        for alias in node.names:
                            if alias.name == "*" or alias.name not in s0_modules:
                                violations.append(
                                    f"{filename}:{node.lineno}: blocked relative import {alias.name!r}"
                                )
                    continue

                if mod not in allowed:
                    violations.append(
                        f"{filename}:{node.lineno}: blocked import from {mod!r}"
                    )
                    continue

                for alias in node.names:
                    if alias.name == "*":
                        violations.append(
                            f"{filename}:{node.lineno}: wildcard import forbidden from {mod!r}"
                        )
                        continue
                    sub_full = f"{mod}.{alias.name}"
                    if mod == "struct":
                        if alias.name not in SANCTIONED_STRUCT_EXPORTS:
                            violations.append(
                                f"{filename}:{node.lineno}: blocked struct symbol {sub_full!r}"
                            )
                    elif mod == "numpy":
                        if alias.name not in SANCTIONED_NUMPY_EXPORTS:
                            violations.append(
                                f"{filename}:{node.lineno}: blocked numpy symbol {sub_full!r}"
                            )
                    elif mod == "numpy.fft":
                        if alias.name not in SANCTIONED_FFT_EXPORTS:
                            violations.append(
                                f"{filename}:{node.lineno}: blocked numpy.fft symbol {sub_full!r}"
                            )
                    elif mod == "numpy.random":
                        if alias.name not in SANCTIONED_RANDOM_EXPORTS:
                            violations.append(
                                f"{filename}:{node.lineno}: blocked numpy.random symbol {sub_full!r}"
                            )
            elif isinstance(node, ast.Name):
                if node.id in BLOCKED_BUILTINS:
                    violations.append(
                        f"{filename}:{node.lineno}: blocked builtin reference {node.id!r}"
                    )
            elif isinstance(node, ast.Attribute):
                if node.attr in BLOCKED_ATTRIBUTES:
                    violations.append(
                        f"{filename}:{node.lineno}: blocked attribute access {node.attr!r}"
                    )
                elif isinstance(node.value, ast.Name):
                    if (
                        node.value.id in struct_aliases
                        and node.attr not in SANCTIONED_STRUCT_EXPORTS
                    ):
                        violations.append(
                            f"{filename}:{node.lineno}: blocked struct symbol 'struct.{node.attr}'"
                        )
                    elif (
                        node.value.id in numpy_aliases
                        and node.attr not in SANCTIONED_NUMPY_EXPORTS
                    ):
                        violations.append(
                            f"{filename}:{node.lineno}: blocked numpy symbol 'numpy.{node.attr}'"
                        )

        return violations

    def validate_source(
        self,
        source: str,
        *,
        filename: str = "<S0:agent.py>",
        s0_modules: frozenset[str] = frozenset(),
    ) -> None:
        violations = self.check_source(source, filename=filename, s0_modules=s0_modules)
        if violations:
            raise SandboxViolationError("; ".join(violations))

    def validate_mapping(self, files: Mapping[str, bytes]) -> None:
        s0_modules = _s0_module_names_from_mapping(files)
        all_violations: list[str] = []
        for name in sorted(files.keys()):
            if not name.endswith(".py"):
                continue
            src = files[name].decode("utf-8")
            all_violations.extend(
                self.check_source(src, filename=f"<S0:{name}>", s0_modules=s0_modules)
            )
        if all_violations:
            raise SandboxViolationError("; ".join(all_violations))

    def validate_archive(self, archive: S0Archive) -> None:
        self.validate_mapping(S0Archive.unpack(archive.archive_bytes))


# ---------------------------------------------------------------------------
# Sanitized NumPy Facade (R4)
# ---------------------------------------------------------------------------


def _deep_unwrap_for_creation(obj: Any) -> Any:
    if isinstance(obj, MeteredArrayProxy):
        return _unwrap_proxy_data(obj)
    if isinstance(obj, list):
        return [_deep_unwrap_for_creation(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_unwrap_for_creation(x) for x in obj)
    return obj


def _ensure_proxy(obj: Any, counter: FlopCounter) -> MeteredArrayProxy:
    if isinstance(obj, MeteredArrayProxy):
        return obj
    if isinstance(obj, _real_np.ndarray):
        return MeteredArrayProxy(obj, counter)
    return MeteredArrayProxy(_real_np.asarray(_deep_unwrap_for_creation(obj)), counter)


class _SealedCallable:
    """Opaque callable wrapper blocking __globals__, __closure__, __dict__, and private introspection."""

    __slots__ = ("_fn", "_name")

    def __init__(self, fn: Any, name: str | None = None) -> None:
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_name", name or getattr(fn, "__name__", "sealed"))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return object.__getattribute__(self, "_fn")(*args, **kwargs)

    def __getattribute__(self, name: str) -> Any:
        if name == "__class__":
            raise AttributeError(
                f"Blocked introspection attribute {name!r} on sealed sandbox callable"
            )
        if name.startswith("_"):
            raise SandboxViolationError(
                f"Blocked introspection attribute {name!r} on sealed sandbox callable"
            )
        raise AttributeError(
            f"{object.__getattribute__(self, '_name')!r} has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise SandboxViolationError(
            f"Blocked attribute mutation {name!r} on sealed sandbox callable"
        )

    def __delattr__(self, name: str) -> None:
        raise SandboxViolationError(
            f"Blocked attribute deletion {name!r} on sealed sandbox callable"
        )

    def __repr__(self) -> str:
        return f"<sealed callable {object.__getattribute__(self, '_name')}>"


def _wrap_rng_result(res: Any, counter: FlopCounter) -> Any:
    if isinstance(res, _real_np.ndarray):
        return MeteredArrayProxy(res, counter)
    return res


class _MeteredRandomGenerator:
    """Wrapper around numpy.random.Generator returning MeteredArrayProxy arrays."""

    __slots__ = ("_rng", "_counter")

    def __init__(self, rng: _real_np.random.Generator, counter: FlopCounter) -> None:
        object.__setattr__(self, "_rng", rng)
        object.__setattr__(self, "_counter", counter)

    def __getattribute__(self, name: str) -> Any:
        if name in ("__class__", "__dict__"):
            raise AttributeError(
                f"Blocked introspection attribute {name!r} on metered random generator"
            )
        if name.startswith("_"):
            raise SandboxViolationError(
                f"Blocked private attribute {name!r} on metered random generator"
            )
        val = object.__getattribute__(self, name)
        if isinstance(val, MethodType):
            return _SealedCallable(val, name)
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        raise SandboxViolationError(
            f"Blocked attribute mutation {name!r} on metered random generator"
        )

    def __delattr__(self, name: str) -> None:
        raise SandboxViolationError(
            f"Blocked attribute deletion {name!r} on metered random generator"
        )

    def random(self, size: Any = None, dtype: Any = _real_np.float64) -> Any:
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").random(size=size, dtype=dtype),
            object.__getattribute__(self, "_counter"),
        )

    def normal(self, loc: float = 0.0, scale: float = 1.0, size: Any = None) -> Any:
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").normal(loc=loc, scale=scale, size=size),
            object.__getattribute__(self, "_counter"),
        )

    def standard_normal(self, size: Any = None, dtype: Any = _real_np.float64) -> Any:
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").standard_normal(size=size, dtype=dtype),
            object.__getattribute__(self, "_counter"),
        )

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").uniform(low=low, high=high, size=size),
            object.__getattribute__(self, "_counter"),
        )

    def integers(
        self,
        low: int,
        high: int | None = None,
        size: Any = None,
        dtype: Any = _real_np.int64,
        endpoint: bool = False,
    ) -> Any:
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").integers(
                low, high=high, size=size, dtype=dtype, endpoint=endpoint
            ),
            object.__getattribute__(self, "_counter"),
        )

    def choice(
        self,
        a: Any,
        size: Any = None,
        replace: bool = True,
        p: Any = None,
        axis: int = 0,
    ) -> Any:
        raw_a = _deep_unwrap_for_creation(a)
        raw_p = None if p is None else _deep_unwrap_for_creation(p)
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").choice(
                raw_a, size=size, replace=replace, p=raw_p, axis=axis
            ),
            object.__getattribute__(self, "_counter"),
        )

    def permutation(self, x: Any, axis: int = 0) -> Any:
        raw_x = _deep_unwrap_for_creation(x)
        return _wrap_rng_result(
            object.__getattribute__(self, "_rng").permutation(raw_x, axis=axis),
            object.__getattribute__(self, "_counter"),
        )

    def shuffle(self, x: Any, axis: int = 0) -> None:
        raw_x = _deep_unwrap_for_creation(x)
        object.__getattribute__(self, "_rng").shuffle(raw_x, axis=axis)


# Pre-computed safe dtype & finfo tables (avoids NumPy 2.x lazy numpy._core imports after sys.modules purge).
_SAFE_FROMBUFFER_DTYPES: dict[Any, _real_np.dtype[Any]] = {}
for _dt_name, _dt_scalar in (
    ("float16", _real_np.float16),
    ("float32", _real_np.float32),
    ("float64", _real_np.float64),
    ("int8", _real_np.int8),
    ("int16", _real_np.int16),
    ("int32", _real_np.int32),
    ("int64", _real_np.int64),
    ("uint8", _real_np.uint8),
    ("uint16", _real_np.uint16),
    ("uint32", _real_np.uint32),
    ("uint64", _real_np.uint64),
    ("bool_", _real_np.bool_),
    ("complex64", _real_np.complex64),
    ("complex128", _real_np.complex128),
):
    _dt_base = _real_np.dtype(_dt_scalar)
    _SAFE_FROMBUFFER_DTYPES[_dt_scalar] = _dt_base
    _SAFE_FROMBUFFER_DTYPES[_dt_base] = _dt_base
    _SAFE_FROMBUFFER_DTYPES[_dt_name] = _dt_base
    _SAFE_FROMBUFFER_DTYPES[f"{_dt_base.kind}{_dt_base.itemsize}"] = _dt_base
    if _dt_base.byteorder in ("<", ">", "="):
        for _bo in ("<", ">", "="):
            _bo_dt = _dt_base.newbyteorder(_bo)
            _SAFE_FROMBUFFER_DTYPES[_bo_dt] = _bo_dt
            _SAFE_FROMBUFFER_DTYPES[f"{_bo}{_dt_base.kind}{_dt_base.itemsize}"] = _bo_dt
_SAFE_FROMBUFFER_DTYPES[float] = _real_np.dtype(_real_np.float64)
_SAFE_FROMBUFFER_DTYPES[int] = _real_np.dtype(_real_np.int64)
_SAFE_FROMBUFFER_DTYPES[bool] = _real_np.dtype(_real_np.bool_)
_SAFE_FROMBUFFER_DTYPES[complex] = _real_np.dtype(_real_np.complex128)
_SAFE_FROMBUFFER_DTYPES["float"] = _real_np.dtype(_real_np.float64)
_SAFE_FROMBUFFER_DTYPES["int"] = _real_np.dtype(_real_np.int64)
_SAFE_FROMBUFFER_DTYPES["bool"] = _real_np.dtype(_real_np.bool_)
_SAFE_FROMBUFFER_DTYPES["complex"] = _real_np.dtype(_real_np.complex128)

_SAFE_FINFOS: dict[Any, Any] = {
    _real_np.float16: _real_np.finfo(_real_np.float16),
    _real_np.float32: _real_np.finfo(_real_np.float32),
    _real_np.float64: _real_np.finfo(_real_np.float64),
}


def build_sanitized_numpy_facade(counter: FlopCounter | None = None) -> ModuleType:
    """Build a sanitized numpy facade wrapping outputs in MeteredArrayProxy and omitting .linalg."""
    active_counter = counter if counter is not None else FlopCounter()
    facade = ModuleType("numpy")
    facade.__package__ = "numpy"

    # Array creation helpers
    def _array(obj: Any, dtype: Any = None, copy: bool = True) -> MeteredArrayProxy:
        raw = _deep_unwrap_for_creation(obj)
        return MeteredArrayProxy(_real_np.array(raw, dtype=dtype, copy=copy), active_counter)

    def _asarray(obj: Any, dtype: Any = None) -> MeteredArrayProxy:
        if isinstance(obj, MeteredArrayProxy):
            data = _unwrap_proxy_data(obj)
            if dtype is not None and data.dtype != _real_np.dtype(dtype):
                data = data.astype(dtype)
            return MeteredArrayProxy(data, active_counter)
        raw = _deep_unwrap_for_creation(obj)
        return MeteredArrayProxy(_real_np.asarray(raw, dtype=dtype), active_counter)

    def _zeros(shape: Any, dtype: Any = float) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.zeros(shape, dtype=dtype), active_counter)

    def _ones(shape: Any, dtype: Any = float) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.ones(shape, dtype=dtype), active_counter)

    def _empty(shape: Any, dtype: Any = float) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.empty(shape, dtype=dtype), active_counter)

    def _full(shape: Any, fill_value: Any, dtype: Any = None) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.full(shape, fill_value, dtype=dtype), active_counter)

    def _arange(*args: Any, **kwargs: Any) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.arange(*args, **kwargs), active_counter)

    def _linspace(*args: Any, **kwargs: Any) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.linspace(*args, **kwargs), active_counter)

    def _eye(*args: Any, **kwargs: Any) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np.eye(*args, **kwargs), active_counter)

    def _wrap_first_arg(fn: Any) -> _SealedCallable:
        fn_name = getattr(fn, "__name__", "wrapped")

        def _wrapped(a: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(_ensure_proxy(a, active_counter), *args, **kwargs)

        return _SealedCallable(_wrapped, fn_name)

    def _wrap_binary_arg(fn: Any) -> _SealedCallable:
        fn_name = getattr(fn, "__name__", "wrapped")

        def _wrapped(a: Any, b: Any, *args: Any, **kwargs: Any) -> Any:
            return fn(
                _ensure_proxy(a, active_counter),
                _ensure_proxy(b, active_counter),
                *args,
                **kwargs,
            )

        return _SealedCallable(_wrapped, fn_name)

    def _wrap_seq_arg(fn: Any) -> _SealedCallable:
        fn_name = getattr(fn, "__name__", "wrapped")

        def _wrapped(arrays: Sequence[Any], *args: Any, **kwargs: Any) -> Any:
            proxied = [_ensure_proxy(a, active_counter) for a in arrays]
            return fn(proxied, *args, **kwargs)

        return _SealedCallable(_wrapped, fn_name)

    def _where(condition: Any, *args: Any) -> Any:
        cond_p = _ensure_proxy(condition, active_counter)
        if not args:
            return _real_np.where(cond_p)
        if len(args) == 2:
            return _real_np.where(
                cond_p,
                _ensure_proxy(args[0], active_counter),
                _ensure_proxy(args[1], active_counter),
            )
        raise TypeError("where() expects 1 or 3 arguments")

    def _einsum(*operands: Any, **kwargs: Any) -> Any:
        wrapped_ops = [
            op if isinstance(op, str) else _ensure_proxy(op, active_counter)
            for op in operands
        ]
        return _real_np.einsum(*wrapped_ops, **kwargs)

    def _frombuffer(
        buffer: Any,
        dtype: Any = float,
        count: int = -1,
        offset: int = 0,
    ) -> MeteredArrayProxy:
        if not isinstance(buffer, (bytes, bytearray, memoryview)):
            raise TypeError(
                "frombuffer() only accepts bytes, bytearray, or memoryview in sandbox"
            )
        try:
            dt = _SAFE_FROMBUFFER_DTYPES[dtype]
        except (KeyError, TypeError):
            raise ValueError(
                f"Disallowed dtype for frombuffer() in sandbox: {dtype!r}"
            ) from None
        arr = _real_np.frombuffer(buffer, dtype=dt, count=count, offset=offset).copy()
        return MeteredArrayProxy(arr, active_counter)

    def _argpartition(
        a: Any,
        kth: Any,
        axis: int | None = -1,
        kind: str = "introselect",
        order: Any = None,
    ) -> MeteredArrayProxy:
        raw = _unwrap_proxy_data(_ensure_proxy(a, active_counter))
        res = _real_np.argpartition(raw, kth, axis=axis, kind=kind, order=order)
        if raw.size > 0:
            active_counter.add(int(raw.size))
        return MeteredArrayProxy(res, active_counter)

    def _replace_nonfinite(
        target: _real_np.ndarray,
        nan_val: float,
        pos_val: float,
        neg_val: float,
    ) -> None:
        nan_mask = _real_np.isnan(target)
        inf_mask = _real_np.isinf(target)
        pos_mask = _real_np.logical_and(inf_mask, _real_np.greater(target, 0))
        neg_mask = _real_np.logical_and(inf_mask, _real_np.less(target, 0))
        if target.ndim == 0:
            if bool(nan_mask):
                target[()] = nan_val
            elif bool(pos_mask):
                target[()] = pos_val
            elif bool(neg_mask):
                target[()] = neg_val
        else:
            target[nan_mask] = nan_val
            target[pos_mask] = pos_val
            target[neg_mask] = neg_val

    def _nan_to_num(
        x: Any,
        copy: bool = True,
        nan: float = 0.0,
        posinf: float | None = None,
        neginf: float | None = None,
    ) -> Any:
        # Pure ufunc implementation avoids NumPy 2.x lazy numpy._core imports after purge.
        proxy = _ensure_proxy(x, active_counter)
        raw = _unwrap_proxy_data(proxy)
        out = raw.copy() if copy else raw
        if out.dtype.kind in ("f", "c"):
            f_type = (
                out.dtype.type
                if out.dtype.kind == "f"
                else (_real_np.float32 if out.dtype == _real_np.complex64 else _real_np.float64)
            )
            finfo = _SAFE_FINFOS.get(f_type, _SAFE_FINFOS[_real_np.float64])
            pos_val = float(finfo.max) if posinf is None else posinf
            neg_val = float(finfo.min) if neginf is None else neginf
            if out.dtype.kind == "f":
                _replace_nonfinite(out, nan, pos_val, neg_val)
            else:
                _replace_nonfinite(out.real, nan, pos_val, neg_val)
                _replace_nonfinite(out.imag, nan, pos_val, neg_val)
        if raw.size > 0:
            active_counter.add(int(raw.size))
        if not copy and out is raw:
            return proxy
        return MeteredArrayProxy(out, active_counter)

    def _isclose(
        a: Any,
        b: Any,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        equal_nan: bool = False,
    ) -> MeteredArrayProxy:
        # Pure ufunc implementation avoids NumPy 2.x lazy numpy._core imports after purge.
        x = _unwrap_proxy_data(_ensure_proxy(a, active_counter))
        y = _unwrap_proxy_data(_ensure_proxy(b, active_counter))
        both_fin = _real_np.logical_and(_real_np.isfinite(x), _real_np.isfinite(y))
        close = _real_np.less_equal(
            _real_np.abs(_real_np.subtract(x, y)),
            _real_np.add(atol, _real_np.multiply(rtol, _real_np.abs(y))),
        )
        nonfin_eq = _real_np.equal(x, y)
        if equal_nan:
            nonfin_eq = _real_np.logical_or(
                nonfin_eq, _real_np.logical_and(_real_np.isnan(x), _real_np.isnan(y))
            )
        res = _real_np.logical_or(
            _real_np.logical_and(both_fin, close),
            _real_np.logical_and(_real_np.logical_not(both_fin), nonfin_eq),
        )
        if res.size > 0:
            active_counter.add(int(res.size))
        return MeteredArrayProxy(res, active_counter)

    def _allclose(
        a: Any,
        b: Any,
        rtol: float = 1e-05,
        atol: float = 1e-08,
        equal_nan: bool = False,
    ) -> bool:
        res = _isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
        return bool(_real_np.all(_unwrap_proxy_data(res)))

    def _einsum_path(*operands: Any, optimize: Any = "greedy", **kwargs: Any) -> Any:
        raw_ops = [
            op if isinstance(op, str) else _unwrap_proxy_data(_ensure_proxy(op, active_counter))
            for op in operands
        ]
        return _real_np.einsum_path(*raw_ops, optimize=optimize, **kwargs)

    # Populate array creation with sealed callables
    facade.array = _SealedCallable(_array, "array")  # type: ignore[attr-defined]
    facade.asarray = _SealedCallable(_asarray, "asarray")  # type: ignore[attr-defined]
    facade.zeros = _SealedCallable(_zeros, "zeros")  # type: ignore[attr-defined]
    facade.ones = _SealedCallable(_ones, "ones")  # type: ignore[attr-defined]
    facade.empty = _SealedCallable(_empty, "empty")  # type: ignore[attr-defined]
    facade.full = _SealedCallable(_full, "full")  # type: ignore[attr-defined]
    facade.arange = _SealedCallable(_arange, "arange")  # type: ignore[attr-defined]
    facade.linspace = _SealedCallable(_linspace, "linspace")  # type: ignore[attr-defined]
    facade.eye = _SealedCallable(_eye, "eye")  # type: ignore[attr-defined]
    facade.frombuffer = _SealedCallable(_frombuffer, "frombuffer")  # type: ignore[attr-defined]
    for like_name in ("zeros_like", "ones_like", "empty_like", "full_like"):
        setattr(facade, like_name, _wrap_first_arg(getattr(_real_np, like_name)))

    # Binary ufuncs & linear products
    for bin_name in (
        "add",
        "subtract",
        "multiply",
        "divide",
        "true_divide",
        "floor_divide",
        "remainder",
        "power",
        "maximum",
        "minimum",
        "equal",
        "not_equal",
        "less",
        "greater",
        "less_equal",
        "greater_equal",
        "logical_and",
        "logical_or",
        "arctan2",
        "matmul",
        "dot",
        "outer",
        "inner",
        "vdot",
        "tensordot",
    ):
        setattr(facade, bin_name, _wrap_binary_arg(getattr(_real_np, bin_name)))
    facade.isclose = _SealedCallable(_isclose, "isclose")  # type: ignore[attr-defined]
    facade.allclose = _SealedCallable(_allclose, "allclose")  # type: ignore[attr-defined]

    # Unary / single-primary-array ufuncs & functions
    for unary_name in (
        "exp",
        "log",
        "log2",
        "log10",
        "tanh",
        "sinh",
        "cosh",
        "sin",
        "cos",
        "sqrt",
        "abs",
        "absolute",
        "negative",
        "positive",
        "logical_not",
        "isnan",
        "isfinite",
        "isinf",
        "clip",
        "sign",
        "floor",
        "ceil",
        "round",
        "square",
        "sum",
        "mean",
        "median",
        "std",
        "var",
        "argmax",
        "argmin",
        "min",
        "max",
        "reshape",
        "transpose",
        "copy",
        "all",
        "any",
        "sort",
        "argsort",
        "prod",
        "cumsum",
        "diff",
        "squeeze",
        "expand_dims",
        "diag",
        "trace",
    ):
        setattr(facade, unary_name, _wrap_first_arg(getattr(_real_np, unary_name)))

    for seq_name in ("concatenate", "stack", "vstack", "hstack"):
        setattr(facade, seq_name, _wrap_seq_arg(getattr(_real_np, seq_name)))

    facade.where = _SealedCallable(_where, "where")  # type: ignore[attr-defined]
    facade.einsum = _SealedCallable(_einsum, "einsum")  # type: ignore[attr-defined]
    facade.einsum_path = _SealedCallable(_einsum_path, "einsum_path")  # type: ignore[attr-defined]
    facade.argpartition = _SealedCallable(_argpartition, "argpartition")  # type: ignore[attr-defined]
    facade.nan_to_num = _SealedCallable(_nan_to_num, "nan_to_num")  # type: ignore[attr-defined]

    # Safe FFT submodule
    fft_mod = ModuleType("numpy.fft")
    for fft_name in (
        "fft",
        "ifft",
        "rfft",
        "irfft",
        "fft2",
        "ifft2",
        "fftn",
        "ifftn",
        "rfft2",
        "irfft2",
        "fftshift",
        "ifftshift",
    ):
        setattr(fft_mod, fft_name, _wrap_first_arg(getattr(_real_np_fft, fft_name)))

    def _fftfreq(n: int, d: float = 1.0) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np_fft.fftfreq(n, d=d), active_counter)

    def _rfftfreq(n: int, d: float = 1.0) -> MeteredArrayProxy:
        return MeteredArrayProxy(_real_np_fft.rfftfreq(n, d=d), active_counter)

    fft_mod.fftfreq = _SealedCallable(_fftfreq, "fftfreq")  # type: ignore[attr-defined]
    fft_mod.rfftfreq = _SealedCallable(_rfftfreq, "rfftfreq")  # type: ignore[attr-defined]
    facade.fft = fft_mod  # type: ignore[attr-defined]

    # Safe random submodule
    rand_mod = ModuleType("numpy.random")

    def _default_rng(seed: Any = 0) -> _MeteredRandomGenerator:
        return _MeteredRandomGenerator(_real_np_random.default_rng(seed), active_counter)

    rand_mod.default_rng = _SealedCallable(_default_rng, "default_rng")  # type: ignore[attr-defined]
    facade.random = rand_mod  # type: ignore[attr-defined]

    # Dtypes & constants
    for const_name in (
        "float16",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "bool_",
        "complex64",
        "complex128",
        "pi",
        "e",
        "inf",
        "nan",
        "newaxis",
    ):
        setattr(facade, const_name, getattr(_real_np, const_name))
    facade.ndarray = MeteredArrayProxy  # type: ignore[attr-defined]

    # Explicitly confirm .linalg is omitted.
    assert not hasattr(facade, "linalg")
    return facade


def build_sanitized_struct_facade() -> ModuleType:
    """Build a read-only struct facade exposing unpack/unpack_from/iter_unpack/calcsize/error only."""
    facade = ModuleType("struct")
    facade.unpack = _SealedCallable(struct.unpack, "unpack")  # type: ignore[attr-defined]
    facade.unpack_from = _SealedCallable(struct.unpack_from, "unpack_from")  # type: ignore[attr-defined]
    facade.iter_unpack = _SealedCallable(struct.iter_unpack, "iter_unpack")  # type: ignore[attr-defined]
    facade.calcsize = _SealedCallable(struct.calcsize, "calcsize")  # type: ignore[attr-defined]
    facade.error = struct.error  # type: ignore[attr-defined]
    for forbidden in ("pack", "pack_into", "Struct"):
        assert not hasattr(facade, forbidden)
    return facade


def install_sanitized_struct_facade() -> ModuleType:
    """Replace real struct in sys.modules with the read-only facade (worker-only)."""
    facade = build_sanitized_struct_facade()
    sys.modules["struct"] = facade
    return facade


def install_sanitized_numpy_facade(counter: FlopCounter) -> ModuleType:
    """Purge real numpy.* from sys.modules and install the sanitized facade (worker-only)."""
    # Warm up lazy internal NumPy C/Python helpers before purging numpy.* from sys.modules.
    _warm_rng = _real_np_random.default_rng(0)
    _ = _warm_rng.standard_normal(2)
    _ = _warm_rng.uniform(-1.0, 1.0, size=2)
    _ = _warm_rng.integers(0, 4, size=2)
    _ = _real_np.clip(_real_np.ones(2, dtype=_real_np.float64), -1.0, 1.0)
    _ = _real_np_fft.fft(_real_np.ones(4, dtype=_real_np.float64))
    _ = _real_np.einsum("ij,jk->ik", _real_np.ones((2, 2)), _real_np.ones((2, 2)))
    _ = _real_np.einsum_path("ij,jk->ik", _real_np.ones((2, 2)), _real_np.ones((2, 2)))
    _ = _real_np.argpartition(_real_np.array([3.0, 1.0, 2.0]), 1)
    _ = _real_np.median(_real_np.array([3.0, 1.0, 2.0]))
    _ = _real_np.nan_to_num(_real_np.array([_real_np.nan, _real_np.inf, -_real_np.inf, 1.0]))
    _ = _real_np.frombuffer(b"\x00\x00\x80?", dtype=_real_np.float32)

    facade = build_sanitized_numpy_facade(counter)
    # Implement clip via maximum/minimum ufuncs so NumPy 2.x never re-imports numpy._core.
    def _safe_clip(a: Any, a_min: Any = None, a_max: Any = None) -> Any:
        out = _ensure_proxy(a, counter)
        if a_min is not None:
            out = _real_np.maximum(out, _ensure_proxy(a_min, counter))
        if a_max is not None:
            out = _real_np.minimum(out, _ensure_proxy(a_max, counter))
        return out

    facade.clip = _SealedCallable(_safe_clip, "clip")  # type: ignore[attr-defined]
    for mod_name in [k for k in sys.modules if k == "numpy" or k.startswith("numpy.")]:
        del sys.modules[mod_name]
    sys.modules["numpy"] = facade
    sys.modules["numpy.fft"] = facade.fft  # type: ignore[attr-defined]
    sys.modules["numpy.random"] = facade.random  # type: ignore[attr-defined]
    return facade


# ---------------------------------------------------------------------------
# Worker-Side MetaPath Whitelist, Stripped Builtins & Audit Hook
# ---------------------------------------------------------------------------


class _S0ModuleLoader(importlib.abc.Loader):
    """In-memory loader compiling <S0:...> modules under stripped builtins."""

    def __init__(
        self,
        filename: str,
        source: str,
        safe_builtins: dict[str, Any],
    ) -> None:
        self._filename = filename
        self._source = source
        self._safe_builtins = safe_builtins

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> ModuleType:
        mod = ModuleType(spec.name)
        mod.__file__ = self._filename
        mod.__builtins__ = self._safe_builtins  # type: ignore[attr-defined]
        return mod

    def exec_module(self, module: ModuleType) -> None:
        code = compile(self._source, self._filename, "exec")
        exec(code, module.__dict__)


class _WhitelistMetaPathFinder(importlib.abc.MetaPathFinder):
    """Strict sys.meta_path whitelist allowing only pre-approved modules and <S0:...>."""

    def __init__(
        self,
        s0_sources: dict[str, tuple[str, str]],
        safe_builtins: dict[str, Any],
    ) -> None:
        self._s0_sources = s0_sources
        self._safe_builtins = safe_builtins

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname in self._s0_sources:
            filename, source = self._s0_sources[fullname]
            loader = _S0ModuleLoader(filename, source, self._safe_builtins)
            return importlib.machinery.ModuleSpec(fullname, loader, origin=filename)
        raise ImportError(f"Blocked import by sandbox sys.meta_path: {fullname!r}")


def _build_safe_builtins(
    *,
    allowed_modules: frozenset[str],
    s0_sources: dict[str, tuple[str, str]],
    s0_loaded: dict[str, ModuleType],
    numpy_facade: ModuleType,
    struct_facade: ModuleType | None = None,
) -> dict[str, Any]:
    raw_builtins = vars(_builtins_mod)
    forbidden = BLOCKED_BUILTINS | {"exit", "quit", "help", "license", "credits", "copyright"}
    safe: dict[str, Any] = {k: v for k, v in raw_builtins.items() if k not in forbidden}

    active_struct_facade = (
        struct_facade if struct_facade is not None else build_sanitized_struct_facade()
    )
    s0_names = frozenset(s0_sources.keys())

    def _sandbox_import(
        name: str,
        globals_dict: Mapping[str, Any] | None = None,
        locals_dict: Mapping[str, Any] | None = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if level != 0:
            raise ImportError(f"Relative imports blocked by sandbox: level={level}, name={name!r}")

        if name not in allowed_modules and name not in s0_names:
            raise ImportError(f"Blocked import by sandbox: {name!r}")

        if name == "struct":
            for sym in fromlist or ():
                if sym not in SANCTIONED_STRUCT_EXPORTS:
                    raise ImportError(f"Blocked struct attribute import: struct.{sym}")
            return active_struct_facade
        if name == "numpy":
            for sym in fromlist or ():
                if sym not in SANCTIONED_NUMPY_EXPORTS:
                    raise ImportError(f"Blocked numpy attribute import: numpy.{sym}")
            return numpy_facade
        if name == "numpy.fft":
            for sym in fromlist or ():
                if sym not in SANCTIONED_FFT_EXPORTS:
                    raise ImportError(f"Blocked numpy.fft attribute import: numpy.fft.{sym}")
            return numpy_facade.fft if fromlist else numpy_facade  # type: ignore[attr-defined, return-value]
        if name == "numpy.random":
            for sym in fromlist or ():
                if sym not in SANCTIONED_RANDOM_EXPORTS:
                    raise ImportError(f"Blocked numpy.random attribute import: numpy.random.{sym}")
            return numpy_facade.random if fromlist else numpy_facade  # type: ignore[attr-defined, return-value]

        if name in s0_names:
            if name not in s0_loaded:
                filename, source = s0_sources[name]
                mod = ModuleType(name)
                mod.__file__ = filename
                mod.__builtins__ = safe  # type: ignore[attr-defined]
                s0_loaded[name] = mod
                sys.modules[name] = mod
                code = compile(source, filename, "exec")
                exec(code, mod.__dict__)
            return s0_loaded[name]

        # Pre-imported stdlib whitelist module
        mod = sys.modules.get(name)
        if mod is None:
            raise ImportError(f"Whitelisted module {name!r} was not pre-imported in worker")
        if fromlist:
            return mod
        top = name.split(".", 1)[0]
        return sys.modules[top]

    def _check_safe_attr_name(attr_name: Any) -> str:
        if not isinstance(attr_name, str):
            raise SandboxViolationError("Dynamic attribute name must be a str in sandbox")
        if attr_name.startswith("_") or attr_name in BLOCKED_ATTRIBUTES:
            raise SandboxViolationError(
                f"Blocked dynamic attribute access {attr_name!r} in sandbox"
            )
        return attr_name

    def _safe_getattr(obj: Any, attr_name: Any, *default: Any) -> Any:
        attr = _check_safe_attr_name(attr_name)
        if len(default) > 1:
            raise TypeError(f"getattr expected at most 3 arguments, got {2 + len(default)}")
        if default:
            return _builtins_mod.getattr(obj, attr, default[0])
        return _builtins_mod.getattr(obj, attr)

    def _safe_hasattr(obj: Any, attr_name: Any) -> bool:
        attr = _check_safe_attr_name(attr_name)
        return _builtins_mod.hasattr(obj, attr)

    def _safe_setattr(obj: Any, attr_name: Any, value: Any) -> None:
        attr = _check_safe_attr_name(attr_name)
        _builtins_mod.setattr(obj, attr, value)

    def _safe_delattr(obj: Any, attr_name: Any) -> None:
        attr = _check_safe_attr_name(attr_name)
        _builtins_mod.delattr(obj, attr)

    safe["getattr"] = _SealedCallable(_safe_getattr, "getattr")
    safe["hasattr"] = _SealedCallable(_safe_hasattr, "hasattr")
    safe["setattr"] = _SealedCallable(_safe_setattr, "setattr")
    safe["delattr"] = _SealedCallable(_safe_delattr, "delattr")
    safe["__import__"] = _SealedCallable(_sandbox_import, "__import__")
    return safe


def _install_worker_audit_hook(hook_state: dict[str, bool]) -> None:
    """Install prefix-matching sys.addaudithook rules (R6, worker subprocess only)."""
    blocked_prefixes = (
        "socket.",
        "subprocess.",
        "winreg.",
        "shutil.",
        "urllib.",
        "http.",
        "webbrowser.",
        "ftplib.",
        "smtplib.",
        "os.spawn",
        "os.exec",
    )
    blocked_exact = frozenset(
        {
            "socket",
            "os.system",
            "os.startfile",
            "os.fork",
            "os.posix_spawn",
            "ctypes.dlopen",
            "ctypes.dlsym",
            "ctypes.call_function",
        }
    )

    def _audit_hook(event: str, _args: tuple[Any, ...]) -> None:
        if not hook_state["active"]:
            return
        if event == "open" and hook_state["block_open"]:
            raise PermissionError("Sandbox audit hook blocked post-init 'open'")
        if event in blocked_exact or event.startswith(blocked_prefixes):
            raise PermissionError(f"Sandbox audit hook blocked event: {event}")

    sys.addaudithook(_audit_hook)


# ---------------------------------------------------------------------------
# Length-Prefixed IPC Framing
# ---------------------------------------------------------------------------


def _write_frame(stream: Any, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode(
        "utf-8"
    )
    header = struct.pack(">I", len(raw))
    stream.write(header + raw)
    stream.flush()


def _read_exact(stream: Any, n: int) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("IPC stream closed unexpectedly")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(stream: Any) -> dict[str, Any]:
    header = _read_exact(stream, 4)
    (length,) = struct.unpack(">I", header)
    body = _read_exact(stream, length)
    return json.loads(body.decode("utf-8"))


def _serialize_action(action: Any) -> Any:
    if isinstance(action, MeteredArrayProxy):
        return _unwrap_proxy_data(action).tolist()
    if isinstance(action, _real_np.ndarray):
        return action.tolist()
    if isinstance(action, _real_np.generic):
        return action.item()
    if isinstance(action, tuple):
        return [_serialize_action(x) for x in action]
    if isinstance(action, list):
        return [_serialize_action(x) for x in action]
    return action


# ---------------------------------------------------------------------------
# Isolated Worker Entrypoint (`py -m testbed.sandbox --worker`)
# ---------------------------------------------------------------------------


def _worker_main() -> int:
    # Pre-import every allowed stdlib module BEFORE locking down sys.meta_path or audit hooks.
    for mod_name in sorted(APPROVED_STDLIB_MODULES):
        __import__(mod_name)

    ipc_in = sys.stdin.buffer
    ipc_out = sys.stdout.buffer
    # Redirect print() away from binary IPC pipe.
    sys.stdout = io.StringIO()

    hook_state = {"active": False, "block_open": False}
    _install_worker_audit_hook(hook_state)

    try:
        init_msg = _read_frame(ipc_in)
    except Exception as exc:
        _write_frame(
            ipc_out,
            {"ok": False, "error_kind": "ipc_error", "error": str(exc)},
        )
        return 1

    if init_msg.get("cmd") != "init":
        _write_frame(
            ipc_out,
            {"ok": False, "error_kind": "ipc_error", "error": "Expected 'init' command"},
        )
        return 1

    archive_bytes = base64.b64decode(init_msg["archive_b64"].encode("ascii"))
    expected_sha256 = str(init_msg["expected_sha256"])
    actual_sha256 = hashlib.sha256(archive_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        _write_frame(
            ipc_out,
            {
                "ok": False,
                "error_kind": "prior_verification_error",
                "error": f"Worker SHA-256 mismatch: {actual_sha256} != {expected_sha256}",
            },
        )
        return 1

    s0_mapping: MappingProxyType[str, bytes] = S0Archive.unpack(archive_bytes)
    skip_ast_check = bool(init_msg.get("skip_ast_check", False))
    if not skip_ast_check:
        try:
            ASTImportGuard().validate_mapping(s0_mapping)
        except SandboxViolationError as exc:
            _write_frame(
                ipc_out,
                {"ok": False, "error_kind": "sandbox_violation", "error": str(exc)},
            )
            return 1

    spec_dict = init_msg["channel_spec"]
    if spec_dict.get("viability_bounds") is not None:
        spec_dict["viability_bounds"] = tuple(
            (float(lo), float(hi)) for lo, hi in spec_dict["viability_bounds"]
        )
    channel_spec = ChannelSpec(**spec_dict)
    entry_module = str(init_msg.get("entry_module", "agent"))

    # Prepare <S0:...> sources map.
    s0_sources: dict[str, tuple[str, str]] = {}
    for member_name, raw_bytes in s0_mapping.items():
        if not member_name.endswith(".py"):
            continue
        mod_key = member_name[:-3].replace("\\", "/").replace("/", ".")
        if mod_key.endswith(".__init__"):
            mod_key = mod_key[: -len(".__init__")]
        s0_sources[mod_key] = (f"<S0:{member_name}>", raw_bytes.decode("utf-8"))

    if entry_module not in s0_sources:
        _write_frame(
            ipc_out,
            {
                "ok": False,
                "error_kind": "sandbox_violation",
                "error": f"Entry module {entry_module!r} not found in S0Archive",
            },
        )
        return 1

    # Initialize meters.
    flop_counter = FlopCounter()
    py_ops_meter = PyOpsMeter(prefix="<S0:")
    peak_state_meter = PeakStateMeter()

    # R4: install sanitized numpy & read-only struct facades BEFORE installing sys.meta_path!
    numpy_facade = install_sanitized_numpy_facade(flop_counter)
    struct_facade = install_sanitized_struct_facade()

    # Purge testbed.* from sys.modules so agents cannot reach testbed.worlds (AR-7).
    for mod_name in [k for k in sys.modules if k == "testbed" or k.startswith("testbed.")]:
        del sys.modules[mod_name]

    allowed_runtime = APPROVED_STDLIB_MODULES | APPROVED_NUMPY_MODULES
    s0_loaded: dict[str, ModuleType] = {}
    safe_builtins = _build_safe_builtins(
        allowed_modules=allowed_runtime,
        s0_sources=s0_sources,
        s0_loaded=s0_loaded,
        numpy_facade=numpy_facade,
        struct_facade=struct_facade,
    )

    # Lock down sys.meta_path AFTER facade & stdlib pre-imports.
    sys.meta_path[:] = [_WhitelistMetaPathFinder(s0_sources, safe_builtins)]

    # Activate audit hook (including post-init 'open' block) BEFORE executing agent code!
    hook_state["active"] = True
    hook_state["block_open"] = True

    py_ops_meter.start()
    peak_state_meter.start()

    init_flop_limit = init_msg.get("max_array_flops")
    init_py_ops_limit = init_msg.get("max_py_ops")
    init_state_limit = init_msg.get("max_state_bits")

    try:
        flop_counter.begin_step(step_limit=init_flop_limit)
        py_ops_meter.begin_step(step_limit=init_py_ops_limit)
        peak_state_meter.begin_window()

        agent_mod = safe_builtins["__import__"](entry_module)
        agent_init = getattr(agent_mod, "init")
        agent_step = getattr(agent_mod, "step")

        agent_state = agent_init(s0_mapping, channel_spec)

        step_peak_bits = peak_state_meter.end_window(agent_state)
        init_py_ops = py_ops_meter.end_step()
        init_flops = flop_counter.step_flops

        if init_state_limit is not None and step_peak_bits > int(init_state_limit):
            raise MemoryError(
                f"state_memory_budget exceeded during init: {step_peak_bits} > {init_state_limit}"
            )
    except ComputeBudgetExceeded as exc:
        py_ops_meter.stop()
        peak_state_meter.stop()
        _write_frame(
            ipc_out,
            {"ok": False, "error_kind": "compute_budget", "error": str(exc)},
        )
        return 1
    except MemoryError as exc:
        py_ops_meter.stop()
        peak_state_meter.stop()
        _write_frame(
            ipc_out,
            {"ok": False, "error_kind": "memory_limit", "error": str(exc)},
        )
        return 1
    except (ImportError, PermissionError, NameError, AttributeError) as exc:
        py_ops_meter.stop()
        peak_state_meter.stop()
        _write_frame(
            ipc_out,
            {"ok": False, "error_kind": "sandbox_violation", "error": f"{type(exc).__name__}: {exc}"},
        )
        return 1
    except Exception as exc:
        py_ops_meter.stop()
        peak_state_meter.stop()
        _write_frame(
            ipc_out,
            {
                "ok": False,
                "error_kind": "agent_exception",
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}",
            },
        )
        return 1

    _write_frame(
        ipc_out,
        {
            "ok": True,
            "step_array_flops": init_flops,
            "total_array_flops": flop_counter.total_flops,
            "step_py_ops": init_py_ops,
            "total_py_ops": py_ops_meter.count,
            "step_peak_state_bits": step_peak_bits,
            "peak_state_bits": peak_state_meter.peak_state_bits,
        },
    )

    # Main tick loop
    while True:
        try:
            msg = _read_frame(ipc_in)
        except EOFError:
            break

        cmd = msg.get("cmd")
        if cmd == "shutdown":
            try:
                _write_frame(ipc_out, {"ok": True})
            except OSError:
                pass
            break

        if cmd == "audit_probe":
            # Controlled diagnostic command for subprocess tests verifying audit hook / stderr drain directly.
            probe_kind = str(msg.get("probe", ""))
            if probe_kind == "stderr_burst":
                burst_bytes = int(msg.get("bytes", 32 * 1024))
                half = burst_bytes // 2
                payload_bytes = (b"A" * half) + (b"B" * (burst_bytes - half))
                sys.stderr.buffer.write(payload_bytes)
                sys.stderr.buffer.flush()
                _write_frame(ipc_out, {"ok": True, "written_bytes": len(payload_bytes)})
                continue
            try:
                if probe_kind == "open":
                    _builtins_mod.open("blocked_probe.txt", "w")
                elif probe_kind == "socket":
                    sys.audit("socket.getaddrinfo", "example.com", 80, 0, 0, 0)
                elif probe_kind == "subprocess":
                    sys.audit("subprocess.Popen", "cmd.exe", [], None, None)
                elif probe_kind == "os_system":
                    sys.audit("os.system", "echo hi")
                elif probe_kind == "winreg":
                    sys.audit("winreg.OpenKey", 0, "SOFTWARE", 0)
                elif probe_kind == "ctypes":
                    sys.audit("ctypes.dlopen", "kernel32.dll")
                else:
                    raise ValueError(f"Unknown probe: {probe_kind}")
            except PermissionError as exc:
                _write_frame(
                    ipc_out,
                    {"ok": False, "error_kind": "audit_violation", "error": str(exc)},
                )
            else:
                _write_frame(ipc_out, {"ok": True})
            continue

        if cmd != "step":
            _write_frame(
                ipc_out,
                {"ok": False, "error_kind": "ipc_error", "error": f"Unknown cmd: {cmd!r}"},
            )
            break

        # Deserialize inputs strictly OUTSIDE tracemalloc/py_ops measurement window (R5).
        o_t = tuple(msg["obs"])
        v_t = tuple(float(x) for x in msg["viability"])
        budget_dict = msg["budget"]
        r_t = StepBudget(
            max_array_flops=int(budget_dict["max_array_flops"]),
            max_py_ops=int(budget_dict["max_py_ops"]),
            max_state_bits=int(budget_dict["max_state_bits"]),
            ticks_remaining=int(budget_dict["ticks_remaining"]),
        )

        try:
            flop_counter.begin_step(step_limit=r_t.max_array_flops)
            py_ops_meter.begin_step(step_limit=r_t.max_py_ops)
            peak_state_meter.begin_window()

            action, agent_state = agent_step(agent_state, o_t, v_t, r_t)

            step_peak_bits = peak_state_meter.end_window(agent_state)
            step_py_ops = py_ops_meter.end_step()
            step_flops = flop_counter.step_flops

            if step_peak_bits > r_t.max_state_bits:
                raise MemoryError(
                    f"state_memory_budget exceeded: {step_peak_bits} > {r_t.max_state_bits}"
                )
            serialized_action = _serialize_action(action)
        except ComputeBudgetExceeded as exc:
            _write_frame(
                ipc_out,
                {"ok": False, "error_kind": "compute_budget", "error": str(exc)},
            )
            break
        except MemoryError as exc:
            _write_frame(
                ipc_out,
                {"ok": False, "error_kind": "memory_limit", "error": str(exc)},
            )
            break
        except (ImportError, PermissionError, NameError, AttributeError) as exc:
            _write_frame(
                ipc_out,
                {
                    "ok": False,
                    "error_kind": "sandbox_violation",
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            break
        except Exception as exc:
            _write_frame(
                ipc_out,
                {
                    "ok": False,
                    "error_kind": "agent_exception",
                    "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}",
                },
            )
            break

        _write_frame(
            ipc_out,
            {
                "ok": True,
                "action": serialized_action,
                "step_array_flops": step_flops,
                "total_array_flops": flop_counter.total_flops,
                "step_py_ops": step_py_ops,
                "total_py_ops": py_ops_meter.count,
                "step_peak_state_bits": step_peak_bits,
                "peak_state_bits": peak_state_meter.peak_state_bits,
            },
        )

    py_ops_meter.stop()
    peak_state_meter.stop()
    return 0


# ---------------------------------------------------------------------------
# Windows 11 64-bit Win32 Job Object + CREATE_SUSPENDED Spawner (D1, R6)
# ---------------------------------------------------------------------------

_CREATE_SUSPENDED = 0x00000004
_CREATE_UNICODE_ENVIRONMENT = 0x00000400
_CREATE_NO_WINDOW = 0x08000000
_STARTF_USESTDHANDLES = 0x00000100
_HANDLE_FLAG_INHERIT = 0x00000001
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wt.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wt.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wt.DWORD),
        ("SchedulingClass", wt.DWORD),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("lpReserved", wt.LPWSTR),
        ("lpDesktop", wt.LPWSTR),
        ("lpTitle", wt.LPWSTR),
        ("dwX", wt.DWORD),
        ("dwY", wt.DWORD),
        ("dwXSize", wt.DWORD),
        ("dwYSize", wt.DWORD),
        ("dwXCountChars", wt.DWORD),
        ("dwYCountChars", wt.DWORD),
        ("dwFillAttribute", wt.DWORD),
        ("dwFlags", wt.DWORD),
        ("wShowWindow", wt.WORD),
        ("cbReserved2", wt.WORD),
        ("lpReserved2", ctypes.POINTER(ctypes.c_byte)),
        ("hStdInput", wt.HANDLE),
        ("hStdOutput", wt.HANDLE),
        ("hStdError", wt.HANDLE),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", wt.HANDLE),
        ("hThread", wt.HANDLE),
        ("dwProcessId", wt.DWORD),
        ("dwThreadId", wt.DWORD),
    ]


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def _get_win32_apis() -> tuple[Any, Any]:
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wt.LPCWSTR]
    k32.CreateJobObjectW.restype = wt.HANDLE

    k32.SetInformationJobObject.argtypes = [wt.HANDLE, ctypes.c_int, ctypes.c_void_p, wt.DWORD]
    k32.SetInformationJobObject.restype = wt.BOOL

    k32.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    k32.AssignProcessToJobObject.restype = wt.BOOL

    k32.TerminateJobObject.argtypes = [wt.HANDLE, wt.UINT]
    k32.TerminateJobObject.restype = wt.BOOL

    k32.SetHandleInformation.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD]
    k32.SetHandleInformation.restype = wt.BOOL

    k32.CreateProcessW.argtypes = [
        wt.LPCWSTR,
        wt.LPWSTR,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.BOOL,
        wt.DWORD,
        ctypes.c_void_p,
        wt.LPCWSTR,
        ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    k32.CreateProcessW.restype = wt.BOOL

    k32.ResumeThread.argtypes = [wt.HANDLE]
    k32.ResumeThread.restype = wt.DWORD

    k32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
    k32.WaitForSingleObject.restype = wt.DWORD

    k32.CloseHandle.argtypes = [wt.HANDLE]
    k32.CloseHandle.restype = wt.BOOL

    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = wt.BOOL

    return k32, psapi


def _build_pinned_worker_env() -> bytes:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONUTF8"] = "1"

    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root};{existing_pp}" if existing_pp else repo_root

    items = [f"{k}={v}" for k, v in sorted(env.items(), key=lambda kv: kv[0].upper())]
    block = "\0".join(items) + "\0\0"
    return block.encode("utf-16-le")


@dataclass(frozen=True)
class StepResult:
    """Result returned by SandboxedAgentRunner.init() or step()."""

    ok: bool
    action: Any = None
    step_array_flops: int = 0
    total_array_flops: int = 0
    step_py_ops: int = 0
    total_py_ops: int = 0
    step_peak_state_bits: int = 0
    peak_state_bits: int = 0
    wall_ms: float = 0.0
    os_rss_bytes: int = 0
    terminated_by_watchdog: bool = False
    disqualified: bool = False
    termination_reason: str | None = None
    error: str | None = None


_WATCHDOG_ERROR_KINDS = frozenset(
    {
        "wall_clock_timeout",
        "memory_limit",
        "compute_budget",
        "state_memory_budget",
        "worker_terminated",
    }
)


class SandboxedAgentRunner:
    """Windows 11 isolated worker runner with Job Object memory caps and wall-clock watchdogs."""

    def __init__(
        self,
        archive: S0Archive,
        manifest: AgentManifest,
        channel_spec: ChannelSpec,
        *,
        entry_module: str = "agent",
        step_timeout_s: float = 5.0,
        init_timeout_s: float | None = None,
        memory_budget_bytes: int = 64 * 1024 * 1024,
        baseline_commit_headroom_bytes: int = DEFAULT_BASELINE_COMMIT_HEADROOM_BYTES,
        init_max_array_flops: int | None = None,
        init_max_py_ops: int | None = None,
        init_max_state_bits: int | None = None,
        skip_ast_check: bool = False,
    ) -> None:
        if step_timeout_s <= 0.0:
            raise ValueError(f"step_timeout_s must be > 0, got {step_timeout_s}")
        if memory_budget_bytes <= 0:
            raise ValueError(f"memory_budget_bytes must be > 0, got {memory_budget_bytes}")

        # Verify manifest SHA-256 up front (AR-5).
        self.prior_verification = PriorVerifier().verify(archive, manifest)

        self.archive = archive
        self.manifest = manifest
        self.channel_spec = channel_spec
        self.entry_module = entry_module
        self.step_timeout_s = step_timeout_s
        self.init_timeout_s = (
            init_timeout_s if init_timeout_s is not None else max(10.0, step_timeout_s * 3.0)
        )
        self.memory_budget_bytes = memory_budget_bytes
        self.baseline_commit_headroom_bytes = baseline_commit_headroom_bytes
        self.init_max_array_flops = init_max_array_flops
        self.init_max_py_ops = init_max_py_ops
        self.init_max_state_bits = init_max_state_bits
        self.skip_ast_check = skip_ast_check

        self._k32, self._psapi = _get_win32_apis()
        self._h_job: wt.HANDLE | None = None
        self._h_process: wt.HANDLE | None = None
        self._stdin: Any = None
        self._stdout: Any = None
        self._stderr: Any = None
        self._stderr_lock = threading.Lock()
        self._stderr_buf = bytearray()
        self._stderr_thread: threading.Thread | None = None
        self._started: bool = False
        self._closed: bool = False
        self.terminated_by_watchdog: bool = False
        self.disqualified: bool = False
        self.total_array_flops: int = 0
        self.total_py_ops: int = 0
        self.peak_state_bits: int = 0
        self.peak_os_rss_bytes: int = 0
        self.total_wall_ms: float = 0.0

    @property
    def stderr_tail(self) -> str:
        """Return the bounded (<= 16 KiB) UTF-8 tail of worker stderr output."""
        with self._stderr_lock:
            return bytes(self._stderr_buf).decode("utf-8", errors="replace")

    def _start_stderr_drain(self, stream: Any) -> None:
        def _drain() -> None:
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    with self._stderr_lock:
                        self._stderr_buf.extend(chunk)
                        overflow = len(self._stderr_buf) - MAX_STDERR_BUFFER_BYTES
                        if overflow > 0:
                            del self._stderr_buf[:overflow]
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass

        thread = threading.Thread(target=_drain, name="sandbox-stderr-drain", daemon=True)
        self._stderr_thread = thread
        thread.start()

    def _query_os_rss_bytes(self) -> int:
        if not self._h_process:
            return self.peak_os_rss_bytes
        pmc = _PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        ok = self._psapi.GetProcessMemoryInfo(self._h_process, ctypes.byref(pmc), pmc.cb)
        if ok:
            rss = int(pmc.WorkingSetSize)
            if rss > self.peak_os_rss_bytes:
                self.peak_os_rss_bytes = rss
            return rss
        return self.peak_os_rss_bytes

    def _spawn_worker(self) -> None:
        if self._started:
            return
        if sys.platform != "win32":
            raise RuntimeError("SandboxedAgentRunner targets Windows 11 Win32 Job Objects")

        # 1. Create Job Object with PROCESS_MEMORY limit and KILL_ON_JOB_CLOSE (D1, R6).
        h_job = self._k32.CreateJobObjectW(None, None)
        if not h_job:
            raise OSError(f"CreateJobObjectW failed: {ctypes.get_last_error()}")

        limit_info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        limit_info.BasicLimitInformation.LimitFlags = (
            _JOB_OBJECT_LIMIT_PROCESS_MEMORY | _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        limit_info.ProcessMemoryLimit = (
            self.baseline_commit_headroom_bytes + self.memory_budget_bytes
        )
        if not self._k32.SetInformationJobObject(
            h_job,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(limit_info),
            ctypes.sizeof(limit_info),
        ):
            err = ctypes.get_last_error()
            self._k32.CloseHandle(h_job)
            raise OSError(f"SetInformationJobObject failed: {err}")

        # 2. Create inheritable child stdio pipes.
        in_r, in_w = os.pipe()
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        child_fds = (in_r, out_w, err_w)
        parent_fds = (in_w, out_r, err_r)

        try:
            for fd in child_fds:
                h = msvcrt.get_osfhandle(fd)
                if not self._k32.SetHandleInformation(h, _HANDLE_FLAG_INHERIT, _HANDLE_FLAG_INHERIT):
                    raise OSError(f"SetHandleInformation(inherit) failed: {ctypes.get_last_error()}")
            for fd in parent_fds:
                h = msvcrt.get_osfhandle(fd)
                if not self._k32.SetHandleInformation(h, _HANDLE_FLAG_INHERIT, 0):
                    raise OSError(f"SetHandleInformation(no-inherit) failed: {ctypes.get_last_error()}")

            si = _STARTUPINFOW()
            si.cb = ctypes.sizeof(si)
            si.dwFlags = _STARTF_USESTDHANDLES
            si.hStdInput = msvcrt.get_osfhandle(in_r)
            si.hStdOutput = msvcrt.get_osfhandle(out_w)
            si.hStdError = msvcrt.get_osfhandle(err_w)

            pi = _PROCESS_INFORMATION()
            cmd_line = subprocess.list2cmdline(
                [sys.executable, "-u", "-m", "testbed.sandbox", "--worker"]
            )
            cmd_buf = ctypes.create_unicode_buffer(cmd_line)
            env_raw = _build_pinned_worker_env()
            env_buf = ctypes.create_string_buffer(env_raw, len(env_raw))

            creation_flags = (
                _CREATE_SUSPENDED | _CREATE_UNICODE_ENVIRONMENT | _CREATE_NO_WINDOW
            )
            created = self._k32.CreateProcessW(
                None,
                cmd_buf,
                None,
                None,
                True,
                creation_flags,
                ctypes.cast(env_buf, ctypes.c_void_p),
                str(Path(__file__).resolve().parent.parent),
                ctypes.byref(si),
                ctypes.byref(pi),
            )
            if not created:
                raise OSError(f"CreateProcessW failed: {ctypes.get_last_error()}")

            # 3. Assign suspended process to Job Object BEFORE ResumeThread (R6)!
            if not self._k32.AssignProcessToJobObject(h_job, pi.hProcess):
                err = ctypes.get_last_error()
                self._k32.TerminateJobObject(h_job, 1)
                self._k32.CloseHandle(pi.hThread)
                self._k32.CloseHandle(pi.hProcess)
                raise OSError(f"AssignProcessToJobObject failed: {err}")

            # 4. Close child-side pipe ends in parent, then resume primary thread.
            for fd in child_fds:
                os.close(fd)
            child_fds = ()  # type: ignore[assignment]

            if self._k32.ResumeThread(pi.hThread) == 0xFFFFFFFF:
                err = ctypes.get_last_error()
                self._k32.TerminateJobObject(h_job, 1)
                self._k32.CloseHandle(pi.hThread)
                self._k32.CloseHandle(pi.hProcess)
                raise OSError(f"ResumeThread failed: {err}")

            self._k32.CloseHandle(pi.hThread)

            self._h_job = h_job
            self._h_process = pi.hProcess
            self._stdin = os.fdopen(in_w, "wb", buffering=0)
            self._stdout = os.fdopen(out_r, "rb", buffering=0)
            self._stderr = os.fdopen(err_r, "rb", buffering=0)
            self._start_stderr_drain(self._stderr)
            self._started = True
        except Exception:
            for fd in child_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            for fd in parent_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            if self._h_job is None:
                self._k32.CloseHandle(h_job)
            raise

    def _kill_job(self) -> None:
        if self._h_job is not None:
            self._k32.TerminateJobObject(self._h_job, 1)
        if self._h_process is not None:
            self._k32.WaitForSingleObject(self._h_process, 2000)

    def _rpc_call(
        self,
        payload: dict[str, Any],
        *,
        timeout_s: float,
    ) -> tuple[dict[str, Any] | None, str | None, float]:
        t0 = time.perf_counter()
        result_box: list[dict[str, Any]] = []
        error_box: list[BaseException] = []
        done = threading.Event()

        def _io_worker() -> None:
            try:
                _write_frame(self._stdin, payload)
                resp = _read_frame(self._stdout)
                result_box.append(resp)
            except BaseException as exc:  # noqa: BLE001
                error_box.append(exc)
            finally:
                done.set()

        thread = threading.Thread(target=_io_worker, daemon=True)
        thread.start()

        finished = done.wait(timeout=timeout_s)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.total_wall_ms += elapsed_ms

        if not finished:
            self._kill_job()
            thread.join(timeout=2.0)
            self.close()
            return None, "wall_clock_timeout", elapsed_ms

        if error_box:
            self._kill_job()
            self.close()
            return None, "worker_terminated", elapsed_ms

        return result_box[0], None, elapsed_ms

    def init(self) -> StepResult:
        if self._closed:
            raise RuntimeError("SandboxedAgentRunner is already closed")

        # Parent-side static AST pre-check before spawning worker unless explicitly skipped for defense-in-depth tests.
        if not self.skip_ast_check:
            try:
                ASTImportGuard().validate_archive(self.archive)
            except SandboxViolationError as exc:
                self.disqualified = True
                self.close()
                return StepResult(
                    ok=False,
                    disqualified=True,
                    termination_reason="sandbox_violation",
                    error=str(exc),
                )

        self._spawn_worker()
        req: dict[str, Any] = {
            "cmd": "init",
            "archive_b64": base64.b64encode(self.archive.archive_bytes).decode("ascii"),
            "expected_sha256": self.archive.sha256,
            "channel_spec": dataclasses.asdict(self.channel_spec),
            "entry_module": self.entry_module,
            "max_array_flops": self.init_max_array_flops,
            "max_py_ops": self.init_max_py_ops,
            "max_state_bits": self.init_max_state_bits,
            "skip_ast_check": self.skip_ast_check,
        }
        resp, transport_err, wall_ms = self._rpc_call(req, timeout_s=self.init_timeout_s)
        if transport_err is not None or resp is None:
            self.terminated_by_watchdog = True
            return StepResult(
                ok=False,
                wall_ms=wall_ms,
                os_rss_bytes=self.peak_os_rss_bytes,
                terminated_by_watchdog=True,
                termination_reason=transport_err or "worker_terminated",
                error=f"Worker failed during init: {transport_err}",
            )

        rss = self._query_os_rss_bytes()
        if not resp.get("ok"):
            err_kind = str(resp.get("error_kind", "agent_exception"))
            is_watchdog = err_kind in _WATCHDOG_ERROR_KINDS
            is_disq = err_kind in ("sandbox_violation", "audit_violation", "prior_verification_error")
            self.terminated_by_watchdog = is_watchdog
            self.disqualified = is_disq
            self._kill_job()
            self.close()
            return StepResult(
                ok=False,
                wall_ms=wall_ms,
                os_rss_bytes=rss,
                terminated_by_watchdog=is_watchdog,
                disqualified=is_disq,
                termination_reason=err_kind,
                error=str(resp.get("error", "")),
            )

        self.total_array_flops = int(resp["total_array_flops"])
        self.total_py_ops = int(resp["total_py_ops"])
        self.peak_state_bits = int(resp["peak_state_bits"])
        return StepResult(
            ok=True,
            step_array_flops=int(resp["step_array_flops"]),
            total_array_flops=self.total_array_flops,
            step_py_ops=int(resp["step_py_ops"]),
            total_py_ops=self.total_py_ops,
            step_peak_state_bits=int(resp["step_peak_state_bits"]),
            peak_state_bits=self.peak_state_bits,
            wall_ms=wall_ms,
            os_rss_bytes=rss,
        )

    def step(
        self,
        obs: Sequence[float | int],
        viability: Sequence[float],
        budget: StepBudget,
    ) -> StepResult:
        if self._closed or not self._started:
            return StepResult(
                ok=False,
                terminated_by_watchdog=self.terminated_by_watchdog,
                disqualified=self.disqualified,
                termination_reason="runner_closed",
                error="Worker is not running",
            )

        req = {
            "cmd": "step",
            "obs": [int(x) if isinstance(x, (int, _real_np.integer)) else float(x) for x in obs],
            "viability": [float(x) for x in viability],
            "budget": dataclasses.asdict(budget),
        }
        resp, transport_err, wall_ms = self._rpc_call(req, timeout_s=self.step_timeout_s)
        if transport_err is not None or resp is None:
            self.terminated_by_watchdog = True
            return StepResult(
                ok=False,
                total_array_flops=self.total_array_flops,
                total_py_ops=self.total_py_ops,
                peak_state_bits=self.peak_state_bits,
                wall_ms=wall_ms,
                os_rss_bytes=self.peak_os_rss_bytes,
                terminated_by_watchdog=True,
                termination_reason=transport_err or "worker_terminated",
                error=f"Watchdog terminated worker: {transport_err}",
            )

        rss = self._query_os_rss_bytes()
        if not resp.get("ok"):
            err_kind = str(resp.get("error_kind", "agent_exception"))
            is_watchdog = err_kind in _WATCHDOG_ERROR_KINDS
            is_disq = err_kind in ("sandbox_violation", "audit_violation", "prior_verification_error")
            self.terminated_by_watchdog = is_watchdog
            self.disqualified = is_disq
            self._kill_job()
            self.close()
            return StepResult(
                ok=False,
                total_array_flops=self.total_array_flops,
                total_py_ops=self.total_py_ops,
                peak_state_bits=self.peak_state_bits,
                wall_ms=wall_ms,
                os_rss_bytes=rss,
                terminated_by_watchdog=is_watchdog,
                disqualified=is_disq,
                termination_reason=err_kind,
                error=str(resp.get("error", "")),
            )

        step_flops = int(resp["step_array_flops"])
        step_py_ops = int(resp["step_py_ops"])
        step_peak_bits = int(resp["step_peak_state_bits"])
        self.total_array_flops = int(resp["total_array_flops"])
        self.total_py_ops = int(resp["total_py_ops"])
        self.peak_state_bits = int(resp["peak_state_bits"])

        # Defense-in-depth parent budget check.
        if (
            step_flops > budget.max_array_flops
            or step_py_ops > budget.max_py_ops
            or step_peak_bits > budget.max_state_bits
        ):
            self.terminated_by_watchdog = True
            self._kill_job()
            self.close()
            return StepResult(
                ok=False,
                step_array_flops=step_flops,
                total_array_flops=self.total_array_flops,
                step_py_ops=step_py_ops,
                total_py_ops=self.total_py_ops,
                step_peak_state_bits=step_peak_bits,
                peak_state_bits=self.peak_state_bits,
                wall_ms=wall_ms,
                os_rss_bytes=rss,
                terminated_by_watchdog=True,
                termination_reason="compute_budget",
                error="Parent budget check exceeded",
            )

        return StepResult(
            ok=True,
            action=resp["action"],
            step_array_flops=step_flops,
            total_array_flops=self.total_array_flops,
            step_py_ops=step_py_ops,
            total_py_ops=self.total_py_ops,
            step_peak_state_bits=step_peak_bits,
            peak_state_bits=self.peak_state_bits,
            wall_ms=wall_ms,
            os_rss_bytes=rss,
        )

    def probe_audit_hook(self, probe_kind: str) -> dict[str, Any]:
        """Diagnostic IPC probe confirming worker sys.addaudithook blocks forbidden events."""
        if self._closed or not self._started:
            raise RuntimeError("Worker is not running")
        resp, transport_err, _ = self._rpc_call(
            {"cmd": "audit_probe", "probe": probe_kind},
            timeout_s=self.step_timeout_s,
        )
        if transport_err is not None or resp is None:
            return {"ok": False, "error_kind": transport_err or "worker_terminated"}
        return resp

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        if self._started and self._stdin is not None and not self.terminated_by_watchdog:
            try:
                _write_frame(self._stdin, {"cmd": "shutdown"})
            except Exception:
                pass

        for stream in (self._stdin, self._stdout):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._stdin = None
        self._stdout = None

        if self._h_process is not None:
            self._k32.WaitForSingleObject(self._h_process, 500)

        if self._h_job is not None:
            # KILL_ON_JOB_CLOSE guarantees process tree cleanup on CloseHandle,
            # closing the child's stderr write end so the drain thread exits on EOF.
            self._k32.CloseHandle(self._h_job)
            self._h_job = None

        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)
            self._stderr_thread = None

        if self._stderr is not None:
            try:
                self._stderr.close()
            except Exception:
                pass
            self._stderr = None

        if self._h_process is not None:
            self._k32.CloseHandle(self._h_process)
            self._h_process = None

    def __enter__(self) -> SandboxedAgentRunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker_main())
