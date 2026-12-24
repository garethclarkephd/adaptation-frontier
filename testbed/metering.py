"""Deterministic compute and memory metering: MeteredArrayProxy, PyOpsMeter, PeakStateMeter."""

from __future__ import annotations

import dataclasses
import math
import struct
import sys
import tracemalloc
from contextlib import contextmanager
from types import CodeType, MethodType
from typing import Any, Callable, Iterator, NoReturn

import numpy as _np
import numpy.fft as _np_fft

from testbed.cbor import canonical_cbor_dumps

def _get_loaded_torch() -> Any | None:
    """Return torch module only if already explicitly imported (avoids eager CUDA DLL commit)."""
    return sys.modules.get("torch")


class ComputeBudgetExceeded(RuntimeError):
    """Raised when an agent exceeds its per-step array_flops or py_ops budget."""


class FlopCounter:
    """Deterministic accumulator and optional per-step cap for metered array FLOPs."""

    __slots__ = ("total_flops", "step_flops", "step_limit")

    def __init__(self, step_limit: int | None = None) -> None:
        self.total_flops: int = 0
        self.step_flops: int = 0
        self.step_limit: int | None = step_limit

    def begin_step(self, step_limit: int | None = None) -> None:
        self.step_flops = 0
        self.step_limit = step_limit

    def reset(self) -> None:
        self.total_flops = 0
        self.step_flops = 0

    def add(self, flops: int) -> None:
        inc = int(flops)
        if inc < 0:
            raise ValueError(f"FLOP increment must be >= 0, got {inc}")
        self.total_flops += inc
        self.step_flops += inc
        if self.step_limit is not None and self.step_flops > self.step_limit:
            raise ComputeBudgetExceeded(
                f"array_flops budget exceeded: {self.step_flops} > {self.step_limit}"
            )


def _matmul_flops(a_shape: tuple[int, ...], b_shape: tuple[int, ...]) -> int:
    if len(a_shape) == 0 or len(b_shape) == 0:
        return 1
    if len(a_shape) == 1 and len(b_shape) == 1:
        return 2 * a_shape[0]
    if len(a_shape) == 2 and len(b_shape) == 1:
        return 2 * a_shape[0] * a_shape[1]
    if len(a_shape) == 1 and len(b_shape) == 2:
        return 2 * a_shape[0] * b_shape[1]
    # General batched matmul (..., M, K) @ (..., K, N)
    m = a_shape[-2] if len(a_shape) >= 2 else 1
    k = a_shape[-1]
    n = b_shape[-1] if len(b_shape) >= 2 else 1
    batch_a = a_shape[:-2] if len(a_shape) > 2 else ()
    batch_b = b_shape[:-2] if len(b_shape) > 2 else ()
    bcast = _np.broadcast_shapes(batch_a, batch_b)
    batch_size = math.prod(bcast) if bcast else 1
    return 2 * batch_size * m * k * n


def _dot_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], result: Any) -> int:
    a = _np.asarray(raw_args[0])
    b = _np.asarray(raw_args[1])
    if a.ndim == 0 or b.ndim == 0:
        return int(result.size) if isinstance(result, _np.ndarray) else 1
    if a.ndim == 1 and b.ndim == 1:
        return 2 * a.shape[0]
    if a.ndim == 2 and b.ndim == 2:
        return 2 * a.shape[0] * a.shape[1] * b.shape[1]
    if b.ndim == 1:
        return 2 * a.size
    out_size = int(result.size) if isinstance(result, _np.ndarray) else 1
    return 2 * out_size * a.shape[-1]


def _matmul_fn_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], _result: Any) -> int:
    a = _np.asarray(raw_args[0])
    b = _np.asarray(raw_args[1])
    return _matmul_flops(a.shape, b.shape)


def _vdot_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], _result: Any) -> int:
    a = _np.asarray(raw_args[0])
    return 2 * int(a.size)


def _inner_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], result: Any) -> int:
    a = _np.asarray(raw_args[0])
    out_size = int(result.size) if isinstance(result, _np.ndarray) else 1
    inner_dim = a.shape[-1] if a.ndim > 0 else 1
    return 2 * out_size * inner_dim


def _outer_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], result: Any) -> int:
    if isinstance(result, _np.ndarray):
        return int(result.size)
    return int(_np.asarray(raw_args[0]).size * _np.asarray(raw_args[1]).size)


def _tensordot_flops(raw_args: tuple[Any, ...], raw_kwargs: dict[str, Any], result: Any) -> int:
    a = _np.asarray(raw_args[0])
    b = _np.asarray(raw_args[1])
    axes = raw_args[2] if len(raw_args) >= 3 else raw_kwargs.get("axes", 2)
    out_size = int(result.size) if isinstance(result, _np.ndarray) else 1
    if isinstance(axes, int):
        contracted = math.prod(a.shape[-axes:]) if axes > 0 else 1
    else:
        axes_a = (axes[0],) if isinstance(axes[0], int) else tuple(axes[0])
        contracted = math.prod(a.shape[ax] for ax in axes_a) if axes_a else 1
    return max(1, 2 * out_size * int(contracted))


def _einsum_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], result: Any) -> int:
    try:
        _, info = _np.einsum_path(*raw_args, optimize=False)
        for line in str(info).splitlines():
            if "Naive scaling:" in line or "Optimized FLOP count:" in line:
                parts = line.split(":")
                if len(parts) == 2:
                    val = float(parts[1].strip())
                    if math.isfinite(val) and val > 0:
                        return max(1, int(round(val)))
    except Exception:
        pass
    out_size = int(result.size) if isinstance(result, _np.ndarray) else 1
    max_in = max(
        (int(_np.asarray(x).size) for x in raw_args if not isinstance(x, str)),
        default=1,
    )
    return max(1, 2 * max(out_size, max_in))


def _fft_flops(raw_args: tuple[Any, ...], raw_kwargs: dict[str, Any], result: Any) -> int:
    arr = _np.asarray(raw_args[0])
    out_size = int(result.size) if isinstance(result, _np.ndarray) else int(arr.size)
    n_param = raw_kwargs.get("n")
    s_param = raw_kwargs.get("s")
    if isinstance(n_param, int) and n_param > 0:
        transform_n = n_param
    elif s_param is not None:
        transform_n = max(2, math.prod(int(x) for x in s_param))
    else:
        axis = raw_kwargs.get("axis", -1)
        axes = raw_kwargs.get("axes")
        if axes is not None:
            transform_n = max(2, math.prod(arr.shape[ax] for ax in axes))
        elif arr.ndim > 0:
            transform_n = max(2, arr.shape[axis])
        else:
            transform_n = 2
    total_elems = max(1, max(int(arr.size), out_size))
    return max(1, int(round(5.0 * total_elems * math.log2(max(2, transform_n)))))


def _input_size_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], _result: Any) -> int:
    return max(1, int(_np.asarray(raw_args[0]).size))


def _variance_flops(raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], _result: Any) -> int:
    return max(1, 3 * int(_np.asarray(raw_args[0]).size))


def _output_size_flops(_raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], result: Any) -> int:
    if isinstance(result, _np.ndarray):
        return int(result.size)
    return 1


def _sort_flops(raw_args: tuple[Any, ...], raw_kwargs: dict[str, Any], _result: Any) -> int:
    arr = _np.asarray(raw_args[0])
    axis = raw_kwargs.get("axis", -1)
    if axis is None or arr.ndim == 0:
        axis_len = max(2, int(arr.size))
    else:
        axis_len = max(2, int(arr.shape[axis]))
    return max(1, int(round(int(arr.size) * math.log2(axis_len))))


def _zero_flops(_raw_args: tuple[Any, ...], _raw_kwargs: dict[str, Any], _result: Any) -> int:
    return 0


_FlopEstimator = Callable[[tuple[Any, ...], dict[str, Any], Any], int]

_APPROVED_ARRAY_FUNCTIONS: dict[Any, _FlopEstimator] = {
    # Linear products (allowed by AR-4)
    _np.matmul: _matmul_fn_flops,
    _np.dot: _dot_flops,
    _np.vdot: _vdot_flops,
    _np.inner: _inner_flops,
    _np.outer: _outer_flops,
    _np.tensordot: _tensordot_flops,
    _np.einsum: _einsum_flops,
    # Safe FFT (allowed by AR-4)
    _np_fft.fft: _fft_flops,
    _np_fft.ifft: _fft_flops,
    _np_fft.rfft: _fft_flops,
    _np_fft.irfft: _fft_flops,
    _np_fft.fft2: _fft_flops,
    _np_fft.ifft2: _fft_flops,
    _np_fft.fftn: _fft_flops,
    _np_fft.ifftn: _fft_flops,
    _np_fft.rfft2: _fft_flops,
    _np_fft.irfft2: _fft_flops,
    _np_fft.rfftn: _fft_flops,
    _np_fft.irfftn: _fft_flops,
    _np_fft.fftshift: _zero_flops,
    _np_fft.ifftshift: _zero_flops,
    # Reductions & elementary statistics
    _np.sum: _input_size_flops,
    _np.mean: _input_size_flops,
    _np.std: _variance_flops,
    _np.var: _variance_flops,
    _np.min: _input_size_flops,
    _np.amin: _input_size_flops,
    _np.max: _input_size_flops,
    _np.amax: _input_size_flops,
    _np.argmin: _input_size_flops,
    _np.argmax: _input_size_flops,
    _np.prod: _input_size_flops,
    _np.cumsum: _input_size_flops,
    _np.cumprod: _input_size_flops,
    _np.all: _input_size_flops,
    _np.any: _input_size_flops,
    _np.median: _sort_flops,
    _np.diff: _output_size_flops,
    # Elementwise & array manipulation
    _np.clip: _output_size_flops,
    _np.where: _output_size_flops,
    _np.round: _output_size_flops,
    _np.around: _output_size_flops,
    _np.allclose: _input_size_flops,
    _np.isclose: _output_size_flops,
    _np.array_equal: _input_size_flops,
    _np.sort: _sort_flops,
    _np.argsort: _sort_flops,
    _np.concatenate: _zero_flops,
    _np.stack: _zero_flops,
    _np.vstack: _zero_flops,
    _np.hstack: _zero_flops,
    _np.reshape: _zero_flops,
    _np.transpose: _zero_flops,
    _np.swapaxes: _zero_flops,
    _np.moveaxis: _zero_flops,
    _np.squeeze: _zero_flops,
    _np.expand_dims: _zero_flops,
    _np.copy: _zero_flops,
    _np.ravel: _zero_flops,
    _np.pad: _zero_flops,
    _np.tile: _zero_flops,
    _np.repeat: _zero_flops,
    _np.split: _zero_flops,
    _np.array_split: _zero_flops,
    _np.broadcast_to: _zero_flops,
    _np.zeros_like: _zero_flops,
    _np.ones_like: _zero_flops,
    _np.empty_like: _zero_flops,
    _np.full_like: _zero_flops,
    _np.diag: _zero_flops,
    _np.diagonal: _zero_flops,
    _np.trace: _input_size_flops,
    _np.nonzero: _input_size_flops,
    _np.take: _zero_flops,
}


def _unwrap_tree(obj: Any, found_counters: list[FlopCounter]) -> Any:
    if isinstance(obj, MeteredArrayProxy):
        found_counters.append(object.__getattribute__(obj, "_counter"))
        return object.__getattribute__(obj, "_data")
    if isinstance(obj, tuple):
        return tuple(_unwrap_tree(item, found_counters) for item in obj)
    if isinstance(obj, list):
        return [_unwrap_tree(item, found_counters) for item in obj]
    if isinstance(obj, dict):
        return {k: _unwrap_tree(v, found_counters) for k, v in obj.items()}
    return obj


def _wrap_tree(obj: Any, counter: FlopCounter) -> Any:
    if isinstance(obj, _np.ndarray):
        return MeteredArrayProxy(obj, counter)
    if isinstance(obj, tuple):
        return tuple(_wrap_tree(item, counter) for item in obj)
    if isinstance(obj, list):
        return [_wrap_tree(item, counter) for item in obj]
    return obj


def _unwrap_proxy_data(proxy: MeteredArrayProxy) -> _np.ndarray:
    """Trusted internal helper for testbed metering/serialization; not exposed to agents."""
    return object.__getattribute__(proxy, "_data")


def _unwrap_proxy_counter(proxy: MeteredArrayProxy) -> FlopCounter:
    return object.__getattribute__(proxy, "_counter")


class _SealedMethod:
    """Opaque bound-method wrapper blocking __globals__, __func__, __self__, and private introspection."""

    __slots__ = ("_fn",)

    def __init__(self, fn: Callable[..., Any]) -> None:
        object.__setattr__(self, "_fn", fn)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return object.__getattribute__(self, "_fn")(*args, **kwargs)

    def __getattribute__(self, name: str) -> Any:
        if name in ("__class__", "__dict__"):
            raise AttributeError(f"Access to internal attribute {name!r} is blocked")
        if name.startswith("_"):
            raise PermissionError(f"Access to private attribute {name!r} is forbidden")
        raise AttributeError(f"Sealed method has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError(f"Mutation of attribute {name!r} on sealed method is forbidden")

    def __delattr__(self, name: str) -> None:
        raise PermissionError(f"Deletion of attribute {name!r} on sealed method is forbidden")


class MeteredArrayProxy:
    """Array wrapper metering __array_ufunc__ and __array_function__ while blocking __array__ unwrap."""

    __slots__ = ("_data", "_counter")
    __array_priority__ = 1000.0

    def __init__(self, data: _np.ndarray, counter: FlopCounter) -> None:
        if not isinstance(data, _np.ndarray):
            data = _np.asarray(data)
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_counter", counter)

    def __getattribute__(self, name: str) -> Any:
        if name == "__array__":
            return _SealedMethod(object.__getattribute__(self, "__array__"))
        if name in ("__class__", "__dict__", "__array_struct__", "__array_interface__"):
            raise AttributeError(
                f"Access to internal attribute {name!r} on MeteredArrayProxy is blocked"
            )
        if name.startswith("_"):
            raise PermissionError(
                f"Access to private attribute {name!r} on MeteredArrayProxy is forbidden"
            )
        val = object.__getattribute__(self, name)
        if isinstance(val, MethodType):
            return _SealedMethod(val)
        return val

    def __setattr__(self, name: str, value: Any) -> None:
        raise PermissionError(
            f"External attribute mutation {name!r} on MeteredArrayProxy is forbidden"
        )

    def __delattr__(self, name: str) -> None:
        raise PermissionError(
            f"External attribute deletion {name!r} on MeteredArrayProxy is forbidden"
        )

    def __array__(self, dtype: Any = None, copy: Any = None) -> NoReturn:
        raise TypeError(
            "Implicit __array__ unwrap of MeteredArrayProxy is forbidden; "
            "use approved numpy operations"
        )

    def __array_ufunc__(
        self,
        ufunc: _np.ufunc,
        method: str,
        *inputs: Any,
        **kwargs: Any,
    ) -> Any:
        counters: list[FlopCounter] = []
        raw_inputs = tuple(_unwrap_tree(x, counters) for x in inputs)
        out_kw = kwargs.get("out")
        raw_kwargs = dict(kwargs)
        if out_kw is not None:
            raw_kwargs["out"] = _unwrap_tree(out_kw, counters)

        counter = counters[0] if counters else _unwrap_proxy_counter(self)
        func = getattr(ufunc, method)
        result = func(*raw_inputs, **raw_kwargs)

        if ufunc is _np.matmul and method == "__call__":
            a_arr = _np.asarray(raw_inputs[0])
            b_arr = _np.asarray(raw_inputs[1])
            flops = _matmul_flops(a_arr.shape, b_arr.shape)
        elif method in ("reduce", "accumulate", "reduceat"):
            flops = int(_np.asarray(raw_inputs[0]).size)
        elif isinstance(result, _np.ndarray):
            flops = int(result.size)
        elif isinstance(result, tuple):
            flops = sum(int(x.size) if isinstance(x, _np.ndarray) else 1 for x in result)
        else:
            flops = 1

        counter.add(flops)

        if out_kw is not None:
            if isinstance(out_kw, tuple) and len(out_kw) == 1:
                return out_kw[0]
            return out_kw
        return _wrap_tree(result, counter)

    def __array_function__(
        self,
        func: Callable[..., Any],
        types: tuple[type, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        estimator = _APPROVED_ARRAY_FUNCTIONS.get(func)
        if estimator is None:
            mod = getattr(func, "__module__", "")
            name = getattr(func, "__name__", repr(func))
            raise PermissionError(f"Unapproved numpy function blocked by MeteredArrayProxy: {mod}.{name}")

        counters: list[FlopCounter] = []
        raw_args = tuple(_unwrap_tree(a, counters) for a in args)
        raw_kwargs = {k: _unwrap_tree(v, counters) for k, v in kwargs.items()}
        counter = counters[0] if counters else _unwrap_proxy_counter(self)

        result = func(*raw_args, **raw_kwargs)
        flops = estimator(raw_args, raw_kwargs, result)
        if flops > 0:
            counter.add(flops)
        return _wrap_tree(result, counter)

    # Properties
    @property
    def shape(self) -> tuple[int, ...]:
        return _unwrap_proxy_data(self).shape

    @property
    def ndim(self) -> int:
        return _unwrap_proxy_data(self).ndim

    @property
    def size(self) -> int:
        return int(_unwrap_proxy_data(self).size)

    @property
    def dtype(self) -> _np.dtype[Any]:
        return _unwrap_proxy_data(self).dtype

    @property
    def nbytes(self) -> int:
        return int(_unwrap_proxy_data(self).nbytes)

    @property
    def T(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).T, _unwrap_proxy_counter(self))

    @property
    def real(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).real, _unwrap_proxy_counter(self))

    @property
    def imag(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).imag, _unwrap_proxy_counter(self))

    # Indexing & container protocols
    def __len__(self) -> int:
        return len(_unwrap_proxy_data(self))

    def __iter__(self) -> Iterator[Any]:
        data = _unwrap_proxy_data(self)
        counter = _unwrap_proxy_counter(self)
        for item in data:
            yield MeteredArrayProxy(item, counter) if isinstance(item, _np.ndarray) else item

    def __getitem__(self, key: Any) -> Any:
        raw_key = _unwrap_tree(key, [])
        res = _unwrap_proxy_data(self)[raw_key]
        if isinstance(res, _np.ndarray):
            return MeteredArrayProxy(res, _unwrap_proxy_counter(self))
        return res

    def __setitem__(self, key: Any, value: Any) -> None:
        raw_key = _unwrap_tree(key, [])
        raw_val = _unwrap_tree(value, [])
        _unwrap_proxy_data(self)[raw_key] = raw_val

    # Operators delegated through ufuncs so all FLOPs are metered
    def __add__(self, other: Any) -> Any:
        return _np.add(self, other)

    def __radd__(self, other: Any) -> Any:
        return _np.add(other, self)

    def __sub__(self, other: Any) -> Any:
        return _np.subtract(self, other)

    def __rsub__(self, other: Any) -> Any:
        return _np.subtract(other, self)

    def __mul__(self, other: Any) -> Any:
        return _np.multiply(self, other)

    def __rmul__(self, other: Any) -> Any:
        return _np.multiply(other, self)

    def __truediv__(self, other: Any) -> Any:
        return _np.true_divide(self, other)

    def __rtruediv__(self, other: Any) -> Any:
        return _np.true_divide(other, self)

    def __floordiv__(self, other: Any) -> Any:
        return _np.floor_divide(self, other)

    def __rfloordiv__(self, other: Any) -> Any:
        return _np.floor_divide(other, self)

    def __mod__(self, other: Any) -> Any:
        return _np.remainder(self, other)

    def __rmod__(self, other: Any) -> Any:
        return _np.remainder(other, self)

    def __pow__(self, other: Any) -> Any:
        return _np.power(self, other)

    def __rpow__(self, other: Any) -> Any:
        return _np.power(other, self)

    def __matmul__(self, other: Any) -> Any:
        return _np.matmul(self, other)

    def __rmatmul__(self, other: Any) -> Any:
        return _np.matmul(other, self)

    def __neg__(self) -> Any:
        return _np.negative(self)

    def __pos__(self) -> Any:
        return _np.positive(self)

    def __abs__(self) -> Any:
        return _np.abs(self)

    def __eq__(self, other: Any) -> Any:  # type: ignore[override]
        return _np.equal(self, other)

    def __ne__(self, other: Any) -> Any:  # type: ignore[override]
        return _np.not_equal(self, other)

    def __lt__(self, other: Any) -> Any:
        return _np.less(self, other)

    def __le__(self, other: Any) -> Any:
        return _np.less_equal(self, other)

    def __gt__(self, other: Any) -> Any:
        return _np.greater(self, other)

    def __ge__(self, other: Any) -> Any:
        return _np.greater_equal(self, other)

    # Common safe array methods
    def copy(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).copy(), _unwrap_proxy_counter(self))

    def reshape(self, *shape: Any, order: str = "C") -> MeteredArrayProxy:
        return MeteredArrayProxy(
            _unwrap_proxy_data(self).reshape(*shape, order=order),
            _unwrap_proxy_counter(self),
        )

    def transpose(self, *axes: Any) -> MeteredArrayProxy:
        return MeteredArrayProxy(
            _unwrap_proxy_data(self).transpose(*axes),
            _unwrap_proxy_counter(self),
        )

    def astype(self, dtype: Any, copy: bool = True) -> MeteredArrayProxy:
        return MeteredArrayProxy(
            _unwrap_proxy_data(self).astype(dtype, copy=copy),
            _unwrap_proxy_counter(self),
        )

    def flatten(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).flatten(), _unwrap_proxy_counter(self))

    def ravel(self) -> MeteredArrayProxy:
        return MeteredArrayProxy(_unwrap_proxy_data(self).ravel(), _unwrap_proxy_counter(self))

    def tolist(self) -> Any:
        return _unwrap_proxy_data(self).tolist()

    def item(self, *args: Any) -> Any:
        return _unwrap_proxy_data(self).item(*args)

    def dot(self, b: Any) -> Any:
        return _np.dot(self, b)

    def sum(self, *args: Any, **kwargs: Any) -> Any:
        return _np.sum(self, *args, **kwargs)

    def mean(self, *args: Any, **kwargs: Any) -> Any:
        return _np.mean(self, *args, **kwargs)

    def std(self, *args: Any, **kwargs: Any) -> Any:
        return _np.std(self, *args, **kwargs)

    def var(self, *args: Any, **kwargs: Any) -> Any:
        return _np.var(self, *args, **kwargs)

    def min(self, *args: Any, **kwargs: Any) -> Any:
        return _np.min(self, *args, **kwargs)

    def max(self, *args: Any, **kwargs: Any) -> Any:
        return _np.max(self, *args, **kwargs)

    def argmin(self, *args: Any, **kwargs: Any) -> Any:
        return _np.argmin(self, *args, **kwargs)

    def argmax(self, *args: Any, **kwargs: Any) -> Any:
        return _np.argmax(self, *args, **kwargs)

    def clip(self, a_min: Any, a_max: Any) -> Any:
        return _np.clip(self, a_min, a_max)

    def prod(self, *args: Any, **kwargs: Any) -> Any:
        return _np.prod(self, *args, **kwargs)

    def all(self, *args: Any, **kwargs: Any) -> Any:
        return _np.all(self, *args, **kwargs)

    def any(self, *args: Any, **kwargs: Any) -> Any:
        return _np.any(self, *args, **kwargs)

    def cumsum(self, *args: Any, **kwargs: Any) -> Any:
        return _np.cumsum(self, *args, **kwargs)

    def round(self, decimals: int = 0) -> Any:
        return _np.round(self, decimals=decimals)

    def __float__(self) -> float:
        return float(_unwrap_proxy_data(self).item())

    def __int__(self) -> int:
        return int(_unwrap_proxy_data(self).item())

    def __bool__(self) -> bool:
        return bool(_unwrap_proxy_data(self))

    def __repr__(self) -> str:
        data = _unwrap_proxy_data(self)
        return f"MeteredArrayProxy(shape={data.shape}, dtype={data.dtype.str})"


def create_torch_dispatch_mode(counter: FlopCounter) -> Any:
    """Lazily construct a TorchDispatchMode FLOP meter only when torch is explicitly enabled."""
    try:
        import torch  # noqa: F401
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError as exc:
        raise RuntimeError("Optional dependency 'torch' is not installed") from exc

    class _MeteredTorchDispatchMode(TorchDispatchMode):
        _BLOCKED_PREFIXES = ("linalg_", "cholesky", "svd", "qr", "solve", "eig", "inverse")

        def __init__(self, flop_counter: FlopCounter) -> None:
            super().__init__()
            self._counter = flop_counter

        def __torch_dispatch__(
            self,
            func: Any,
            types: tuple[type, ...],
            args: tuple[Any, ...] = (),
            kwargs: dict[str, Any] | None = None,
        ) -> Any:
            kwargs = kwargs or {}
            op_name = getattr(getattr(func, "_overloadpacket", func), "__name__", str(func))
            normalized_op = op_name.lstrip("_")
            if any(normalized_op.startswith(prefix) for prefix in self._BLOCKED_PREFIXES):
                raise PermissionError(f"Unapproved torch ATen op blocked: {op_name}")
            out = func(*args, **kwargs)
            if op_name in ("mm", "matmul", "bmm") and len(args) >= 2:
                flops = _matmul_flops(tuple(args[0].shape), tuple(args[1].shape))
            elif op_name == "addmm" and len(args) >= 3:
                flops = _matmul_flops(tuple(args[1].shape), tuple(args[2].shape)) + int(
                    out.numel()
                )
            elif hasattr(out, "numel"):
                flops = int(out.numel())
            else:
                flops = 1
            self._counter.add(flops)
            return out

    return _MeteredTorchDispatchMode(counter)


def MeteredTorchDispatchMode(counter: FlopCounter) -> Any:
    """Factory returning an active TorchDispatchMode FLOP meter when torch is explicitly enabled."""
    return create_torch_dispatch_mode(counter)


class PyOpsMeter:
    """Python 3.14 sys.monitoring instruction meter strictly scoped to <S0:...> code objects."""

    def __init__(self, prefix: str = "<S0:") -> None:
        self._prefix = prefix
        self._tool_id: int | None = None
        self._tracked_codes: set[CodeType] = set()
        self._running: bool = False
        self._active: bool = True
        self.count: int = 0
        self.step_count: int = 0
        self.step_limit: int | None = None

    @staticmethod
    def _allocate_tool_id() -> int:
        mon = sys.monitoring
        for candidate in (2, 3, 4, 5, 1, 0):
            if mon.get_tool(candidate) is None:
                mon.use_tool_id(candidate, "testbed_py_ops_meter")
                return candidate
        raise RuntimeError("No free sys.monitoring tool_id available")

    def _on_instruction(self, _code: CodeType, _offset: int) -> None:
        if not self._active:
            return
        self.count += 1
        self.step_count += 1
        if self.step_limit is not None and self.step_count > self.step_limit:
            raise ComputeBudgetExceeded(
                f"py_ops budget exceeded: {self.step_count} > {self.step_limit}"
            )

    def _on_py_start(self, code: CodeType, _offset: int) -> Any:
        mon = sys.monitoring
        if self._tool_id is not None and code.co_filename.startswith(self._prefix):
            if code not in self._tracked_codes:
                self._tracked_codes.add(code)
                mon.set_local_events(self._tool_id, code, mon.events.INSTRUCTION)
        return mon.DISABLE

    def register_code(self, code: CodeType) -> None:
        if self._tool_id is None:
            return
        if code.co_filename.startswith(self._prefix) and code not in self._tracked_codes:
            self._tracked_codes.add(code)
            sys.monitoring.set_local_events(
                self._tool_id, code, sys.monitoring.events.INSTRUCTION
            )

    def start(self) -> None:
        if self._running:
            return
        mon = sys.monitoring
        tid = self._allocate_tool_id()
        self._tool_id = tid
        mon.register_callback(tid, mon.events.INSTRUCTION, self._on_instruction)
        mon.register_callback(tid, mon.events.PY_START, self._on_py_start)
        mon.set_events(tid, mon.events.PY_START)
        self._running = True
        self._active = True

    def stop(self) -> None:
        if not self._running or self._tool_id is None:
            return
        mon = sys.monitoring
        tid = self._tool_id
        try:
            mon.set_events(tid, mon.events.NO_EVENTS)
            for code in list(self._tracked_codes):
                mon.set_local_events(tid, code, mon.events.NO_EVENTS)
            mon.register_callback(tid, mon.events.INSTRUCTION, None)
            mon.register_callback(tid, mon.events.PY_START, None)
        finally:
            self._tracked_codes.clear()
            mon.free_tool_id(tid)
            self._tool_id = None
            self._running = False

    def reset(self) -> None:
        self.count = 0
        self.step_count = 0

    def begin_step(self, step_limit: int | None = None) -> None:
        self.step_count = 0
        self.step_limit = step_limit
        self._active = True

    def end_step(self) -> int:
        self._active = False
        self.step_limit = None
        return self.step_count

    @contextmanager
    def measure(self, step_limit: int | None = None) -> Iterator[PyOpsMeter]:
        self.begin_step(step_limit=step_limit)
        try:
            yield self
        finally:
            self.end_step()

    def __enter__(self) -> PyOpsMeter:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()


def _normalize_for_state_cbor(obj: Any, seen: set[int]) -> Any:
    if obj is None or isinstance(obj, (bool, int, str, bytes)):
        return obj
    if isinstance(obj, bytearray):
        return bytes(obj)
    if isinstance(obj, float):
        if math.isfinite(obj):
            return obj
        return ("nonfinite_f64", struct.pack(">d", obj))
    if isinstance(obj, _np.generic):
        return _normalize_for_state_cbor(obj.item(), seen)
    if isinstance(obj, MeteredArrayProxy):
        arr = _unwrap_proxy_data(obj)
        return ("ndarray", arr.dtype.str, list(arr.shape), arr.tobytes())
    if isinstance(obj, _np.ndarray):
        return ("ndarray", obj.dtype.str, list(obj.shape), obj.tobytes())
    torch_mod = _get_loaded_torch()
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):  # pragma: no cover
        t_cpu = obj.detach().cpu().contiguous()
        return ("tensor", str(t_cpu.dtype), list(t_cpu.shape), t_cpu.numpy().tobytes())

    obj_id = id(obj)
    if obj_id in seen:
        return ("cycle_ref", type(obj).__name__)
    seen.add(obj_id)
    try:
        if isinstance(obj, (list, tuple)):
            return [_normalize_for_state_cbor(item, seen) for item in obj]
        if isinstance(obj, (set, frozenset)):
            items = [_normalize_for_state_cbor(item, seen) for item in obj]
            items.sort(key=lambda x: canonical_cbor_dumps(x))
            return ("set", items)
        if isinstance(obj, dict):
            return {
                str(k): _normalize_for_state_cbor(v, seen)
                for k, v in obj.items()
            }
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {
                f.name: _normalize_for_state_cbor(getattr(obj, f.name), seen)
                for f in dataclasses.fields(obj)
            }
        try:
            obj_dict = getattr(obj, "__dict__", None)
        except PermissionError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            return {
                "__type__": type(obj).__name__,
                "__dict__": {
                    str(k): _normalize_for_state_cbor(v, seen)
                    for k, v in obj_dict.items()
                },
            }
        return repr(obj)
    finally:
        seen.discard(obj_id)


_MAX_IMMUTABLE_CACHE_ENTRIES = 1024


def _cbor_head_len(value: int) -> int:
    if value < 24:
        return 1
    if value < 256:
        return 2
    if value < 65536:
        return 3
    if value < 4294967296:
        return 5
    if value < 18446744073709551616:
        return 9
    raise ValueError(f"CBOR integer out of 64-bit range: {value}")


def _cbor_int_len(value: int) -> int:
    if value >= 0:
        return _cbor_head_len(value)
    return _cbor_head_len(-1 - value)


def _cbor_str_len(value: str) -> int:
    raw_len = len(value.encode("utf-8"))
    return _cbor_head_len(raw_len) + raw_len


_CBOR_NONFINITE_F64_LEN = 1 + _cbor_str_len("nonfinite_f64") + _cbor_head_len(8) + 8
_CBOR_SET_PREFIX_LEN = 1 + _cbor_str_len("set")
_CBOR_TYPE_KEY_LEN = _cbor_str_len("__type__")
_CBOR_DICT_KEY_LEN = _cbor_str_len("__dict__")
_CBOR_CYCLE_PREFIX_LEN = 1 + _cbor_str_len("cycle_ref")


def _is_readonly_ndarray(arr: _np.ndarray) -> bool:
    """Return True when arr is a non-object ndarray flagged read-only (safe for CBOR length caching)."""
    if type(arr) is not _np.ndarray or arr.flags.writeable or arr.dtype.hasobject:
        return False
    seen_bases: set[int] = set()
    base = arr.base
    while base is not None:
        base_id = id(base)
        if base_id in seen_bases:
            return False
        seen_bases.add(base_id)
        if isinstance(base, _np.ndarray):
            if type(base) is not _np.ndarray or base.dtype.hasobject:
                return False
            base = base.base
        elif type(base) is bytes:
            return True
        else:
            return False
    return True


def _walk_canonical_state_bytes(
    obj: Any,
    prev_cache: dict[int, tuple[Any, ...]],
    next_cache: dict[int, tuple[Any, ...]],
    seen: set[int],
    max_entries: int,
    stats: list[int],
    torch_mod: Any,
) -> int:
    """Module-level recursive CBOR length walker (avoids closure reference cycles under tracemalloc)."""
    if obj is None or isinstance(obj, bool):
        return 1
    if isinstance(obj, int):
        return _cbor_int_len(obj)
    if isinstance(obj, str):
        return _cbor_str_len(obj)
    if isinstance(obj, bytes):
        if type(obj) is bytes and max_entries > 0:
            obj_id = id(obj)
            entry = next_cache.get(obj_id)
            if entry is not None and entry[0] is obj and len(entry) == 2:
                stats[0] += 1
                return entry[1]
            entry = prev_cache.get(obj_id)
            if entry is not None and entry[0] is obj and len(entry) == 2:
                if len(next_cache) < max_entries:
                    next_cache[obj_id] = entry
                stats[0] += 1
                return entry[1]
            stats[1] += 1
            encoded_len = _cbor_head_len(len(obj)) + len(obj)
            if len(next_cache) < max_entries:
                next_cache[obj_id] = (obj, encoded_len)
            return encoded_len
        return _cbor_head_len(len(obj)) + len(obj)
    if isinstance(obj, bytearray):
        return _cbor_head_len(len(obj)) + len(obj)
    if isinstance(obj, float):
        if math.isfinite(obj):
            return 9
        return _CBOR_NONFINITE_F64_LEN
    if isinstance(obj, _np.generic):
        return _walk_canonical_state_bytes(
            obj.item(), prev_cache, next_cache, seen, max_entries, stats, torch_mod
        )
    if isinstance(obj, MeteredArrayProxy) or isinstance(obj, _np.ndarray):
        arr = _unwrap_proxy_data(obj) if isinstance(obj, MeteredArrayProxy) else obj
        if max_entries > 0 and _is_readonly_ndarray(arr):
            arr_id = id(arr)
            dtype_str = arr.dtype.str
            shape = arr.shape
            nbytes = arr.nbytes
            entry = next_cache.get(arr_id)
            if (
                entry is not None
                and entry[0] is arr
                and len(entry) == 5
                and entry[2] == dtype_str
                and entry[3] == shape
                and entry[4] == nbytes
            ):
                stats[0] += 1
                return entry[1]
            entry = prev_cache.get(arr_id)
            if (
                entry is not None
                and entry[0] is arr
                and len(entry) == 5
                and entry[2] == dtype_str
                and entry[3] == shape
                and entry[4] == nbytes
            ):
                if len(next_cache) < max_entries:
                    next_cache[arr_id] = entry
                stats[0] += 1
                return entry[1]
            stats[1] += 1
            encoded_len = len(
                canonical_cbor_dumps(("ndarray", dtype_str, list(shape), arr.tobytes()))
            )
            if len(next_cache) < max_entries:
                next_cache[arr_id] = (arr, encoded_len, dtype_str, shape, nbytes)
            return encoded_len
        return len(
            canonical_cbor_dumps(("ndarray", arr.dtype.str, list(arr.shape), arr.tobytes()))
        )
    if torch_mod is not None and isinstance(obj, torch_mod.Tensor):  # pragma: no cover
        t_cpu = obj.detach().cpu().contiguous()
        return len(
            canonical_cbor_dumps(
                ("tensor", str(t_cpu.dtype), list(t_cpu.shape), t_cpu.numpy().tobytes())
            )
        )

    obj_id = id(obj)
    if obj_id in seen:
        return _CBOR_CYCLE_PREFIX_LEN + _cbor_str_len(type(obj).__name__)
    seen.add(obj_id)
    try:
        if isinstance(obj, (list, tuple)):
            total = _cbor_head_len(len(obj))
            for item in obj:
                total += _walk_canonical_state_bytes(
                    item, prev_cache, next_cache, seen, max_entries, stats, torch_mod
                )
            return total
        if isinstance(obj, (set, frozenset)):
            total = _CBOR_SET_PREFIX_LEN + _cbor_head_len(len(obj))
            for item in obj:
                total += _walk_canonical_state_bytes(
                    item, prev_cache, next_cache, seen, max_entries, stats, torch_mod
                )
            return total
        if isinstance(obj, dict):
            dedup = {str(k): v for k, v in obj.items()}
            total = _cbor_head_len(len(dedup))
            for k_str, v in dedup.items():
                total += _cbor_str_len(k_str) + _walk_canonical_state_bytes(
                    v, prev_cache, next_cache, seen, max_entries, stats, torch_mod
                )
            return total
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            fields = dataclasses.fields(obj)
            total = _cbor_head_len(len(fields))
            for f in fields:
                total += _cbor_str_len(f.name) + _walk_canonical_state_bytes(
                    getattr(obj, f.name), prev_cache, next_cache, seen, max_entries, stats, torch_mod
                )
            return total
        try:
            obj_dict = getattr(obj, "__dict__", None)
        except PermissionError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            inner_dedup = {str(k): v for k, v in obj_dict.items()}
            inner_total = _cbor_head_len(len(inner_dedup))
            for k_str, v in inner_dedup.items():
                inner_total += _cbor_str_len(k_str) + _walk_canonical_state_bytes(
                    v, prev_cache, next_cache, seen, max_entries, stats, torch_mod
                )
            return (
                1
                + _CBOR_TYPE_KEY_LEN
                + _cbor_str_len(type(obj).__name__)
                + _CBOR_DICT_KEY_LEN
                + inner_total
            )
        return _cbor_str_len(repr(obj))
    finally:
        seen.discard(obj_id)


def _canonical_state_bytes_with_cache(
    state: Any,
    prev_cache: dict[int, tuple[Any, ...]],
    max_entries: int,
) -> tuple[int, dict[int, tuple[Any, ...]], int, int]:
    """Compute exact canonical CBOR byte length, reusing cached read-only leaf buffers.

    Cache entries store a strong reference to the immutable buffer object so CPython cannot
    reuse id() during a step or across adjacent steps. Only entries visited in the current
    walk are kept in next_cache, so dropped buffers are released immediately on end_window().
    """
    next_cache: dict[int, tuple[Any, ...]] = {}
    seen: set[int] = set()
    stats = [0, 0]
    torch_mod = _get_loaded_torch()
    total = _walk_canonical_state_bytes(
        state, prev_cache, next_cache, seen, max_entries, stats, torch_mod
    )
    return total, next_cache, stats[0], stats[1]


def canonical_serialized_state_bytes(state: Any) -> int:
    """Deterministic byte length of canonically CBOR-serialized agent state."""
    normalized = _normalize_for_state_cbor(state, set())
    return len(canonical_cbor_dumps(normalized))


def _walk_untracked_tensor_bytes(obj: Any, torch_mod: Any, seen: set[int]) -> int:
    """Module-level recursive tensor-size walker (avoids closure reference cycles under tracemalloc)."""
    obj_id = id(obj)
    if obj_id in seen:
        return 0
    seen.add(obj_id)
    if isinstance(obj, torch_mod.Tensor):
        return int(obj.element_size() * obj.nelement())
    if isinstance(obj, MeteredArrayProxy):
        return 0
    total = 0
    if isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            total += _walk_untracked_tensor_bytes(item, torch_mod, seen)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            total += _walk_untracked_tensor_bytes(k, torch_mod, seen)
            total += _walk_untracked_tensor_bytes(v, torch_mod, seen)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            total += _walk_untracked_tensor_bytes(getattr(obj, f.name), torch_mod, seen)
    else:
        try:
            obj_dict = getattr(obj, "__dict__", None)
        except PermissionError:
            obj_dict = None
        if isinstance(obj_dict, dict):
            for v in obj_dict.values():
                total += _walk_untracked_tensor_bytes(v, torch_mod, seen)
    return total


def untracked_tensor_bytes(state: Any) -> int:
    """Return byte size of external C++ tensor buffers not tracked by Python tracemalloc.

    NumPy 2.x arrays allocate through Python's PyDataMem/tracemalloc allocator and are
    intentionally excluded here so PeakStateMeter never double-counts NumPy buffers (R5).
    """
    torch_mod = _get_loaded_torch()
    if torch_mod is None:
        return 0
    return _walk_untracked_tensor_bytes(state, torch_mod, set())


class PeakStateMeter:
    """Deterministic peak state bit meter resetting tracemalloc strictly around init/step (R5).

    Formula:
        peak_state_bits = 8 * max(
            canonical_serialized_state_bytes(state),
            step_tracemalloc_peak_bytes + untracked_tensor_bytes(state),
        )
    """

    def __init__(self, max_cache_entries: int = _MAX_IMMUTABLE_CACHE_ENTRIES) -> None:
        self._we_started_tracemalloc: bool = False
        self._baseline_bytes: int = 0
        self.peak_state_bits: int = 0
        self.last_step_state_bits: int = 0
        self._immutable_cache: dict[int, tuple[Any, ...]] = {}
        self._max_cache_entries: int = max(0, int(max_cache_entries))
        self._cache_hits: int = 0
        self._cache_misses: int = 0

    def start(self) -> None:
        if not tracemalloc.is_tracing():
            tracemalloc.start()
            self._we_started_tracemalloc = True
            self._baseline_bytes = 0
        else:
            self._we_started_tracemalloc = False
            self._baseline_bytes = tracemalloc.get_traced_memory()[0]
        self.peak_state_bits = 0
        self.last_step_state_bits = 0
        self._immutable_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def stop(self) -> None:
        self._immutable_cache.clear()
        if self._we_started_tracemalloc and tracemalloc.is_tracing():
            tracemalloc.stop()
        self._we_started_tracemalloc = False

    def _measure_serialized_bytes(self, state: Any) -> int:
        serialized_bytes, next_cache, hits, misses = _canonical_state_bytes_with_cache(
            state,
            self._immutable_cache,
            self._max_cache_entries,
        )
        self._immutable_cache = next_cache
        self._cache_hits += hits
        self._cache_misses += misses
        return serialized_bytes

    def begin_window(self) -> None:
        """Call strictly before agent init() or step(), outside IPC."""
        if not tracemalloc.is_tracing():
            self.start()
        tracemalloc.reset_peak()

    def end_window(self, state: Any) -> int:
        """Call strictly after agent init() or step(), prior to IPC serialization."""
        _, peak_bytes = tracemalloc.get_traced_memory()
        step_tracemalloc_peak = max(0, int(peak_bytes) - self._baseline_bytes)
        serialized_bytes = self._measure_serialized_bytes(state)
        untracked_bytes = untracked_tensor_bytes(state)
        step_bits = 8 * max(serialized_bytes, step_tracemalloc_peak + untracked_bytes)
        self.last_step_state_bits = step_bits
        if step_bits > self.peak_state_bits:
            self.peak_state_bits = step_bits
        return step_bits

    def __enter__(self) -> PeakStateMeter:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.stop()
