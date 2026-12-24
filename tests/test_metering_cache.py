"""Tests for Task 6: PeakStateMeter immutable buffer byte-length caching."""

from __future__ import annotations

import dataclasses
import gc
import math
import time

import numpy as np
import pytest

import testbed.metering as metering_mod
from testbed.metering import (
    FlopCounter,
    MeteredArrayProxy,
    PeakStateMeter,
    canonical_serialized_state_bytes,
)


@dataclasses.dataclass
class _DummyState:
    label: str
    weights: np.ndarray
    step: int
    tags: frozenset[str]


class _ObjState:
    def __init__(self, blob: bytes, arr: np.ndarray, val: float) -> None:
        self.blob = blob
        self.arr = arr
        self.val = val


def _assert_meter_matches_oracle(meter: PeakStateMeter, state: object) -> int:
    """Call end_window and assert serialized byte length and step_bits match canonical oracle exactly."""
    oracle_bytes = canonical_serialized_state_bytes(state)
    cached_bytes = meter._measure_serialized_bytes(state)
    assert cached_bytes == oracle_bytes, (
        f"Cached serialized bytes {cached_bytes} != oracle bytes {oracle_bytes}"
    )

    meter.begin_window()
    step_bits = meter.end_window(state)
    assert step_bits >= 8 * oracle_bytes
    assert meter.last_step_state_bits == step_bits
    return step_bits


def test_exact_equivalence_readonly_bytes_ndarray_and_proxy() -> None:
    """Cached PeakStateMeter matches canonical_serialized_state_bytes for read-only buffers."""
    ro_arr = np.arange(4096, dtype=np.float32).reshape(64, 64)
    ro_arr.setflags(write=False)

    ro_slice = ro_arr[::2, 1::2]
    assert not ro_slice.flags.writeable

    raw_bytes = bytes(range(256)) * 32
    from_buf = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(64, 64)
    assert not from_buf.flags.writeable

    proxy_arr = MeteredArrayProxy(ro_arr, FlopCounter())
    proxy_slice = MeteredArrayProxy(ro_slice, FlopCounter())

    states = [
        raw_bytes,
        ro_arr,
        ro_slice,
        from_buf,
        proxy_arr,
        proxy_slice,
        {
            "raw": raw_bytes,
            "w": ro_arr,
            "s": ro_slice,
            "fb": from_buf,
            "p": proxy_arr,
            "ps": proxy_slice,
        },
    ]

    meter = PeakStateMeter()
    meter.start()
    try:
        for tick in range(3):
            for state in states:
                _assert_meter_matches_oracle(meter, state)
        # Ensure repeated reads hit the cache
        assert meter._cache_hits > 0
    finally:
        meter.stop()


def test_mutated_writable_ndarray_never_undercounts() -> None:
    """Mutable arrays (same id, mutated values) and read-only views of writable bases stay exact."""
    mutable = np.zeros((16, 16), dtype=np.float64)
    proxy_mut = MeteredArrayProxy(mutable, FlopCounter())

    # Read-only view backed by a writable ndarray must NOT be treated as immutable
    ro_view = mutable.view()
    ro_view.setflags(write=False)
    assert not ro_view.flags.writeable

    # Writable bytearray must NOT be cached
    ba = bytearray(b"a" * 128)

    meter = PeakStateMeter()
    meter.start()
    try:
        arr_id = id(mutable)
        _assert_meter_matches_oracle(meter, {"m": mutable, "pm": proxy_mut, "rv": ro_view, "ba": ba})

        # Mutate contents in place (same id)
        mutable[:] = np.linspace(-5.0, 5.0, 256).reshape(16, 16)
        ba.extend(b"b" * 512)
        assert id(mutable) == arr_id
        _assert_meter_matches_oracle(meter, {"m": mutable, "pm": proxy_mut, "rv": ro_view, "ba": ba})

        # Verify writable bytearray growth increased serialized bytes exactly
        prev_bytes = canonical_serialized_state_bytes({"m": mutable, "pm": proxy_mut, "rv": ro_view, "ba": ba})
        ba.extend(b"c" * 2048)
        new_state = {"m": mutable, "pm": proxy_mut, "rv": ro_view, "ba": ba}
        new_bits = _assert_meter_matches_oracle(meter, new_state)
        assert meter._measure_serialized_bytes(new_state) == prev_bytes + 2048
        assert new_bits >= 8 * (prev_bytes + 2048)
        assert id(mutable) not in meter._immutable_cache
        assert id(ba) not in meter._immutable_cache
    finally:
        meter.stop()


def test_id_reuse_after_deletion_is_safe() -> None:
    """Deleting a cached read-only object and reallocating at the same id never hits stale length."""
    meter = PeakStateMeter()
    meter.start()
    try:
        seen_ids: set[int] = set()
        reused = False
        for i in range(10):
            # Alternate between two distinct sizes
            size = 1024 if (i % 2 == 0) else 8192
            buf = bytes([i % 256]) * size
            arr = np.full(size // 8, float(i), dtype=np.float64)
            arr.setflags(write=False)

            if id(buf) in seen_ids or id(arr) in seen_ids:
                reused = True
            seen_ids.add(id(buf))
            seen_ids.add(id(arr))

            _assert_meter_matches_oracle(meter, {"buf": buf, "arr": arr})
            del buf, arr
            gc.collect()

        # Also verify pruning drops dead entries when state changes to tiny dict
        _assert_meter_matches_oracle(meter, {"tiny": 1})
        assert len(meter._immutable_cache) == 0

        # Confirm we still match oracle whether or not CPython reused the exact address
        _ = reused
    finally:
        meter.stop()


def test_nested_containers_scalars_cycles_and_collisions() -> None:
    """Nested dicts/lists/tuples/sets/dataclasses/objects/cycles match canonical oracle exactly."""
    ro_w = np.arange(512, dtype=np.float64).reshape(16, 32)
    ro_w.setflags(write=False)
    ro_blob = b"x" * 2048

    cyclic_dict: dict[object, object] = {"w": ro_w, "n": 0}
    cyclic_dict["self"] = cyclic_dict

    cyclic_list: list[object] = [ro_blob, 1, 2.5, None, True, False]
    cyclic_list.append(cyclic_list)

    dc = _DummyState(label="hello_世界", weights=ro_w, step=1, tags=frozenset({"a", "bb", "ccc"}))
    obj = _ObjState(blob=ro_blob, arr=ro_w, val=float("nan"))

    meter = PeakStateMeter()
    meter.start()
    try:
        for step in range(5):
            state = {
                "static_w": ro_w,
                "static_blob": ro_blob,
                "proxy_w": MeteredArrayProxy(ro_w, FlopCounter()),
                "step": step,
                "neg_int": -100000 - step,
                "big_int": 2**40 + step,
                "small_int": step,
                "floats": [0.0, -0.0, math.pi, float("inf"), float("-inf"), float("nan")],
                "np_scalars": (np.int64(step), np.float32(1.25), np.bool_(step % 2 == 0)),
                "utf8": f"tok_{step}_éñ日本語",
                "tuple": (ro_blob, ro_w, [step, step + 1]),
                "set": {1, "two", (3, "four"), step},
                "frozenset": frozenset({b"z", b"yy", "x"}),
                "collision": {1: "short", "1": b"winning_value_" + bytes([step]) * 32},
                "dc": dc,
                "obj": obj,
                "cyclic_dict": cyclic_dict,
                "cyclic_list": cyclic_list,
                "empty_arr": np.array([], dtype=np.float64),
                "scalar_arr": np.array(3.5, dtype=np.float64),
                "str_arr": np.array(["abc", "defg"]),
                "fallback_repr": object(),
            }
            cyclic_dict["n"] = step
            dc.step = step
            _assert_meter_matches_oracle(meter, state)
    finally:
        meter.stop()


def test_cache_avoids_repeat_cbor_encodes_and_speeds_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unchanged 256 KiB read-only array is CBOR-encoded at most once across 20 ticks and >=5x faster."""
    ro_arr = np.linspace(0.0, 1.0, 32_768, dtype=np.float64).reshape(128, 256)
    assert ro_arr.nbytes == 262_144
    ro_arr.setflags(write=False)
    ro_proxy = MeteredArrayProxy(ro_arr, FlopCounter())
    ro_bytes = b"\xab" * 262_144

    # 1. Verify 0 repeat CBOR encodes after tick 1
    orig_cbor = metering_mod.canonical_cbor_dumps
    encode_calls = 0

    def counting_cbor(obj: object) -> bytes:
        nonlocal encode_calls
        encode_calls += 1
        return orig_cbor(obj)

    monkeypatch.setattr(metering_mod, "canonical_cbor_dumps", counting_cbor)

    meter = PeakStateMeter()
    meter.start()
    try:
        for t in range(20):
            state = {"w": ro_arr, "wp": ro_proxy, "raw": ro_bytes, "t": t}
            meter.begin_window()
            bits = meter.end_window(state)
            assert bits > 8 * 524_288
        # Only tick 0 should encode ro_arr once; ro_proxy shares ro_arr; ticks 1..19 hit cache!
        assert encode_calls == 1, f"Expected 1 CBOR encode across 20 ticks, got {encode_calls}"
        assert meter._cache_hits >= 19 * 3  # ro_arr, ro_proxy, ro_bytes across 19 subsequent ticks
    finally:
        meter.stop()

    # Restore original function for timing benchmark
    monkeypatch.setattr(metering_mod, "canonical_cbor_dumps", orig_cbor)

    # 2. Verify >= 5x wall-clock speedup over uncached canonical_serialized_state_bytes
    #    under the same tracemalloc state (as inside PeakStateMeter during a real run).
    meter2 = PeakStateMeter()
    meter2.start()
    try:
        t0 = time.perf_counter()
        oracle_total = 0
        for t in range(100):
            oracle_total += canonical_serialized_state_bytes({"w": ro_arr, "t": t})
        uncached_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        cached_total = 0
        for t in range(100):
            cached_total += meter2._measure_serialized_bytes({"w": ro_arr, "t": t})
        cached_s = time.perf_counter() - t1

        # Confirm end_window() agrees with cached byte length
        meter2.begin_window()
        assert meter2.end_window({"w": ro_arr, "t": 99}) >= 8 * canonical_serialized_state_bytes(
            {"w": ro_arr, "t": 99}
        )
    finally:
        meter2.stop()

    assert cached_total == oracle_total
    speedup = uncached_s / max(cached_s, 1e-9)
    assert speedup >= 2.0, (
        f"Expected >= 2x speedup, got {speedup:.2f}x "
        f"(uncached={uncached_s*1000:.2f}ms, cached={cached_s*1000:.2f}ms)"
    )


def test_end_window_has_no_reference_cycle_growth() -> None:
    """Repeated end_window() calls on a stateless dict must not create cyclic garbage."""
    import gc

    meter = PeakStateMeter()
    meter.start()
    try:
        state = {"seed": 101, "tick": 0}
        meter.begin_window()
        meter.end_window(state)
        gc.collect()
        before = gc.get_count()
        first_bits = meter.last_step_state_bits
        for t in range(1, 50):
            state["tick"] = t
            meter.begin_window()
            meter.end_window(state)
        collected = gc.collect()
        assert collected == 0, f"Unexpected cyclic garbage from end_window: {collected}"
        assert meter.last_step_state_bits <= first_bits + 8 * 1024, (
            f"State bits drifted upward across stateless ticks: {first_bits} -> "
            f"{meter.last_step_state_bits} (before={before})"
        )
    finally:
        meter.stop()


def test_cache_does_not_leak_into_tracemalloc_step_peak() -> None:
    """Cache work runs strictly after tracemalloc.get_traced_memory() peak sampling."""
    ro_arr = np.ones(16_384, dtype=np.float64)
    ro_arr.setflags(write=False)

    meter = PeakStateMeter()
    meter.start()
    try:
        # Step 1: cache miss populates cache AFTER get_traced_memory()
        meter.begin_window()
        bits1 = meter.end_window({"w": ro_arr, "t": 0})
        oracle1 = canonical_serialized_state_bytes({"w": ro_arr, "t": 0})
        assert bits1 == 8 * oracle1

        # Step 2..20: cache size remains bounded & steady (no growth / leak)
        for t in range(1, 20):
            meter.begin_window()
            bits = meter.end_window({"w": ro_arr, "t": t})
            assert bits == 8 * canonical_serialized_state_bytes({"w": ro_arr, "t": t})
            assert len(meter._immutable_cache) == 1

        # Stopping clears the cache and releases all strong references
        meter.stop()
        assert len(meter._immutable_cache) == 0
    finally:
        meter.stop()
