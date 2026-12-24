"""Tests for Task 2: read-only struct facade, safe np.frombuffer, and NumPy 2.x exports."""

from __future__ import annotations

import struct as _host_struct
import textwrap

import numpy as np
import pytest

from testbed.metering import FlopCounter, MeteredArrayProxy
from testbed.sandbox import (
    ASTImportGuard,
    SandboxViolationError,
    SandboxedAgentRunner,
    build_sanitized_numpy_facade,
)
from testbed.types import AgentManifest, ChannelSpec, S0Archive, StepBudget


def _pack_agent(
    source: str,
    extra_files: dict[str, bytes] | None = None,
) -> tuple[S0Archive, AgentManifest]:
    files: dict[str, bytes] = {"agent.py": textwrap.dedent(source).encode("utf-8")}
    if extra_files:
        files.update(extra_files)
    archive = S0Archive.pack(files)
    manifest = AgentManifest(
        agent_id="codec_test_agent",
        s0_sha256=archive.sha256,
        train_bits=0,
        train_flops=0,
        provenance="verified_in_repo",
    )
    return archive, manifest


def _default_spec() -> ChannelSpec:
    return ChannelSpec(
        world_class="C",
        obs_dim=2,
        act_dim=1,
        obs_alphabet_size=None,
        act_alphabet_size=4,
        precision_bits=16,
        masked_viability=True,
    )


def _default_budget(**overrides: int) -> StepBudget:
    defaults = {
        "max_array_flops": 1_000_000,
        "max_py_ops": 500_000,
        "max_state_bits": 64 * 1024 * 1024 * 8,
        "ticks_remaining": 5,
    }
    defaults.update(overrides)
    return StepBudget(**defaults)


def test_struct_readonly_facade_decodes_weights_bin_in_sandbox() -> None:
    """Verify struct.unpack/unpack_from/iter_unpack/calcsize/error decode weights.bin in worker."""
    header = _host_struct.pack("<II", 2, 3)  # rows=2, cols=3
    floats = [1.5, -2.0, 3.25, 0.5, 4.0, -0.75]
    body = _host_struct.pack("<6f", *floats)
    weights_bin = header + body

    src = """
    import struct
    from struct import unpack, unpack_from, iter_unpack, calcsize, error

    def init(s0, channel_spec):
        buf = s0["weights.bin"]
        hdr_size = struct.calcsize("<II")
        assert hdr_size == calcsize("<II") == 8
        rows, cols = struct.unpack("<II", buf[:hdr_size])
        assert (rows, cols) == (2, 3)
        first = unpack_from("<2f", buf, hdr_size)
        assert abs(first[0] - 1.5) < 1e-6
        assert abs(first[1] - (-2.0)) < 1e-6
        vals = [row[0] for row in struct.iter_unpack("<f", buf[hdr_size:])]
        assert len(vals) == rows * cols
        vals2 = [row[0] for row in iter_unpack("<f", buf[hdr_size:])]
        assert vals == vals2
        # Verify struct.error is raised and catchable for malformed buffers
        caught = False
        try:
            unpack("<II", b"\\x00\\x01")
        except struct.error:
            caught = True
        assert caught
        caught2 = False
        try:
            struct.unpack_from("<I", b"\\x00", 0)
        except error:
            caught2 = True
        assert caught2
        return {"sum_w": sum(vals), "count": len(vals)}

    def step(state, o_t, v_t, r_t):
        # 1.5 - 2.0 + 3.25 + 0.5 + 4.0 - 0.75 = 6.5
        assert abs(state["sum_w"] - 6.5) < 1e-5
        assert state["count"] == 6
        return 1, state
    """
    archive, manifest = _pack_agent(src, extra_files={"weights.bin": weights_bin})
    with SandboxedAgentRunner(archive, manifest, _default_spec(), step_timeout_s=5.0) as runner:
        init_res = runner.init()
        assert init_res.ok is True, init_res.error
        step_res = runner.step(obs=(0.0, 0.0), viability=(1.0,), budget=_default_budget())
        assert step_res.ok is True, step_res.error
        assert step_res.action == 1


def test_frombuffer_safe_copy_no_aliasing_and_rejects_unsafe_inputs() -> None:
    """Verify np.frombuffer copies float32/float16 safely into MeteredArrayProxy with no aliasing."""
    f32_bytes = np.array([1.25, -2.5, 3.0, 0.75], dtype=np.float32).tobytes()
    f16_bytes = np.array([0.5, -1.5, 2.0, 4.0], dtype=np.float16).tobytes()

    # Host-side facade unit checks
    counter = FlopCounter()
    facade = build_sanitized_numpy_facade(counter)

    arr32 = facade.frombuffer(f32_bytes, dtype=facade.float32)
    assert isinstance(arr32, MeteredArrayProxy)
    assert arr32.dtype == np.float32
    assert arr32.tolist() == pytest.approx([1.25, -2.5, 3.0, 0.75])

    arr16 = facade.frombuffer(f16_bytes, dtype=facade.float16, count=2, offset=2)
    assert isinstance(arr16, MeteredArrayProxy)
    assert arr16.dtype == np.float16
    assert arr16.tolist() == pytest.approx([-1.5, 2.0])

    # Mutating returned proxy must NOT mutate input bytearray/memoryview, and vice versa
    ba = bytearray(f32_bytes)
    mv = memoryview(ba)
    arr_ba = facade.frombuffer(ba, dtype=facade.float32)
    arr_mv = facade.frombuffer(mv, dtype=facade.float32)
    ba_before = bytes(ba)
    arr_ba[0] = 999.0
    arr_mv[1] = -999.0
    assert bytes(ba) == ba_before
    # Mutating source buffer after frombuffer must NOT change already-copied proxy
    ba[0:4] = _host_struct.pack("<f", 42.0)
    assert float(arr_ba[0]) == pytest.approx(999.0)
    assert float(arr_mv[0]) == pytest.approx(1.25)

    # Reject non-bytes-like inputs
    for bad_buf in (123, "abcd", [1.0, 2.0], arr32):
        with pytest.raises(TypeError):
            facade.frombuffer(bad_buf, dtype=facade.float32)

    # Reject unsafe dtypes (object, unicode, bytes, void/structured)
    for bad_dtype in (object, "O", "U2", "S4", "V4", [("a", "O")]):
        with pytest.raises((ValueError, TypeError)):
            facade.frombuffer(b"\x00" * 16, dtype=bad_dtype)

    # Inside real SandboxedAgentRunner
    src = """
    import numpy as np
    from numpy import frombuffer

    def init(s0, channel_spec):
        w32 = np.frombuffer(s0["w32.bin"], dtype=np.float32)
        w16 = frombuffer(s0["w16.bin"], dtype=np.float16)
        ba = bytearray(s0["w32.bin"])
        w_ba = np.frombuffer(ba, dtype=np.float32)
        w_mv = np.frombuffer(memoryview(ba), dtype=np.float32)
        orig = bytes(ba)
        w_ba[0] = 123.0
        w_mv[1] = -456.0
        assert bytes(ba) == orig
        assert abs(float(w32[0]) - 1.25) < 1e-6
        assert abs(float(w16[2]) - 2.0) < 1e-3
        # Unsafe dtype must be rejected inside sandbox
        rejected_dtype = False
        try:
            np.frombuffer(ba, dtype="O")
        except (ValueError, TypeError):
            rejected_dtype = True
        assert rejected_dtype
        # Non-bytes-like must be rejected inside sandbox
        rejected_buf = False
        try:
            np.frombuffer([1.0, 2.0], dtype=np.float32)
        except TypeError:
            rejected_buf = True
        assert rejected_buf
        # Raw unwrap attributes remain inaccessible
        blocked_raw = False
        try:
            _ = getattr(w32, "_" + "data")
        except PermissionError:
            blocked_raw = True
        assert blocked_raw
        return {"w32": w32, "w16": w16}

    def step(state, o_t, v_t, r_t):
        total = float(np.sum(state["w32"]) + np.sum(state["w16"]))
        # (1.25 - 2.5 + 3.0 + 0.75) + (0.5 - 1.5 + 2.0 + 4.0) = 2.5 + 5.0 = 7.5
        assert abs(total - 7.5) < 1e-3
        return 2, state
    """
    archive, manifest = _pack_agent(
        src,
        extra_files={"w32.bin": f32_bytes, "w16.bin": f16_bytes},
    )
    with SandboxedAgentRunner(archive, manifest, _default_spec(), step_timeout_s=5.0) as runner:
        init_res = runner.init()
        assert init_res.ok is True, init_res.error
        step_res = runner.step(obs=(0.0, 0.0), viability=(1.0,), budget=_default_budget())
        assert step_res.ok is True, step_res.error
        assert step_res.action == 2
        assert step_res.step_array_flops > 0


def test_all_new_numpy_exports_execute_in_sandbox() -> None:
    """Every newly sanctioned NumPy export executes inside SandboxedAgentRunner with no errors."""
    src = """
    import numpy as np
    from numpy import (
        argpartition,
        median,
        isnan,
        isfinite,
        isinf,
        nan_to_num,
        equal,
        not_equal,
        less,
        greater,
        less_equal,
        greater_equal,
        remainder,
        negative,
        positive,
        logical_and,
        logical_or,
        logical_not,
        sinh,
        cosh,
        arctan2,
        einsum_path,
        frombuffer,
    )

    def init(s0, channel_spec):
        return {"ok": True}

    def step(state, o_t, v_t, r_t):
        a = np.array([3.0, 1.0, 4.0, 1.5, 2.0], dtype=np.float64)
        idx = argpartition(a, 2)
        assert float(a[int(idx[2])]) == 2.0
        idx_ns = np.argpartition(np.array([[3.0, 1.0, 2.0]]), 1, axis=1)
        assert int(idx_ns[0, 1]) == 2

        med = float(median(a))
        assert abs(med - 2.0) < 1e-9
        med2 = np.median(np.array([[1.0, 3.0], [5.0, 7.0]]), axis=1)
        assert abs(float(med2[0]) - 2.0) < 1e-9 and abs(float(med2[1]) - 6.0) < 1e-9

        special = np.array([np.nan, np.inf, -np.inf, 2.5], dtype=np.float64)
        assert bool(np.all(equal(isnan(special), np.array([True, False, False, False]))))
        assert bool(np.all(equal(isinf(special), np.array([False, True, True, False]))))
        assert bool(np.all(equal(isfinite(special), np.array([False, False, False, True]))))

        clean = nan_to_num(special, nan=0.0, posinf=10.0, neginf=-10.0)
        assert bool(np.allclose(clean, np.array([0.0, 10.0, -10.0, 2.5])))
        mut = np.array([np.nan, 1.0])
        mut2 = np.nan_to_num(mut, copy=False, nan=-1.0)
        assert abs(float(mut2[0]) - (-1.0)) < 1e-9
        assert abs(float(mut[0]) - (-1.0)) < 1e-9

        x = np.array([1.0, 2.0, 3.0])
        y = np.array([2.0, 2.0, 1.0])
        assert bool(np.all(equal(equal(x, y), np.array([False, True, False]))))
        assert bool(np.all(equal(not_equal(x, y), np.array([True, False, True]))))
        assert bool(np.all(equal(less(x, y), np.array([True, False, False]))))
        assert bool(np.all(equal(greater(x, y), np.array([False, False, True]))))
        assert bool(np.all(equal(less_equal(x, y), np.array([True, True, False]))))
        assert bool(np.all(equal(greater_equal(x, y), np.array([False, True, True]))))

        rem = remainder(np.array([5.0, 7.0, 8.0]), np.array([3.0, 4.0, 4.0]))
        assert bool(np.allclose(rem, np.array([2.0, 3.0, 0.0])))

        assert bool(np.allclose(negative(np.array([1.0, -2.0])), np.array([-1.0, 2.0])))
        assert bool(np.allclose(positive(np.array([1.0, -2.0])), np.array([1.0, -2.0])))

        p = np.array([True, False, True])
        q = np.array([True, True, False])
        assert bool(np.all(equal(logical_and(p, q), np.array([True, False, False]))))
        assert bool(np.all(equal(logical_or(p, q), np.array([True, True, True]))))
        assert bool(np.all(equal(logical_not(p), np.array([False, True, False]))))

        z = np.array([0.0, 1.0])
        assert abs(float(sinh(z)[0]) - 0.0) < 1e-9
        assert abs(float(cosh(z)[0]) - 1.0) < 1e-9
        assert bool(np.allclose(cosh(z) ** 2 - sinh(z) ** 2, np.ones(2)))

        ang = arctan2(np.array([1.0, 0.0]), np.array([1.0, 1.0]))
        assert abs(float(ang[0]) - (np.pi / 4.0)) < 1e-9
        assert abs(float(ang[1]) - 0.0) < 1e-9

        m1 = np.ones((2, 3))
        m2 = np.ones((3, 4))
        path, info = einsum_path("ij,jk->ik", m1, m2, optimize="greedy")
        assert len(path) >= 1 and isinstance(str(info), str)
        path2, _ = np.einsum_path("ij,jk->ik", m1, m2, optimize=False)
        assert len(path2) >= 1

        raw = np.array([1.0, 2.0], dtype=np.float32).tolist()
        assert raw == [1.0, 2.0]
        assert frombuffer(b"\\x00\\x00\\x80?", dtype=np.float32).tolist() == [1.0]

        return 3, state
    """
    archive, manifest = _pack_agent(src)
    with SandboxedAgentRunner(archive, manifest, _default_spec(), step_timeout_s=5.0) as runner:
        init_res = runner.init()
        assert init_res.ok is True, init_res.error
        step_res = runner.step(obs=(0.0, 0.0), viability=(1.0,), budget=_default_budget())
        assert step_res.ok is True, step_res.error
        assert step_res.action == 3
        assert step_res.step_array_flops > 0


def test_new_facade_functions_meter_flops() -> None:
    """argpartition and nan_to_num charge FLOPs on FlopCounter."""
    counter = FlopCounter()
    facade = build_sanitized_numpy_facade(counter)
    arr = facade.array([3.0, 1.0, 4.0, np.nan, 2.0])
    assert counter.total_flops == 0
    idx = facade.argpartition(arr, 2)
    assert isinstance(idx, MeteredArrayProxy)
    assert counter.total_flops > 0
    before = counter.total_flops
    cleaned = facade.nan_to_num(arr, nan=0.0)
    assert isinstance(cleaned, MeteredArrayProxy)
    assert counter.total_flops == before + 5


def test_negative_security_probes_static_and_runtime() -> None:
    """struct.pack/Struct/pack_into, np.load, open, pickle, torch.autograd, linalg.solve stay blocked."""
    guard = ASTImportGuard()
    static_blocked = [
        "import struct\nstruct.pack('<f', 1.0)\n",
        "import struct as s\ns.pack('<f', 1.0)\n",
        "import struct\nstruct.pack_into('<f', bytearray(4), 0, 1.0)\n",
        "import struct as s\ns.pack_into('<f', bytearray(4), 0, 1.0)\n",
        "import struct\nstruct.Struct('<f')\n",
        "import struct as s\ns.Struct('<f')\n",
        "from struct import pack\n",
        "from struct import pack_into\n",
        "from struct import Struct\n",
        "from struct import *\n",
        "import numpy as np\nnp.load('weights.npy')\n",
        "from numpy import load\n",
        "open('secret.txt', 'rb')\n",
        "import pickle\n",
        "import torch.autograd\n",
        "import numpy as np\nnp.linalg.solve(1, 2)\n",
        "from numpy import linalg\n",
    ]
    for snippet in static_blocked:
        with pytest.raises(SandboxViolationError, match="."):
            guard.validate_source(snippet, filename="<S0:evil.py>")

    runtime_attacks = [
        (
            "struct_pack",
            "import struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): struct.pack('<f', 1.0); return 0, st\n",
        ),
        (
            "struct_Struct",
            "import struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): struct.Struct('<f'); return 0, st\n",
        ),
        (
            "struct_pack_into",
            "import struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): struct.pack_into('<f', bytearray(4), 0, 1.0); return 0, st\n",
        ),
        (
            "from_struct_pack",
            "from struct import pack\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n",
        ),
        (
            "from_struct_Struct",
            "from struct import Struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n",
        ),
        (
            "from_struct_pack_into",
            "from struct import pack_into\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n",
        ),
        (
            "struct_getattr_pack",
            "import struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): getattr(struct, 'pack'); return 0, st\n",
        ),
        (
            "struct_unpack_globals",
            "import struct\ndef init(s0, c): return {}\ndef step(st, o, v, r): getattr(struct.unpack, '__' + 'globals__'); return 0, st\n",
        ),
        (
            "np_load",
            "import numpy as np\ndef init(s0, c): return {}\ndef step(st, o, v, r): np.load('w.npy'); return 0, st\n",
        ),
        (
            "np_frombuffer_globals",
            "import numpy as np\ndef init(s0, c): return {}\ndef step(st, o, v, r): getattr(np.frombuffer, '__' + 'globals__'); return 0, st\n",
        ),
        (
            "open_file",
            "def init(s0, c): return {}\ndef step(st, o, v, r): open('x.txt', 'rb'); return 0, st\n",
        ),
        (
            "pickle_import",
            "import pickle\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n",
        ),
        (
            "torch_autograd",
            "import torch.autograd\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n",
        ),
        (
            "np_linalg_solve",
            "import numpy as np\ndef init(s0, c): return {}\ndef step(st, o, v, r): np.linalg.solve(np.eye(2), np.ones(2)); return 0, st\n",
        ),
    ]
    spec = _default_spec()
    budget = _default_budget()
    for name, src in runtime_attacks:
        archive, manifest = _pack_agent(src)
        with SandboxedAgentRunner(
            archive=archive,
            manifest=manifest,
            channel_spec=spec,
            step_timeout_s=5.0,
            skip_ast_check=True,
        ) as runner:
            init_res = runner.init()
            if init_res.ok:
                step_res = runner.step(obs=(0.0, 0.0), viability=(1.0,), budget=budget)
                assert step_res.ok is False, f"Runtime sandbox failed to block {name}"
            else:
                assert init_res.ok is False
