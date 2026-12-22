"""Tests for Task 8: ResourceLedger, PriorVerifier, Metering, and Windows Sandbox."""

from __future__ import annotations

import json
import math
import textwrap

import numpy as np
import pytest

from testbed.cbor import compressed_bit_length
from testbed.channel import ChannelProtocol
from testbed.ledger import (
    ExperienceCounter,
    ParetoFrontier,
    PriorVerificationError,
    PriorVerifier,
    ResourceLedger,
    SecondaryParetoPoint,
    compare_censored_medians,
    compute_d_b,
    compute_g_ood_ret,
    compute_g_via,
)
from testbed.metering import (
    FlopCounter,
    MeteredArrayProxy,
    MeteredTorchDispatchMode,
    PeakStateMeter,
    PyOpsMeter,
)
from testbed.rng import SeedStream
from testbed.sandbox import (
    ASTImportGuard,
    SandboxViolationError,
    SandboxedAgentRunner,
    build_sanitized_numpy_facade,
)
from testbed.types import (
    AgentManifest,
    ChannelSpec,
    ParetoPoint,
    RunRecord,
    S0Archive,
    StepBudget,
    SynchronousTickMetadata,
    ViabilitySpec,
)


def _pack_agent(source: str, extra_files: dict[str, bytes] | None = None) -> tuple[S0Archive, AgentManifest]:
    files: dict[str, bytes] = {"agent.py": textwrap.dedent(source).encode("utf-8")}
    if extra_files:
        files.update(extra_files)
    archive = S0Archive.pack(files)
    manifest = AgentManifest(
        agent_id="test_agent",
        s0_sha256=archive.sha256,
        train_bits=0,
        train_flops=0,
        provenance="verified_in_repo",
    )
    return archive, manifest


def test_prior_hash_import_guard_dual_experience_and_watchdogs() -> None:
    """Comprehensive Task 8 verification covering ledger, metering, guards, and Windows watchdogs."""
    # --- 1. PriorVerifier (AR-5 & R9) ---
    good_src = """
    import math
    import numpy as np
    import helper

    def init(s0, channel_spec):
        rng = np.random.default_rng(0)
        weights = rng.standard_normal((4, 4))
        return {"w": weights, "step": 0, "scale": helper.SCALE}

    def step(state, o_t, v_t, r_t):
        x = np.asarray([float(v) for v in o_t[:4]])
        if x.size < 4:
            x = np.zeros(4)
        y = np.dot(state["w"], x)
        spec = np.fft.fft(y)
        val = float(np.sum(np.abs(spec))) * state["scale"]
        state["step"] += 1
        action = 0 if math.isfinite(val) else 1
        return action, state
    """
    archive, manifest = _pack_agent(good_src, extra_files={"helper.py": b"SCALE = 0.5\n"})
    verifier = PriorVerifier()
    verified = verifier.verify(archive, manifest)
    assert verified.prior_bits == compressed_bit_length(archive.archive_bytes)
    assert verified.prior_bits == archive.prior_bits
    assert verified.eligible_for_primary_pareto is True

    bad_manifest = AgentManifest(
        agent_id="bad_hash",
        s0_sha256="0" * 64,
        train_bits=0,
        train_flops=0,
    )
    with pytest.raises(PriorVerificationError):
        verifier.verify(archive, bad_manifest)

    neg_bits_manifest = AgentManifest(
        agent_id="neg_bits",
        s0_sha256=archive.sha256,
        train_bits=-1,
        train_flops=0,
    )
    with pytest.raises(PriorVerificationError):
        verifier.verify(archive, neg_bits_manifest)

    neg_flops_manifest = AgentManifest(
        agent_id="neg_flops",
        s0_sha256=archive.sha256,
        train_bits=0,
        train_flops=-10,
    )
    with pytest.raises(PriorVerificationError):
        verifier.verify(archive, neg_flops_manifest)

    ext_manifest = AgentManifest(
        agent_id="ext_agent",
        s0_sha256=archive.sha256,
        train_bits=1000,
        train_flops=5000,
        provenance="unverified_external",
    )
    ext_verified = verifier.verify(archive, ext_manifest)
    assert ext_verified.provenance == "unverified_external"
    assert ext_verified.eligible_for_primary_pareto is False

    # --- 2. ExperienceCounter (AR-6, R1, R8) ---
    v_spec = ViabilitySpec(bounds=((-1.0, 1.0),), bound_type="interval")
    channel = ChannelProtocol(
        world_class="D",
        obs_dim=3,
        act_dim=1,
        viability_spec=v_spec,
        seed_stream=SeedStream(42),
        obs_alphabet_size=8,
        act_alphabet_size=4,
        masked_viability=True,
    )
    # 3 obs + 1 viability = 4 symbols over |O| + 256 = 264 -> ceil(log2(264)) = 9 bits + 1 bit = 37 bits/tick
    assert channel.raw_bits_per_tick() == 37

    # Strict W=50 gating: even with 100% in_bounds from t=0, cannot converge before t=49.
    ec = ExperienceCounter(raw_bits_per_tick=channel.raw_bits_per_tick(), window=50, lam=0.0)
    for t in range(49):
        _, _, stream_bytes = channel.encode_obs([t % 8, 1, 2], [0.0])
        ec.record_tick(stream_bytes=stream_bytes, in_bounds=True)
        assert ec.converged is False
    _, _, stream_bytes_49 = channel.encode_obs([1, 1, 2], [0.0])
    ec.record_tick(stream_bytes=stream_bytes_49, in_bounds=True)
    assert ec.converged is True
    assert ec.convergence_tick == 49
    summary = ec.finalize()
    assert summary.e_raw == 50 * 37
    assert summary.e_zstd is not None and summary.e_zstd > 0
    assert summary.episode_bits == 50 * 37
    assert summary.t_rec is None
    assert summary.e_post_shift is None
    assert summary.recovered is None
    assert summary.t_rec_censored is False
    assert summary.e_post_shift_censored is False

    # Non-converging run -> converged=False, e_raw=None, e_zstd=None, strict JSON null.
    ec_fail = ExperienceCounter(raw_bits_per_tick=13, window=50, lam=0.0)
    for t in range(60):
        ec_fail.record_tick(stream_bytes=bytes([t % 256, 0]), in_bounds=False)
    fail_summary = ec_fail.finalize()
    assert fail_summary.converged is False
    assert fail_summary.e_raw is None
    assert fail_summary.e_zstd is None
    assert fail_summary.episode_bits == 60 * 13

    # Non-stationary (lam > 0): zero-floored T_rec + right-censored T_rec + median E_post_shift.
    ec_shift = ExperienceCounter(raw_bits_per_tick=13, window=50, lam=0.01)
    # Ticks 0..59: in_bounds (converges at 49).
    # Shift 1 at tick 60: 10 ticks out of bounds (60..69), then 50 ticks in_bounds (70..119).
    # At t*=109: window [60..109] has 40/50 = 0.80 >= 0.75 -> wait: at t*=109, 40/50=0.80.
    # Let's check earliest t* in [60+49, 160) = [109, 160):
    # At t*=109: ticks 60..69 (10 False) + 70..109 (40 True) -> 40/50 = 0.80 >= 0.75 -> t_rec = 109 - 60 - 49 = 0!
    # Let's instead make 20 False (60..79) then True (80..159):
    # At t*=109: 30/50=0.60. Need 38/50=0.76 -> 38 True ticks in window -> t* = 80 + 38 - 1 = 117!
    # Zero-floored T_rec for shift 1 = 117 - 60 - 49 = 8!
    # Shift 2 at tick 160 (next=260): all False -> never recovers -> right-censored T_rec = 260 - 160 - 49 = 51!
    for t in range(60):
        ec_shift.record_tick(stream_bytes=bytes([t % 16, 1]), in_bounds=True)
    for t in range(60, 160):
        ec_shift.record_tick(
            stream_bytes=bytes([t % 16, 0 if t < 80 else 1]),
            in_bounds=(t >= 80),
            shift_occurred=(t == 60),
        )
    for t in range(160, 260):
        ec_shift.record_tick(
            stream_bytes=bytes([t % 16, 0]),
            in_bounds=False,
            shift_occurred=(t == 160),
        )
    shift_summary = ec_shift.finalize()
    # Median of [(8.0, False), (51.0, True)] = 29.5, censored
    assert shift_summary.t_rec == pytest.approx(29.5)
    assert shift_summary.t_rec_censored is True
    # 1 recovered + 1 right-censored -> finite right-censored median (NOT None), recovered=False
    assert shift_summary.e_post_shift is not None and shift_summary.e_post_shift > 0
    assert shift_summary.e_post_shift_censored is True
    assert shift_summary.recovered is False

    # All shifts recovering -> finite positive E_post_shift, recovered=True, uncensored.
    ec_shift_ok = ExperienceCounter(raw_bits_per_tick=13, window=50, lam=0.01)
    for t in range(60):
        ec_shift_ok.record_tick(stream_bytes=bytes([t % 16, 1]), in_bounds=True)
    for t in range(60, 160):
        ec_shift_ok.record_tick(
            stream_bytes=bytes([t % 16, 1]),
            in_bounds=True,
            shift_occurred=(t == 60),
        )
    ok_shift_summary = ec_shift_ok.finalize()
    assert ok_shift_summary.t_rec == pytest.approx(0.0)
    assert ok_shift_summary.t_rec_censored is False
    assert ok_shift_summary.e_post_shift is not None and ok_shift_summary.e_post_shift > 0
    assert ok_shift_summary.e_post_shift_censored is False
    assert ok_shift_summary.recovered is True

    # --- 3. ResourceLedger metrics & 5D ParetoFrontier (R7, R8) ---
    assert compute_d_b(ViabilitySpec(bounds=((-1.0, 1.0),), bound_type="interval"), [[0.0], [1.0]]) == pytest.approx(0.5)
    assert compute_d_b(ViabilitySpec(bounds=((0.75, 1.0),), bound_type="lower_floor"), [[1.0], [0.75]]) == pytest.approx(0.5)
    assert compute_g_ood_ret([0.40, 0.45, 0.49], [0.80, 0.90, 0.85]) == 0.0
    assert compute_g_ood_ret([0.80, 0.80, 0.80], [0.95, 0.95, 0.95]) == 1.0
    assert compute_g_ood_ret([0.80, 0.80, 0.80], [0.60, 0.60, 0.60]) == pytest.approx(0.75)

    p_dom = ParetoPoint("a_good", g_via=0.90, prior_bits=1000, e_zstd=2000.0, array_flops=100.0, py_ops=500.0)
    p_sub = ParetoPoint("a_sub", g_via=0.85, prior_bits=1200, e_zstd=None, array_flops=200.0, py_ops=600.0)
    p_trade = ParetoPoint("a_fast", g_via=0.80, prior_bits=1000, e_zstd=2000.0, array_flops=10.0, py_ops=500.0)
    frontier = ParetoFrontier.from_points([p_dom, p_sub, p_trade])
    frontier_ids = {p.agent_id for p in frontier}
    assert frontier_ids == {"a_good", "a_fast"}
    # Strict RFC 8259 JSON check (no NaN/Infinity).
    p_sub_json = p_sub.to_json()
    assert '"e_zstd":null' in p_sub_json
    assert json.loads(p_sub_json)["e_zstd"] is None

    # --- 4. MeteredArrayProxy, PyOpsMeter, PeakStateMeter (D2, R4, R5) ---
    counter = FlopCounter()
    a = MeteredArrayProxy(np.ones((4, 4), dtype=np.float64), counter)
    b = MeteredArrayProxy(np.full((4, 4), 2.0, dtype=np.float64), counter)
    c = a + b
    assert isinstance(c, MeteredArrayProxy)
    assert counter.total_flops == 16
    d = np.dot(a, b)
    assert isinstance(d, MeteredArrayProxy)
    assert counter.total_flops == 16 + 2 * 4 * 4 * 4
    e = np.einsum("ij,jk->ik", a, b)
    assert isinstance(e, MeteredArrayProxy)
    assert counter.total_flops > 16 + 128
    flops_before_fft = counter.total_flops
    f = np.fft.fft(MeteredArrayProxy(np.ones(16, dtype=np.float64), counter))
    assert isinstance(f, MeteredArrayProxy)
    assert counter.total_flops > flops_before_fft

    # Reject unapproved numpy.linalg functions & block implicit __array__ unwrap.
    with pytest.raises(PermissionError):
        np.linalg.solve(a, MeteredArrayProxy(np.ones(4, dtype=np.float64), counter))
    with pytest.raises(TypeError):
        np.asarray(a)

    # PyOpsMeter scoped strictly to <S0:...> code objects (harness ops NOT counted).
    py_meter = PyOpsMeter()
    py_meter.start()
    try:
        ns: dict[str, object] = {}
        exec(compile("def work(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n", "<S0:agent.py>", "exec"), ns)
        py_meter.reset()
        # Harness loop outside <S0:...>
        _ = sum(i * i for i in range(500))
        assert py_meter.count == 0
        res = ns["work"](10)  # type: ignore[operator]
        assert res == 45
        agent_ops = py_meter.count
        assert agent_ops > 0
        # Harness loop again does not increment counter
        _ = sum(i * i for i in range(500))
        assert py_meter.count == agent_ops
    finally:
        py_meter.stop()

    # PeakStateMeter: non-triple-counted NumPy array sizing (R5).
    state_meter = PeakStateMeter()
    state_meter.start()
    try:
        state_meter.begin_window()
        big_arr = MeteredArrayProxy(np.ones(100_000, dtype=np.float64), FlopCounter())
        step_bits = state_meter.end_window({"buf": big_arr})
        raw_bits = 8 * 100_000 * 8  # 6,400,000 bits
        # Must capture true size without 2x/3x double-counting!
        assert raw_bits <= step_bits < int(raw_bits * 1.25)
    finally:
        state_meter.stop()

    # --- 5. ASTImportGuard & Sanitized NumPy Facade (AR-4, AR-7, R4) ---
    guard = ASTImportGuard()
    guard.validate_archive(archive)

    blocked_snippets = [
        "import importlib\n",
        "x = __import__('os')\n",
        "exec('x = 1')\n",
        "eval('1 + 1')\n",
        "compile('1', 'a', 'eval')\n",
        "open('secret.txt')\n",
        "import socket\n",
        "import subprocess\n",
        "import ctypes\n",
        "import os\n",
        "import sys\n",
        "import torch.autograd\n",
        "import torch.nn\n",
        "import numpy.linalg\n",
        "from numpy import linalg\n",
        "import numpy as np\nnp.linalg.solve(1, 2)\n",
        "import scipy\n",
        "import testbed.worlds\n",
        "from testbed.worlds import class_d\n",
    ]
    for snippet in blocked_snippets:
        with pytest.raises(SandboxViolationError, match="."):
            guard.validate_source(snippet, filename="<S0:evil.py>")

    facade = build_sanitized_numpy_facade(FlopCounter())
    assert not hasattr(facade, "linalg")
    arr_f = facade.zeros((3, 3))
    assert isinstance(arr_f, MeteredArrayProxy)
    assert isinstance(facade.fft.fft(facade.ones(8)), MeteredArrayProxy)
    assert isinstance(facade.random.default_rng(0).standard_normal(4), MeteredArrayProxy)

    # --- 6. Subprocess-Isolated SandboxedAgentRunner & Watchdogs (D1, R6) ---
    spec = channel.channel_spec()
    budget = StepBudget(
        max_array_flops=1_000_000,
        max_py_ops=100_000,
        max_state_bits=64 * 1024 * 1024 * 8,
        ticks_remaining=5,
    )
    runner = SandboxedAgentRunner(
        archive=archive,
        manifest=manifest,
        channel_spec=spec,
        step_timeout_s=5.0,
        memory_budget_bytes=64 * 1024 * 1024,
    )
    with runner:
        init_res = runner.init()
        assert init_res.ok is True
        assert init_res.terminated_by_watchdog is False
        step_res = runner.step(obs=(1, 2, 3, 4), viability=(1.0,), budget=budget)
        assert step_res.ok is True
        assert step_res.action == 0
        assert step_res.step_array_flops > 0
        assert step_res.step_py_ops > 0
        assert step_res.peak_state_bits > 0
        assert step_res.terminated_by_watchdog is False

    # Runtime defense-in-depth inside subprocess (skip_ast_check=True) blocks linalg, socket, open, importlib, exec, testbed.worlds.
    runtime_attacks = [
        ("linalg", "import numpy as np\ndef init(s0, c): return {}\ndef step(st, o, v, r): np.linalg.solve(np.eye(2), np.ones(2)); return 0, st\n"),
        ("importlib", "import importlib\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n"),
        ("exec", "def init(s0, c): return {}\ndef step(st, o, v, r): exec('x=1'); return 0, st\n"),
        ("open", "def init(s0, c): return {}\ndef step(st, o, v, r): open('should_not_open.txt', 'w'); return 0, st\n"),
        ("socket", "import socket\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n"),
        ("testbed_worlds", "import testbed.worlds\ndef init(s0, c): return {}\ndef step(st, o, v, r): return 0, st\n"),
    ]
    for attack_name, attack_src in runtime_attacks:
        atk_archive, atk_manifest = _pack_agent(attack_src)
        with SandboxedAgentRunner(
            archive=atk_archive,
            manifest=atk_manifest,
            channel_spec=spec,
            step_timeout_s=5.0,
            skip_ast_check=True,
        ) as atk_runner:
            res_init = atk_runner.init()
            if res_init.ok:
                res_step = atk_runner.step(obs=(1, 2, 3, 4), viability=(1.0,), budget=budget)
                assert res_step.ok is False, f"Runtime sandbox failed to block {attack_name}"
            else:
                assert res_init.ok is False

    # Wall-clock watchdog kill -> terminates Job Object & episode cleanly.
    hang_src = """
    def init(s0, channel_spec):
        return {}

    def step(state, o_t, v_t, r_t):
        while True:
            pass
    """
    hang_archive, hang_manifest = _pack_agent(hang_src)
    with SandboxedAgentRunner(
        archive=hang_archive,
        manifest=hang_manifest,
        channel_spec=spec,
        step_timeout_s=0.4,
    ) as hang_runner:
        assert hang_runner.init().ok is True
        # Give huge py_ops budget so wall-clock timer is what kills it
        big_ops_budget = StepBudget(
            max_array_flops=10_000_000,
            max_py_ops=100_000_000_000,
            max_state_bits=64 * 1024 * 1024 * 8,
            ticks_remaining=10,
        )
        kill_res = hang_runner.step(obs=(1, 2, 3, 4), viability=(1.0,), budget=big_ops_budget)
        assert kill_res.ok is False
        assert kill_res.terminated_by_watchdog is True

    # Episode worst-case scoring helper on watchdog kill at tick 2 of 10.
    g_via_killed = compute_g_via([True, True], total_horizon=10)
    assert g_via_killed == pytest.approx(0.2)
    d_b_killed = compute_d_b(v_spec, [[0.0], [0.0]], total_horizon=10)
    # 2 ticks at margin +1.0, 8 remaining ticks at worst-case -1.0 -> (2 - 8)/10 = -0.6
    assert d_b_killed == pytest.approx(-0.6)

    # Win32 Job Object memory cap kill -> terminates episode cleanly.
    oom_src = """
    def init(s0, channel_spec):
        return {}

    def step(state, o_t, v_t, r_t):
        # Allocate 256 MiB exceeding baseline_commit_headroom + 32 MiB Job Object cap
        blob = bytearray(256 * 1024 * 1024)
        blob[0] = 1
        return 0, {"blob": blob}
    """
    oom_archive, oom_manifest = _pack_agent(oom_src)
    with SandboxedAgentRunner(
        archive=oom_archive,
        manifest=oom_manifest,
        channel_spec=spec,
        step_timeout_s=5.0,
        memory_budget_bytes=32 * 1024 * 1024,
    ) as oom_runner:
        assert oom_runner.init().ok is True
        oom_res = oom_runner.step(
            obs=(1, 2, 3, 4),
            viability=(1.0,),
            budget=StepBudget(
                max_array_flops=10_000_000,
                max_py_ops=10_000_000,
                max_state_bits=1024 * 1024 * 1024 * 8,
                ticks_remaining=10,
            ),
        )
        assert oom_res.ok is False
        assert oom_res.terminated_by_watchdog is True


def test_worker_audit_hook_and_compute_budget_watchdogs() -> None:
    """Verify worker sys.addaudithook probes and per-step array_flops / py_ops / state_bits caps."""
    src = """
    import numpy as np

    def init(s0, channel_spec):
        return {"buf": np.zeros(4)}

    def step(state, o_t, v_t, r_t):
        mode = int(o_t[0])
        if mode == 1:
            # Exceed py_ops budget
            acc = 0
            for i in range(5000):
                acc += i
            return 0, state
        if mode == 2:
            # Exceed array_flops budget
            a = np.ones((64, 64))
            _ = np.dot(a, a)
            return 0, state
        if mode == 3:
            # Exceed state_bits budget
            state["big"] = np.ones(50_000, dtype=np.float64)
            return 0, state
        return 0, state
    """
    archive, manifest = _pack_agent(src)
    spec = ChannelSpec(
        world_class="D",
        obs_dim=2,
        act_dim=1,
        obs_alphabet_size=8,
        act_alphabet_size=4,
        precision_bits=3,
        masked_viability=True,
    )

    # 1. Prefix-matching audit hook blocks all forbidden syscall categories inside worker.
    with SandboxedAgentRunner(archive, manifest, spec, step_timeout_s=5.0) as runner:
        assert runner.init().ok is True
        for probe in ("open", "socket", "subprocess", "os_system", "winreg", "ctypes"):
            resp = runner.probe_audit_hook(probe)
            assert resp["ok"] is False, f"Audit hook failed to block {probe}"
            assert resp["error_kind"] == "audit_violation"

    # 2. py_ops cap breach -> terminated_by_watchdog=True
    with SandboxedAgentRunner(archive, manifest, spec, step_timeout_s=5.0) as runner:
        assert runner.init().ok is True
        res = runner.step(
            obs=(1, 0),
            viability=(1.0,),
            budget=StepBudget(
                max_array_flops=1_000_000,
                max_py_ops=500,
                max_state_bits=64 * 1024 * 1024 * 8,
                ticks_remaining=5,
            ),
        )
        assert res.ok is False
        assert res.terminated_by_watchdog is True

    # 3. array_flops cap breach -> terminated_by_watchdog=True
    with SandboxedAgentRunner(archive, manifest, spec, step_timeout_s=5.0) as runner:
        assert runner.init().ok is True
        res = runner.step(
            obs=(2, 0),
            viability=(1.0,),
            budget=StepBudget(
                max_array_flops=1_000,
                max_py_ops=1_000_000,
                max_state_bits=64 * 1024 * 1024 * 8,
                ticks_remaining=5,
            ),
        )
        assert res.ok is False
        assert res.terminated_by_watchdog is True

    # 4. state_bits cap breach -> terminated_by_watchdog=True
    with SandboxedAgentRunner(archive, manifest, spec, step_timeout_s=5.0) as runner:
        assert runner.init().ok is True
        res = runner.step(
            obs=(3, 0),
            viability=(1.0,),
            budget=StepBudget(
                max_array_flops=10_000_000,
                max_py_ops=1_000_000,
                max_state_bits=100_000,
                ticks_remaining=5,
            ),
        )
        assert res.ok is False
        assert res.terminated_by_watchdog is True


def test_deterministic_replay_and_ledger_provenance_segregation(tmp_path) -> None:
    """Two isolated runs yield identical deterministic ledger.jsonl & pareto.json and exclude external provenance."""
    src = """
    import numpy as np

    def init(s0, channel_spec):
        rng = np.random.default_rng(7)
        return {"w": rng.standard_normal((3, 3)), "n": 0}

    def step(state, o_t, v_t, r_t):
        x = np.asarray([float(v) for v in o_t[:3]])
        y = np.tanh(state["w"] @ x)
        state["n"] += 1
        return int(np.argmax(y)), state
    """
    archive, manifest = _pack_agent(src)
    spec = ChannelSpec(
        world_class="C",
        obs_dim=3,
        act_dim=1,
        obs_alphabet_size=None,
        act_alphabet_size=3,
        precision_bits=16,
        masked_viability=True,
    )
    budget = StepBudget(
        max_array_flops=1_000_000,
        max_py_ops=100_000,
        max_state_bits=64 * 1024 * 1024 * 8,
        ticks_remaining=3,
    )

    def _run_once() -> tuple[list[int], int, int, int]:
        actions: list[int] = []
        with SandboxedAgentRunner(archive, manifest, spec, step_timeout_s=5.0) as runner:
            assert runner.init().ok is True
            for t in range(3):
                res = runner.step(obs=(0.1 * t, -0.2, 0.5), viability=(1.0,), budget=budget)
                assert res.ok is True
                actions.append(int(res.action))
            return actions, runner.total_array_flops, runner.total_py_ops, runner.peak_state_bits

    run_a = _run_once()
    run_b = _run_once()
    assert run_a == run_b
    assert run_a[1] > 0 and run_a[2] > 0 and run_a[3] > 0

    # Ledger serialization determinism & unverified_external exclusion from primary Pareto.
    verified = PriorVerifier().verify(archive, manifest)
    ext_manifest = AgentManifest(
        agent_id="external_unverified",
        s0_sha256=archive.sha256,
        train_bits=100,
        train_flops=100,
        provenance="unverified_external",
    )
    ext_verified = PriorVerifier().verify(archive, ext_manifest)
    sync_meta = SynchronousTickMetadata(
        discrete_ticks=True,
        world_lag_ticks=1,
        masked_viability=True,
    )

    ec = ExperienceCounter(raw_bits_per_tick=49, window=50, lam=0.0)
    for t in range(55):
        ec.record_tick(stream_bytes=bytes([t % 32, 1]), in_bounds=True)
    exp = ec.finalize()

    for sub in ("run_a", "run_b"):
        ledger = ResourceLedger()
        rec_verified = ledger.build_run_record(
            prior=verified,
            world_class="C",
            tier="low",
            seed=1,
            lg_bits=256,
            experience=exp,
            array_flops=run_a[1],
            py_ops=run_a[2],
            peak_state_bits=run_a[3],
            g_via=0.85,
            g_ood_ret=0.80,
            d_b=0.60,
            sync_meta=sync_meta,
        )
        # External agent has artificially better g_via & lower compute, but MUST be excluded!
        rec_ext = ledger.build_run_record(
            prior=ext_verified,
            world_class="C",
            tier="low",
            seed=1,
            lg_bits=256,
            experience=exp,
            array_flops=1,
            py_ops=1,
            peak_state_bits=64,
            g_via=1.0,
            g_ood_ret=1.0,
            d_b=1.0,
            sync_meta=sync_meta,
        )
        ledger.add_record(rec_verified, provenance="verified_in_repo")
        ledger.add_record(rec_ext, provenance="unverified_external")
        ledger.write_outputs(tmp_path / sub)

    assert (tmp_path / "run_a" / "ledger.jsonl").read_bytes() == (
        tmp_path / "run_b" / "ledger.jsonl"
    ).read_bytes()
    assert (tmp_path / "run_a" / "pareto.json").read_bytes() == (
        tmp_path / "run_b" / "pareto.json"
    ).read_bytes()

    pareto_data = json.loads((tmp_path / "run_a" / "pareto.json").read_text(encoding="utf-8"))
    primary_ids = [p["agent_id"] for p in pareto_data["primary_5d"]]
    assert primary_ids == ["test_agent"]
    assert "external_unverified" not in primary_ids


def test_peak_state_meter_captures_transient_scratch_without_double_count() -> None:
    """PeakStateMeter captures transient NumPy scratch allocations discarded before return."""
    meter = PeakStateMeter()
    meter.start()
    try:
        meter.begin_window()
        scratch = MeteredArrayProxy(np.ones(80_000, dtype=np.float64), FlopCounter())
        _ = float(np.sum(scratch))
        del scratch
        step_bits = meter.end_window({"tiny": 1})
        expected_min_bits = 8 * 80_000 * 8  # 5,120,000 bits
        assert step_bits >= expected_min_bits
        assert step_bits < int(expected_min_bits * 1.5)
    finally:
        meter.stop()


def test_sandbox_blocks_getattr_globals_and_proxy_internals() -> None:
    """Block sandbox escapes via getattr/__globals__, MRO/subclass chains, and MeteredArrayProxy internals."""
    # 1. Sealed numpy facade callables block __globals__ / __closure__ / __dict__ / _fn
    facade = build_sanitized_numpy_facade(FlopCounter())
    for fn in (facade.array, facade.dot, facade.clip, facade.fft.fft, facade.random.default_rng):
        for attr in ("__globals__", "__closure__", "__dict__", "_fn"):
            with pytest.raises(SandboxViolationError):
                getattr(fn, attr)
        with pytest.raises((SandboxViolationError, AttributeError)):
            getattr(fn, "__class__")

    # 2. MeteredArrayProxy blocks external access to _data, _counter, __dict__, __class__, and method __globals__
    proxy_counter = FlopCounter()
    proxy = MeteredArrayProxy(np.ones((2, 2), dtype=np.float64), proxy_counter)
    with pytest.raises((PermissionError, AttributeError)):
        _ = getattr(proxy, "_data")
    with pytest.raises((PermissionError, AttributeError)):
        _ = getattr(proxy, "_counter")
    with pytest.raises((PermissionError, AttributeError)):
        _ = getattr(proxy, "__dict__")
    with pytest.raises((PermissionError, AttributeError)):
        _ = getattr(proxy, "__class__")
    with pytest.raises((PermissionError, AttributeError)):
        _ = getattr(proxy.sum, "__globals__")
    # Legitimate proxy operations & isinstance checks continue to work
    assert isinstance(proxy, MeteredArrayProxy)
    assert not isinstance(proxy, np.ndarray)
    assert proxy.shape == (2, 2)
    assert isinstance(proxy + proxy, MeteredArrayProxy)
    assert proxy_counter.total_flops == 4

    # 3. Static ASTImportGuard blocks dunder MRO/frame/closure/code/dict and proxy private attributes
    guard = ASTImportGuard()
    for bad_ast in (
        "x = ().__class__.__base__.__subclasses__()\n",
        "x = f.__globals__\n",
        "x = f.__closure__\n",
        "x = f.__code__\n",
        "x = f.__dict__\n",
        "x = a._data\n",
        "x = a._counter\n",
        "x = vars(a)\n",
        "x = type(a)\n",
    ):
        with pytest.raises(SandboxViolationError):
            guard.validate_source(bad_ast, filename="<S0:escape.py>")

    # 4. Subprocess SandboxedAgentRunner rejects dynamic getattr & direct attribute escape attempts
    spec = ChannelSpec(
        world_class="D",
        obs_dim=2,
        act_dim=1,
        obs_alphabet_size=8,
        act_alphabet_size=4,
        precision_bits=3,
        masked_viability=True,
    )
    budget = StepBudget(
        max_array_flops=1_000_000,
        max_py_ops=100_000,
        max_state_bits=64 * 1024 * 1024 * 8,
        ticks_remaining=5,
    )
    escape_cases = [
        (
            "getattr_np_globals",
            False,
            """
            import numpy as np
            def init(s0, spec):
                return {}
            def step(state, o_t, v_t, r_t):
                _ = getattr(np.array, "__" + "globals__")
                return 0, state
            """,
        ),
        (
            "getattr_proxy_counter",
            False,
            """
            import numpy as np
            def init(s0, spec):
                return {"a": np.ones(4)}
            def step(state, o_t, v_t, r_t):
                arr = state["a"]
                _ = getattr(arr, "_" + "counter")
                return 0, state
            """,
        ),
        (
            "getattr_proxy_data",
            False,
            """
            import numpy as np
            def init(s0, spec):
                return {"a": np.ones(4)}
            def step(state, o_t, v_t, r_t):
                arr = state["a"]
                _ = getattr(arr, "_" + "data")
                return 0, state
            """,
        ),
        (
            "getattr_tuple_class",
            False,
            """
            def init(s0, spec):
                return {}
            def step(state, o_t, v_t, r_t):
                _ = getattr((), "__" + "class__")
                return 0, state
            """,
        ),
        (
            "direct_np_globals_skip_ast",
            True,
            """
            import numpy as np
            def init(s0, spec):
                return {}
            def step(state, o_t, v_t, r_t):
                _ = np.array.__globals__
                return 0, state
            """,
        ),
        (
            "direct_proxy_counter_skip_ast",
            True,
            """
            import numpy as np
            def init(s0, spec):
                return {"a": np.ones(4)}
            def step(state, o_t, v_t, r_t):
                _ = state["a"]._counter
                return 0, state
            """,
        ),
        (
            "direct_vars_skip_ast",
            True,
            """
            import numpy as np
            def init(s0, spec):
                return {}
            def step(state, o_t, v_t, r_t):
                _ = vars(np)
                return 0, state
            """,
        ),
        (
            "direct_type_skip_ast",
            True,
            """
            def init(s0, spec):
                return {}
            def step(state, o_t, v_t, r_t):
                _ = type(())
                return 0, state
            """,
        ),
    ]
    for case_name, skip_ast, src in escape_cases:
        esc_archive, esc_manifest = _pack_agent(src)
        with SandboxedAgentRunner(
            archive=esc_archive,
            manifest=esc_manifest,
            channel_spec=spec,
            step_timeout_s=5.0,
            skip_ast_check=skip_ast,
        ) as runner:
            init_res = runner.init()
            assert init_res.ok is True, f"{case_name} unexpectedly failed during init: {init_res.error}"
            step_res = runner.step(obs=(1, 0), viability=(1.0,), budget=budget)
            assert step_res.ok is False, f"Sandbox failed to reject {case_name}"
            assert step_res.disqualified is True, f"{case_name} was not marked disqualified"
            assert step_res.termination_reason == "sandbox_violation", (
                f"{case_name}: expected sandbox_violation, got {step_res.termination_reason!r}"
            )


def test_sandbox_stderr_drain_prevents_pipe_deadlock() -> None:
    """Continuous daemon stderr drain avoids >4 KiB Windows pipe deadlocks and bounds memory to 16 KiB."""
    src = """
    import numpy as np

    def init(s0, channel_spec):
        return {"z": np.zeros(2, dtype=np.float64)}

    def step(state, o_t, v_t, r_t):
        return 0, state
    """
    archive, manifest = _pack_agent(src)
    spec = ChannelSpec(
        world_class="D",
        obs_dim=2,
        act_dim=1,
        obs_alphabet_size=8,
        act_alphabet_size=4,
        precision_bits=3,
        masked_viability=True,
    )
    budget = StepBudget(
        max_array_flops=1_000_000,
        max_py_ops=1_000_000,
        max_state_bits=64 * 1024 * 1024 * 8,
        ticks_remaining=5,
    )
    with SandboxedAgentRunner(
        archive=archive,
        manifest=manifest,
        channel_spec=spec,
        step_timeout_s=3.0,
    ) as runner:
        init_res = runner.init()
        assert init_res.ok is True, f"Worker failed during init: {init_res.error}"
        # Emit 32 KiB to stderr (8x the 4 KiB Windows anonymous pipe buffer, 2x the 16 KiB ring cap).
        burst = runner.probe_audit_hook("stderr_burst")
        assert burst.get("ok") is True, f"Worker deadlocked on >4 KiB stderr burst: {burst}"
        assert burst.get("written_bytes") == 32 * 1024
        res = runner.step(obs=(0, 0), viability=(1.0,), budget=budget)
        assert res.ok is True, f"Step failed after large stderr burst: {res.error}"
        assert res.terminated_by_watchdog is False
    # After close() joins the drain thread, verify ring buffer is bounded to 16 KiB and keeps the newest tail.
    tail = runner.stderr_tail
    assert len(tail.encode("utf-8")) == 16 * 1024
    assert tail == "B" * (16 * 1024)


def test_metered_torch_dispatch_mode_counts_flops() -> None:
    """MeteredTorchDispatchMode accurately counts real PyTorch matmul/add/addmm FLOPs and blocks linalg."""
    torch = pytest.importorskip("torch")

    counter = FlopCounter()
    a = torch.ones((4, 6), dtype=torch.float32)
    b = torch.full((6, 5), 2.0, dtype=torch.float32)
    bias = torch.ones((4, 5), dtype=torch.float32)

    with MeteredTorchDispatchMode(counter):
        prod = torch.matmul(a, b)
        assert tuple(prod.shape) == (4, 5)
        expected_mm = 2 * 4 * 6 * 5
        assert counter.total_flops == expected_mm

        added = prod + bias
        assert tuple(added.shape) == (4, 5)
        expected_after_add = expected_mm + 4 * 5
        assert counter.total_flops == expected_after_add

        fused = torch.addmm(bias, a, b)
        assert tuple(fused.shape) == (4, 5)
        assert counter.total_flops == expected_after_add + expected_mm + 4 * 5

    # Blocked ATen linalg solvers raise PermissionError
    eye = torch.eye(4, dtype=torch.float32)
    rhs = torch.ones((4, 1), dtype=torch.float32)
    with pytest.raises(PermissionError):
        with MeteredTorchDispatchMode(FlopCounter()):
            torch.linalg.solve(eye, rhs)


def test_right_censored_e_post_shift_and_recovered_flag() -> None:
    """Verify right-censored T_rec & E_post_shift, recovered flag, and odd/even shift medians."""
    # 1. Zero shifts despite lam > 0 -> None / uncensored
    ec_zero = ExperienceCounter(raw_bits_per_tick=37, window=10, threshold=0.75, lam=0.05)
    for t in range(30):
        ec_zero.record_tick(stream_bytes=bytes([t % 251, 1]), in_bounds=True)
    s_zero = ec_zero.summary()
    assert s_zero == ec_zero.finalize()
    assert s_zero.t_rec is None
    assert s_zero.e_post_shift is None
    assert s_zero.recovered is None
    assert s_zero.t_rec_censored is False
    assert s_zero.e_post_shift_censored is False

    # 2. Single non-recovering shift -> right-censored T_rec & E_post_shift, recovered=False
    ec_norec = ExperienceCounter(raw_bits_per_tick=37, window=10, threshold=0.75, lam=0.05)
    tick_payloads: list[bytes] = []
    for t in range(40):
        b = bytes([(t * 7) % 251, t % 13, 0])
        tick_payloads.append(b)
        ec_norec.record_tick(stream_bytes=b, in_bounds=(t < 15), shift_occurred=(t == 15))
    s_norec = ec_norec.summary()
    # t_shift=15, t_next=40, W=10 -> censored t_rec = 40 - 15 - 9 = 16.0
    assert s_norec.t_rec == pytest.approx(16.0)
    expected_e_cens = float(compressed_bit_length(b"".join(tick_payloads[15:40])))
    assert s_norec.e_post_shift == pytest.approx(expected_e_cens)
    assert s_norec.t_rec_censored is True
    assert s_norec.e_post_shift_censored is True
    assert s_norec.recovered is False

    # 3. Single recovering shift -> exact T_rec & E_post_shift, recovered=True
    ec_rec = ExperienceCounter(raw_bits_per_tick=37, window=10, threshold=0.75, lam=0.05)
    rec_payloads: list[bytes] = []
    for t in range(40):
        b = bytes([(t * 11) % 251, t % 17, 1])
        rec_payloads.append(b)
        # Shift at t=15: 3 False (15..17), then True (18..39).
        # W=10, threshold=0.75 -> need 8/10 True.
        # t*=24: window [15..24] has 7/10=0.70; t*=25: window [16..25] has 8/10=0.80 -> t_rec = 25-15-9 = 1.0
        in_b = (t < 15) or (t >= 18)
        ec_rec.record_tick(stream_bytes=b, in_bounds=in_b, shift_occurred=(t == 15))
    s_rec = ec_rec.summary()
    assert s_rec.t_rec == pytest.approx(1.0)
    expected_e_rec = float(compressed_bit_length(b"".join(rec_payloads[15:26])))
    assert s_rec.e_post_shift == pytest.approx(expected_e_rec)
    assert s_rec.t_rec_censored is False
    assert s_rec.e_post_shift_censored is False
    assert s_rec.recovered is True

    # 4. Odd shifts (n=3): 2 fast recoveries + 1 censored -> middle element is uncensored -> recovered=True
    ec_odd_ok = ExperienceCounter(raw_bits_per_tick=37, window=10, threshold=0.75, lam=0.05)
    for t in range(120):
        # Shift 1 at 10 (recovers immediately, t_rec=0), Shift 2 at 40 (recovers at t_rec=1),
        # Shift 3 at 70 (never recovers, t_rec=120-70-9=41, longest stream bytes).
        if t < 10:
            in_b = True
        elif t < 40:
            in_b = True
        elif t < 70:
            in_b = t >= 43
        else:
            in_b = False
        # Distinct high-entropy bytes so longer window compresses strictly larger
        b = bytes([(t * 37 + 13) % 256, (t * 73 + 5) % 256, (t * 19 + 3) % 256])
        ec_odd_ok.record_tick(stream_bytes=b, in_bounds=in_b, shift_occurred=(t in (10, 40, 70)))
    s_odd_ok = ec_odd_ok.summary()
    assert s_odd_ok.t_rec == pytest.approx(1.0)
    assert s_odd_ok.t_rec_censored is False
    assert s_odd_ok.e_post_shift is not None and s_odd_ok.e_post_shift > 0
    assert s_odd_ok.e_post_shift_censored is False
    assert s_odd_ok.recovered is True

    # 5. Odd shifts (n=3): 1 recovery + 2 censored -> middle element is censored -> recovered=False
    ec_odd_cens = ExperienceCounter(raw_bits_per_tick=37, window=10, threshold=0.75, lam=0.05)
    for t in range(100):
        in_b = t < 40
        b = bytes([(t * 37 + 13) % 256, (t * 73 + 5) % 256])
        ec_odd_cens.record_tick(stream_bytes=b, in_bounds=in_b, shift_occurred=(t in (10, 40, 70)))
    s_odd_cens = ec_odd_cens.summary()
    assert s_odd_cens.t_rec_censored is True
    assert s_odd_cens.e_post_shift is not None and s_odd_cens.e_post_shift > 0
    assert s_odd_cens.e_post_shift_censored is True
    assert s_odd_cens.recovered is False

    # 6. ResourceLedger.build_run_record propagates recovered & *_censored and round-trips strict JSON
    archive, manifest = _pack_agent("def init(s0, spec): return {}\ndef step(st, o, v, r): return 0, st\n")
    prior = PriorVerifier().verify(archive, manifest)
    ledger = ResourceLedger()
    rec = ledger.build_run_record(
        prior=prior,
        world_class="D",
        tier="low",
        seed=7,
        lg_bits=128,
        experience=s_norec,
        array_flops=10,
        py_ops=100,
        peak_state_bits=256,
        g_via=0.30,
        g_ood_ret=0.0,
        d_b=-0.4,
        sync_meta=SynchronousTickMetadata(discrete_ticks=True, world_lag_ticks=0, masked_viability=True),
    )
    assert rec.recovered is False
    assert rec.t_rec_censored is True
    assert rec.e_post_shift_censored is True
    assert rec.e_post_shift == pytest.approx(expected_e_cens)
    roundtrip = RunRecord.from_json(rec.to_json())
    assert roundtrip == rec


def test_compare_censored_medians_and_secondary_pareto_dominance() -> None:
    """Verify all compare_censored_medians outcomes and secondary 5D censored Pareto dominance."""
    # 1. Exhaustive compare_censored_medians truth table
    # Both censored -> always inconclusive
    assert compare_censored_medians(10.0, True, 20.0, True) == "inconclusive"
    assert compare_censored_medians(20.0, True, 10.0, True) == "inconclusive"
    assert compare_censored_medians(10.0, True, 10.0, True) == "inconclusive"
    # a_val < b_val
    assert compare_censored_medians(10.0, False, 20.0, False) == "a_lower"
    assert compare_censored_medians(10.0, False, 20.0, True) == "a_lower"
    assert compare_censored_medians(10.0, True, 20.0, False) == "inconclusive"
    # b_val < a_val
    assert compare_censored_medians(20.0, False, 10.0, False) == "b_lower"
    assert compare_censored_medians(20.0, True, 10.0, False) == "b_lower"
    assert compare_censored_medians(20.0, False, 10.0, True) == "inconclusive"
    # a_val == b_val
    assert compare_censored_medians(10.0, False, 10.0, False) == "tie"
    assert compare_censored_medians(10.0, True, 10.0, False) == "inconclusive"
    assert compare_censored_medians(10.0, False, 10.0, True) == "inconclusive"

    # 2. Direct SecondaryParetoPoint dominance checks
    # Censored agent with smaller e_post_shift lower bound (100) MUST NOT dominate uncensored agent (200)
    cens_low = SecondaryParetoPoint(
        agent_id="cens_low",
        g_via=0.80,
        prior_bits=500,
        e_post_shift=100.0,
        peak_state_bits=1000.0,
        array_flops=50.0,
        e_post_shift_censored=True,
    )
    uncens_high = SecondaryParetoPoint(
        agent_id="uncens_high",
        g_via=0.75,
        prior_bits=600,
        e_post_shift=200.0,
        peak_state_bits=2000.0,
        array_flops=100.0,
        e_post_shift_censored=False,
    )
    assert ParetoFrontier.dominates_secondary(cens_low, uncens_high) is False
    assert ParetoFrontier.dominates_secondary(uncens_high, cens_low) is False

    # Uncensored agent with strictly lower e_post_shift (100) CAN dominate censored agent (200)
    uncens_low = SecondaryParetoPoint(
        agent_id="uncens_low",
        g_via=0.80,
        prior_bits=500,
        e_post_shift=100.0,
        peak_state_bits=1000.0,
        array_flops=50.0,
        e_post_shift_censored=False,
    )
    cens_high = SecondaryParetoPoint(
        agent_id="cens_high",
        g_via=0.75,
        prior_bits=600,
        e_post_shift=200.0,
        peak_state_bits=2000.0,
        array_flops=100.0,
        e_post_shift_censored=True,
    )
    assert ParetoFrontier.dominates_secondary(uncens_low, cens_high) is True
    assert ParetoFrontier.dominates_secondary(cens_high, uncens_low) is False

    # Two censored agents never dominate each other because e_post_shift comparison is inconclusive
    assert ParetoFrontier.dominates_secondary(cens_low, cens_high) is False
    assert ParetoFrontier.dominates_secondary(cens_high, cens_low) is False

    # 3. Multi-seed secondary_from_records & ResourceLedger per-class aggregation
    sync_meta = SynchronousTickMetadata(discrete_ticks=True, world_lag_ticks=0, masked_viability=True)

    def _mk_rec(
        agent_id: str,
        seed: int,
        g_via: float,
        e_post: float,
        censored: bool,
        flops: int = 100,
    ) -> RunRecord:
        return RunRecord(
            agent_id=agent_id,
            world_class="D",
            tier="low",
            seed=seed,
            lg_bits=128,
            prior_bits=500,
            train_bits=0,
            train_flops=0,
            e_raw=1000,
            e_zstd=600,
            e_post_shift=e_post,
            episode_bits=2000,
            converged=True,
            array_flops=flops,
            py_ops=500,
            peak_state_bits=1024,
            g_via=g_via,
            g_ood_ret=0.8,
            t_rec=50.0 if censored else 2.0,
            d_b=0.4,
            m_attr=None,
            m_cal=None,
            m_throttle=None,
            u_ece=None,
            surprise_ratio=None,
            sync_meta=sync_meta,
            recovered=not censored,
            t_rec_censored=censored,
            e_post_shift_censored=censored,
        )

    # Agent A: 2 seeds (even), 1 uncensored (80) + 1 censored (100) -> median 90.0, CENSORED=True.
    # Agent B: 2 seeds, both uncensored (180, 220) -> median 200.0, CENSORED=False.
    # Even though A has higher g_via and smaller e_post_shift lower bound, A MUST NOT dominate B!
    records = [
        _mk_rec("agent_censored", seed=1, g_via=0.90, e_post=80.0, censored=False, flops=50),
        _mk_rec("agent_censored", seed=2, g_via=0.90, e_post=100.0, censored=True, flops=50),
        _mk_rec("agent_uncensored", seed=1, g_via=0.80, e_post=180.0, censored=False, flops=100),
        _mk_rec("agent_uncensored", seed=2, g_via=0.80, e_post=220.0, censored=False, flops=100),
        # Agent C: higher censored lower bound (300, 320) & worse g_via/flops -> dominated by Agent B!
        _mk_rec("agent_dominated_cens", seed=1, g_via=0.60, e_post=300.0, censored=True, flops=200),
        _mk_rec("agent_dominated_cens", seed=2, g_via=0.60, e_post=320.0, censored=True, flops=200),
    ]
    sec_front = ParetoFrontier.secondary_from_records(records)
    by_id = {p.agent_id: p for p in sec_front}
    assert set(by_id.keys()) == {"agent_censored", "agent_uncensored"}
    assert by_id["agent_censored"].e_post_shift == pytest.approx(90.0)
    assert by_id["agent_censored"].e_post_shift_censored is True
    assert by_id["agent_uncensored"].e_post_shift == pytest.approx(200.0)
    assert by_id["agent_uncensored"].e_post_shift_censored is False

    ledger = ResourceLedger()
    for r in records:
        ledger.add_record(r)
    payload = ledger.build_pareto_payload()
    class_d_sec = {p["agent_id"]: p for p in payload["secondary_5d_by_class"]["D"]}
    assert set(class_d_sec.keys()) == {"agent_censored", "agent_uncensored"}
    assert class_d_sec["agent_censored"]["e_post_shift_censored"] is True
    assert class_d_sec["agent_uncensored"]["e_post_shift_censored"] is False


