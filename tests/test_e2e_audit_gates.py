"""End-to-end Task 9 integration and AR-1..AR-8 audit gate tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from testbed.channel import ChannelProtocol
from testbed.cli import _make_stationary_probe_world, _run_sandboxed_probes, run_suite
from testbed.gate import ChannelFidelityError
from testbed.ledger import ParetoFrontier, PriorVerificationError, PriorVerifier
from testbed.reference_agents import (
    DiagnosticLawOracle,
    ReferenceAgentBundle,
    build_ref_markov_1step,
    build_ref_random,
    build_ref_static,
)
from testbed.rng import SeedStream
from testbed.sandbox import ASTImportGuard, SandboxedAgentRunner, SandboxViolationError
from testbed.types import AgentManifest, RunRecord, S0Archive, StepBudget, TelemetryRecord
from testbed.worlds.class_c import ContinuousControlFamily
from testbed.worlds.class_d import DiscreteAutomataFamily

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE_CONFIG = REPO_ROOT / "configs" / "smoke.json"


def _reject_non_rfc8259_constant(val: str) -> None:
    raise ValueError(f"Non-RFC-8259 JSON constant encountered: {val!r}")


def _strict_loads(raw: str) -> object:
    return json.loads(raw, parse_constant=_reject_non_rfc8259_constant)


def test_e2e_config_to_pareto_ledger_and_audit_gates(tmp_path: Path) -> None:
    """Run smoke config twice and verify byte-identical outputs plus AR-1..AR-8 compliance."""
    assert SMOKE_CONFIG.is_file(), f"Missing smoke config: {SMOKE_CONFIG}"

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    summary_a = run_suite(SMOKE_CONFIG, out_a)
    summary_b = run_suite(SMOKE_CONFIG, out_b)

    assert isinstance(summary_a, dict)
    assert isinstance(summary_b, dict)

    ledger_a = out_a / "ledger.jsonl"
    ledger_b = out_b / "ledger.jsonl"
    pareto_a = out_a / "pareto.json"
    pareto_b = out_b / "pareto.json"
    telemetry_a = out_a / "telemetry.jsonl"
    telemetry_b = out_b / "telemetry.jsonl"

    for path in (ledger_a, ledger_b, pareto_a, pareto_b, telemetry_a, telemetry_b):
        assert path.is_file(), f"Expected output artifact missing: {path}"

    # 1. Byte-identical deterministic outputs across independent runs
    ledger_bytes_a = ledger_a.read_bytes()
    ledger_bytes_b = ledger_b.read_bytes()
    pareto_bytes_a = pareto_a.read_bytes()
    pareto_bytes_b = pareto_b.read_bytes()

    assert ledger_bytes_a == ledger_bytes_b, "ledger.jsonl must be byte-identical across replays"
    assert pareto_bytes_a == pareto_bytes_b, "pareto.json must be byte-identical across replays"

    # 2. Strict RFC 8259 JSON parsing (no NaN / Infinity) + telemetry segregation
    ledger_text = ledger_bytes_a.decode("utf-8")
    pareto_text = pareto_bytes_a.decode("utf-8")
    telemetry_text = telemetry_a.read_text(encoding="utf-8")

    assert "wall_ms" not in ledger_text
    assert "os_rss_bytes" not in ledger_text
    assert "wall_ms" not in pareto_text
    assert "os_rss_bytes" not in pareto_text

    ledger_lines = [line for line in ledger_text.splitlines() if line.strip()]
    telemetry_lines = [line for line in telemetry_text.splitlines() if line.strip()]
    assert len(ledger_lines) > 0
    assert len(telemetry_lines) == len(ledger_lines)

    records: list[RunRecord] = []
    for line in ledger_lines:
        _strict_loads(line)
        records.append(RunRecord.from_json(line))

    telemetry_records: list[TelemetryRecord] = []
    for line in telemetry_lines:
        _strict_loads(line)
        trec = TelemetryRecord.from_json(line)
        assert math.isfinite(trec.wall_ms) and trec.wall_ms > 0.0
        assert trec.os_rss_bytes > 0
        assert trec.hardware_bound_flag is True
        telemetry_records.append(trec)

    pareto_data = _strict_loads(pareto_text)
    assert isinstance(pareto_data, dict)

    # 3. Verify world-class, tier, mode, and reference-agent coverage
    classes_seen = {r.world_class for r in records}
    assert classes_seen == {"D", "C", "R"}

    primary_records = [r for r in records if r.sync_meta.masked_viability]
    diagnostic_records = [r for r in records if not r.sync_meta.masked_viability]
    assert len(primary_records) > 0
    assert len(diagnostic_records) > 0

    for wc in ("D", "C", "R"):
        tiers_for_wc = {r.tier for r in primary_records if r.world_class == wc}
        assert {"low", "medium", "high"}.issubset(
            tiers_for_wc
        ), f"Missing low/medium/high primary tiers for {wc}"

    agent_ids = {r.agent_id for r in records}
    assert {"ref_random", "ref_markov_1step"}.issubset(agent_ids)
    assert not any("oracle" in aid.lower() for aid in agent_ids)

    # 4. Verify AR-1 through AR-8 audit flags and concrete record invariants
    audit_checks = pareto_data["audit_checks"]
    for ar_id in ("AR-1", "AR-2", "AR-3", "AR-4", "AR-5", "AR-6", "AR-7", "AR-8"):
        assert ar_id in audit_checks, f"Missing audit check {ar_id} in pareto.json"
        assert audit_checks[ar_id]["passed"] is True, f"Audit gate {ar_id} failed: {audit_checks[ar_id]}"

    # AR-1: synchronous discrete tick metadata and Class C lag >= 1
    assert all(r.sync_meta.discrete_ticks is True for r in records)
    class_c_records = [r for r in records if r.world_class == "C"]
    assert len(class_c_records) > 0
    assert all(r.sync_meta.world_lag_ticks >= 1 for r in class_c_records)
    assert pareto_data["synchronous_tick_metadata"]["primary_masked_viability"] is True

    # AR-2: Mezzadri Q orthogonality and invariance reported
    assert audit_checks["AR-2"]["max_orthogonality_err"] < 1e-10
    assert audit_checks["AR-2"]["all_r_diag_positive"] is True
    assert audit_checks["AR-2"]["channel_decoded_oracle"] is True

    # AR-3: Masked-viability primary track + standard diagnostic track + Class R disembodied k=1 + reserved O_v
    assert audit_checks["AR-3"]["masked_strips_bounds_and_dim"] is True
    assert audit_checks["AR-3"]["class_r_disembodied_k"] == 1
    assert audit_checks["AR-3"]["discrete_reserved_ov_ok"] is True
    assert audit_checks["AR-3"]["discrete_masked_slots_checked"] >= 1

    # AR-4 & AR-5: Negative AST probes actively executed, prior bits verified, metered compute non-zero
    assert audit_checks["AR-4"]["ast_guard_verified"] is True
    assert audit_checks["AR-4"]["ast_negative_probes_tested"] >= 8
    assert audit_checks["AR-4"]["ast_negative_probes_unblocked"] == []
    for rec in records:
        assert rec.disqualified is False
        assert rec.audit_failure_reason is None
        assert rec.prior_bits > 0
        assert rec.train_bits == 0
        assert rec.train_flops == 0
        assert rec.py_ops > 0
        assert rec.peak_state_bits > 0
        assert 0.0 <= rec.g_via <= 1.0
        assert 0.0 <= rec.g_ood_ret <= 1.0
        assert -1.0 <= rec.d_b <= 1.0
    markov_records = [r for r in records if r.agent_id == "ref_markov_1step"]
    assert any(r.array_flops > 0 for r in markov_records)

    # AR-6: Dual E_raw/E_zstd convergence semantics and right-censored E_post_shift across D, C, R
    assert set(audit_checks["AR-6"]["oracle_classes_checked"]) == {"D", "C", "R"}
    assert audit_checks["AR-6"]["oracle_post_shift_checked"] is True
    assert audit_checks["AR-6"]["shifted_records_right_censored_ok"] is True
    assert audit_checks["AR-6"]["non_recovering_shifted_records"] >= 1
    assert audit_checks["AR-6"]["right_censored_e_post_shift_records"] >= 1
    non_rec_shifted = [r for r in records if r.recovered is False]
    assert len(non_rec_shifted) >= 1
    for rec in non_rec_shifted:
        assert rec.e_post_shift is not None and rec.e_post_shift > 0
        assert rec.t_rec is not None and rec.t_rec >= 0.0
        assert rec.e_post_shift_censored or rec.t_rec_censored
    for rec in records:
        assert rec.episode_bits > 0
        if rec.converged:
            assert rec.e_raw is not None and rec.e_raw > 0
            assert rec.e_zstd is not None and rec.e_zstd > 0
        else:
            assert rec.e_raw is None
            assert rec.e_zstd is None

    # AR-7: No agents/ -> testbed.worlds cross-imports
    assert audit_checks["AR-7"]["cross_import_violations"] == []

    # AR-8: SolvabilityGate acceptance rates, paired probes across D/C/R, and 5D Pareto
    gate_rates = pareto_data["gate_acceptance_rates"]
    for wc in ("D", "C", "R"):
        assert wc in gate_rates
        assert gate_rates[wc]["accepted"] >= 1
        assert 0.0 < gate_rates[wc]["acceptance_rate"] <= 1.0

    probed_records = [r for r in primary_records if r.m_attr is not None]
    assert {r.world_class for r in probed_records} == {"D", "C", "R"}
    assert set(audit_checks["AR-8"]["probed_fault_types"]) == {
        "actuator_perm",
        "sensor_noise",
        "action_latency",
    }
    for rec in probed_records:
        assert 0.0 <= rec.m_attr <= 1.0  # type: ignore[operator]
        assert rec.surprise_ratio is not None and math.isfinite(rec.surprise_ratio)
        assert rec.m_throttle is not None and 0.0 <= rec.m_throttle <= 1.0
        if rec.m_cal is not None:
            assert 0.0 <= rec.m_cal <= 1.0

    primary_5d = pareto_data["primary_5d"]
    assert len(primary_5d) >= 1
    for pt in primary_5d:
        assert set(pt.keys()) == {
            "agent_id",
            "g_via",
            "prior_bits",
            "e_zstd",
            "array_flops",
            "py_ops",
        }
        assert not isinstance(pt["array_flops"], bool)
        assert not isinstance(pt["py_ops"], bool)

    # Per-class Pareto frontiers, bootstrap CIs, log2(L_g) slopes, and disqualified count
    assert pareto_data["disqualified_records"] == 0
    assert set(pareto_data["primary_5d_by_class"].keys()) == {"D", "C", "R"}
    assert set(pareto_data["secondary_5d_by_class"].keys()) == {"D", "C", "R"}
    per_class = pareto_data["per_class_summaries"]
    assert set(per_class["masked_primary"].keys()) == {"D", "C", "R", "R_disembodied"}
    assert len(per_class["standard_diagnostic"]) >= 1
    assert per_class["masked_primary"]["R_disembodied"]["record_count"] == 2
    for wc in ("D", "C", "R"):
        wc_summary = per_class["masked_primary"][wc]
        assert wc_summary["log2_lg_slope"] is not None
        assert math.isfinite(wc_summary["log2_lg_slope"])
        for aid in ("ref_random", "ref_markov_1step"):
            agent_sum = wc_summary["agents"][aid]
            ci = agent_sum["g_via"]
            assert ci["ci_low"] <= ci["median"] <= ci["ci_high"]
            assert agent_sum["log2_lg_slope"] is not None
            assert math.isfinite(agent_sum["log2_lg_slope"])


def test_reference_agents_sandbox_execution_and_audit_blocks() -> None:
    """Verify all reference agent bundles pass verification/sandbox and bad bundles are blocked."""
    bundles = [build_ref_random(), build_ref_static(), build_ref_markov_1step()]
    verifier = PriorVerifier()
    guard = ASTImportGuard()

    w_c = ContinuousControlFamily().generate(tier="low", seed=17, horizon=120, lam=0.0)
    ch_c = ChannelProtocol.from_world(w_c, SeedStream(99), masked_viability=True)
    spec_c = ch_c.channel_spec()

    w_d = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=120, lam=0.0)
    ch_d = ChannelProtocol.from_world(w_d, SeedStream(100), masked_viability=True)
    spec_d = ch_d.channel_spec()

    # DiagnosticLawOracle solves both masked channels cleanly
    diag = DiagnosticLawOracle()
    res_c = diag.evaluate(w_c, ch_c)
    res_d = diag.evaluate(w_d, ch_d)
    assert res_c.g_via >= 0.90
    assert res_d.g_via >= 0.90

    # All three reference agents verify and step cleanly in SandboxedAgentRunner on C and D
    budget = StepBudget(
        max_array_flops=500_000,
        max_py_ops=50_000,
        max_state_bits=4_000_000,
        ticks_remaining=10,
    )
    for bundle in bundles:
        verified = verifier.verify(bundle.archive, bundle.manifest)
        assert verified.eligible_for_primary_pareto is True
        guard.validate_archive(bundle.archive)

        for world, ch, spec in ((w_c, ch_c, spec_c), (w_d, ch_d, spec_d)):
            raw_o, raw_v = world.reset()
            enc_o, enc_v, _ = ch.encode_obs(raw_o, raw_v)
            with SandboxedAgentRunner(
                bundle.archive,
                bundle.manifest,
                spec,
                step_timeout_s=5.0,
            ) as runner:
                init_res = runner.init()
                assert init_res.ok, f"{bundle.agent_id} init failed: {init_res.error}"
                step_res = runner.step(enc_o.tolist(), enc_v.tolist(), budget)
                assert step_res.ok, f"{bundle.agent_id} step failed: {step_res.error}"
                assert step_res.total_py_ops > 0

    # AR-4 / AR-7 negative check: bundle importing testbed.worlds or numpy.linalg is rejected
    bad_archive = S0Archive.pack(
        {
            "agent.py": (
                b"import numpy as np\n"
                b"from testbed.worlds import class_d\n"
                b"def init(s0, spec): return {}\n"
                b"def step(st, o, v, r): return np.linalg.solve(np.eye(2), [1.0, 2.0]), st\n"
            )
        }
    )
    with pytest.raises(SandboxViolationError):
        guard.validate_archive(bad_archive)

    # AR-5 negative check: tampered SHA-256 manifest is rejected
    good = bundles[0]
    bad_manifest = AgentManifest(
        agent_id=good.agent_id,
        s0_sha256="0" * 64,
        train_bits=0,
        train_flops=0,
        provenance="verified_in_repo",
    )
    with pytest.raises(PriorVerificationError):
        verifier.verify(good.archive, bad_manifest)


def test_disqualified_exclusion_channel_oracle_and_probes_hardening(tmp_path: Path) -> None:
    """Verify Findings #2, #3, #4, #6, #7, #8, #9, #11 end-to-end."""
    # 1. Finding #2 & #8: init-killed (exceeding init_max_py_ops) & bad-AST agents are
    # recorded as disqualified=True with audit_failure_reason and excluded from pareto.json.
    init_burn_archive = S0Archive.pack(
        {
            "agent.py": (
                b"def init(s0, spec):\n"
                b"    acc = 0\n"
                b"    for i in range(5000):\n"
                b"        acc += i\n"
                b"    return {'acc': acc}\n"
                b"def step(st, o, v, r):\n"
                b"    return 0, st\n"
            )
        }
    )
    init_burn_bundle = ReferenceAgentBundle(
        agent_id="init_budget_killer",
        archive=init_burn_archive,
        manifest=AgentManifest(
            agent_id="init_budget_killer",
            s0_sha256=init_burn_archive.sha256,
            train_bits=0,
            train_flops=0,
            provenance="verified_in_repo",
        ),
    )

    bad_ast_archive = S0Archive.pack(
        {
            "agent.py": (
                b"import socket\n"
                b"def init(s0, spec): return {}\n"
                b"def step(st, o, v, r): return 0, st\n"
            )
        }
    )
    bad_ast_bundle = ReferenceAgentBundle(
        agent_id="bad_ast_agent",
        archive=bad_ast_archive,
        manifest=AgentManifest(
            agent_id="bad_ast_agent",
            s0_sha256=bad_ast_archive.sha256,
            train_bits=0,
            train_flops=0,
            provenance="verified_in_repo",
        ),
    )

    mini_cfg = {
        "seed": 12345,
        "classes": ["D"],
        "tiers": ["low"],
        "seeds_per_slot": 1,
        "include_class_r_disembodied": False,
        "modes": [
            {
                "name": "unmasked_primary",
                "masked_viability": False,
                "primary": True,
                "classes": ["D"],
                "tiers": ["low"],
            },
            {
                "name": "masked_track",
                "masked_viability": True,
                "primary": False,
                "classes": ["D"],
                "tiers": ["low"],
            },
        ],
        "horizon": 120,
        "window": 25,
        "lam": 0.0,
        "max_gate_attempts": 150,
        "agents": ["ref_static"],
        "budgets": {
            "max_array_flops": 500000,
            "max_py_ops": 50000,
            "max_state_bits": 4000000,
            "init_max_array_flops": 500000,
            "init_max_py_ops": 200,
            "init_max_state_bits": 16000000,
            "step_timeout_s": 5.0,
            "memory_budget_bytes": 67108864,
        },
        "run_probes": False,
    }
    mini_cfg_path = tmp_path / "mini.json"
    mini_cfg_path.write_text(json.dumps(mini_cfg), encoding="utf-8")
    mini_out = tmp_path / "mini_out"
    mini_summary = run_suite(
        mini_cfg_path,
        mini_out,
        extra_bundles=[init_burn_bundle, bad_ast_bundle],
    )
    mini_records = [
        RunRecord.from_json(line)
        for line in (mini_out / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    disq_records = [r for r in mini_records if r.disqualified]
    assert {r.agent_id for r in disq_records} == {"bad_ast_agent"}
    assert all(r.audit_failure_reason for r in disq_records)

    init_kill_records = [r for r in mini_records if r.agent_id == "init_budget_killer"]
    assert len(init_kill_records) == 2
    assert all(not r.disqualified for r in init_kill_records)
    assert all(r.audit_failure_reason is None for r in init_kill_records)
    assert all(r.g_via == 0.0 and r.d_b == -1.0 and not r.converged for r in init_kill_records)

    mini_pareto = json.loads((mini_out / "pareto.json").read_text(encoding="utf-8"))
    assert mini_pareto["disqualified_records"] == len(disq_records)
    for front_key in ("primary_5d", "secondary_5d", "diagnostic_5d"):
        front_ids = {p["agent_id"] for p in mini_pareto[front_key]}
        assert "bad_ast_agent" not in front_ids
    for class_map_key in ("primary_5d_by_class", "secondary_5d_by_class"):
        for pts in mini_pareto[class_map_key].values():
            ids = {p["agent_id"] for p in pts}
            assert "bad_ast_agent" not in ids

    # Also verify Finding #11: AR-1 fails when Class C is absent, and primary_masked_viability is dynamic
    assert mini_pareto["audit_checks"]["AR-1"]["passed"] is False
    assert mini_pareto["synchronous_tick_metadata"]["primary_masked_viability"] is False
    assert mini_summary["all_audit_gates_passed"] is False

    # Direct ParetoFrontier check: disqualified 0-compute record never contaminates frontier
    assert ParetoFrontier.from_records(disq_records) == []
    assert ParetoFrontier.secondary_from_records(disq_records) == []

    # 2. Finding #3 & #9: DiagnosticLawOracle routes through channel.decode_obs_and_viability
    # and consumes authoritative info["shifted"] from world.step()
    w_c = ContinuousControlFamily().generate(tier="low", seed=17, horizon=120, lam=0.0, window=25)
    ch_c = ChannelProtocol.from_world(w_c, SeedStream(99), masked_viability=True)
    # Tamper with Q_obs to break orthogonality -> DiagnosticLawOracle must detect it!
    import numpy as np

    bad_q = np.zeros_like(ch_c.codec.q_obs)  # type: ignore[arg-type]
    object.__setattr__(ch_c.codec, "q_obs", bad_q)
    with pytest.raises(ChannelFidelityError):
        DiagnosticLawOracle.evaluate(w_c, ch_c, window=25)

    # Authoritative info["shifted"] test: stationary world with lam=0.05 and shift_ticks=()
    # injecting info["shifted"] = True at tick 40 -> DiagnosticLawOracle records t_rec & e_post_shift!
    w_d = DiscreteAutomataFamily.generate(tier="low", seed=11, horizon=140, lam=0.0, window=20)
    ch_d = ChannelProtocol.from_world(w_d, SeedStream(101), masked_viability=True)
    w_d.lam = 0.05
    w_d.shift_ticks = ()
    orig_step = w_d.step

    def _shifted_step(action: object) -> tuple[object, object, dict[str, object]]:
        o, v, info = orig_step(action)  # type: ignore[arg-type]
        info = dict(info)
        info["shifted"] = int(info.get("tick", -1)) == 40
        return o, v, info

    w_d.step = _shifted_step  # type: ignore[method-assign]
    oracle_res = DiagnosticLawOracle.evaluate(w_d, ch_d, window=20)
    assert oracle_res.t_rec is not None
    assert oracle_res.e_post_shift is not None and oracle_res.e_post_shift > 0

    # 3. Finding #7: stationary probe clone has lam=0.0 and shift_ticks=(),
    # and watchdog kill during probe raises EpisodeAbortedError (scoring post-abort ticks False).
    from testbed.cli import _WorldSlot
    from testbed.gate import GateReport

    w_c_shifted = ContinuousControlFamily().generate(
        tier="low", seed=17, horizon=220, lam=0.15, window=50
    )
    ch_c_shifted = ChannelProtocol.from_world(w_c_shifted, SeedStream(77), masked_viability=True)
    dummy_report = GateReport(
        world_class="C",
        tier="low",
        seed=17,
        masked_viability=True,
        accepted=True,
        attempts=1,
        oracle_g_via=0.95,
        random_g_via=0.10,
        static_g_via=0.10,
        markov_g_via=0.20,
        failure_codes=(),
        rejections=(),
        acceptance_rates={"low": 1.0, "medium": 0.0, "high": 0.0},
    )
    slot_c = _WorldSlot(
        slot_id="test:C:low:embodied:0",
        world_class="C",
        tier="low",
        slot_idx=0,
        masked_viability=True,
        primary=True,
        disembodied=False,
        world=w_c_shifted,
        channel=ch_c_shifted,
        gate_report=dummy_report,
    )
    stat_clone = _make_stationary_probe_world(slot_c, window=50)
    assert stat_clone.lam == 0.0
    assert stat_clone.shift_ticks == ()
    assert stat_clone.viability_spec == w_c_shifted.viability_spec

    # Probe agent that violates step py_ops watchdog -> aborted via EpisodeAbortedError -> m_attr == 0.0
    step_burn_archive = S0Archive.pack(
        {
            "agent.py": (
                b"def init(s0, spec): return {}\n"
                b"def step(st, o, v, r):\n"
                b"    acc = 0\n"
                b"    for i in range(4000):\n"
                b"        acc += i\n"
                b"    return [0.0] * int(len(o) // 2), st\n"
            )
        }
    )
    step_burn_bundle = ReferenceAgentBundle(
        agent_id="probe_watchdog_burner",
        archive=step_burn_archive,
        manifest=AgentManifest(
            agent_id="probe_watchdog_burner",
            s0_sha256=step_burn_archive.sha256,
            train_bits=0,
            train_flops=0,
            provenance="verified_in_repo",
        ),
    )
    tiny_budget = StepBudget(
        max_array_flops=500_000,
        max_py_ops=500,
        max_state_bits=4_000_000,
        ticks_remaining=220,
    )
    m_attr, _m_cal, _s_ratio, _within_tol, m_throttle = _run_sandboxed_probes(
        step_burn_bundle,
        slot_c,
        probe_stream=SeedStream(555),
        window=50,
        fault_type="sensor_noise",
        t_fault=65,
        calibration_ticks=10,
        n_rand_trials=2,
        throttle_factor=0.25,
        base_budget=tiny_budget,
        step_timeout_s=5.0,
        memory_budget_bytes=64 * 1024 * 1024,
        init_max_array_flops=500_000,
        init_max_py_ops=50_000,
        init_max_state_bits=16_000_000,
    )
    assert m_attr == 0.0
    assert m_throttle == 0.0


def test_e2e_ar3_reserved_ov_and_ar6_right_censored_e_post_shift(tmp_path: Path) -> None:
    """Verify AR-3 discrete reserved sub-alphabet O_v and AR-6 right-censored E_post_shift E2E."""
    # Direct channel check for discrete masked reserved sub-alphabet O_v
    w_d = DiscreteAutomataFamily.generate(tier="low", seed=11, horizon=220, lam=0.10, window=50)
    ch_d = ChannelProtocol.from_world(w_d, SeedStream(42), masked_viability=True)
    spec_d = ch_d.channel_spec()
    assert w_d.obs_alphabet_size is not None
    assert spec_d.obs_alphabet_size == w_d.obs_alphabet_size + 256
    assert spec_d.precision_bits == math.ceil(math.log2(w_d.obs_alphabet_size + 256))

    # Mini shifted suite checking AR-3 O_v and AR-6 right-censored E_post_shift
    cfg = {
        "seed": 20261206,
        "classes": ["D"],
        "tiers": ["low"],
        "seeds_per_slot": 1,
        "include_class_r_disembodied": False,
        "modes": [
            {
                "name": "masked_primary",
                "masked_viability": True,
                "primary": True,
                "classes": ["D"],
                "tiers": ["low"],
            },
            {
                "name": "standard_diagnostic",
                "masked_viability": False,
                "primary": False,
                "classes": ["D"],
                "tiers": ["low"],
            },
        ],
        "horizon": 220,
        "window": 50,
        "lam": 0.15,
        "max_gate_attempts": 300,
        "agents": ["ref_random"],
        "budgets": {
            "max_array_flops": 500000,
            "max_py_ops": 50000,
            "max_state_bits": 4000000,
            "init_max_array_flops": 500000,
            "init_max_py_ops": 50000,
            "init_max_state_bits": 16000000,
            "step_timeout_s": 5.0,
            "memory_budget_bytes": 67108864,
        },
        "run_probes": False,
    }
    cfg_path = tmp_path / "ov_censored.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = tmp_path / "out"
    summary = run_suite(cfg_path, out_dir)
    pareto = summary["pareto"]

    ar3 = pareto["audit_checks"]["AR-3"]
    assert ar3["passed"] is True, f"AR-3 failed: {ar3}"
    assert ar3["discrete_reserved_ov_ok"] is True
    assert ar3["discrete_masked_slots_checked"] >= 1

    ar6 = pareto["audit_checks"]["AR-6"]
    assert ar6["passed"] is True, f"AR-6 failed: {ar6}"
    assert ar6["shifted_slots"] >= 1
    assert ar6["oracle_post_shift_checked"] is True
    assert ar6["shifted_records_right_censored_ok"] is True
    assert ar6["non_recovering_shifted_records"] >= 1
    assert ar6["right_censored_e_post_shift_records"] >= 1

    records = [
        RunRecord.from_json(line)
        for line in (out_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    shifted_recs = [r for r in records if r.recovered is False]
    assert len(shifted_recs) >= 1
    for rec in shifted_recs:
        assert rec.e_post_shift is not None and rec.e_post_shift > 0
        assert rec.t_rec is not None and rec.t_rec >= 0.0
        assert rec.t_rec_censored is True
        assert rec.e_post_shift_censored is True

    sec_pts = pareto["secondary_5d"]
    assert len(sec_pts) == 1
    assert sec_pts[0]["agent_id"] == "ref_random"
    assert sec_pts[0]["e_post_shift"] is not None
    assert sec_pts[0]["e_post_shift_censored"] is True


def test_task3_disembodied_isolation_and_unverified_external_ar5_segregation(tmp_path: Path) -> None:
    """Verify disembodied Class R isolation, RunRecord defaults, and AR-5 segregation."""
    # 1. Backwards-compatible RunRecord.from_json with missing Task 3 optional keys
    from testbed.types import SynchronousTickMetadata

    base_rec = RunRecord(
        agent_id="legacy_agent",
        world_class="D",
        tier="low",
        seed=1,
        lg_bits=100,
        prior_bits=50,
        train_bits=0,
        train_flops=0,
        e_raw=None,
        e_zstd=None,
        e_post_shift=None,
        episode_bits=1000,
        converged=False,
        array_flops=10,
        py_ops=20,
        peak_state_bits=30,
        g_via=0.5,
        g_ood_ret=0.0,
        t_rec=None,
        d_b=0.1,
        m_attr=None,
        m_cal=None,
        m_throttle=None,
        u_ece=None,
        surprise_ratio=None,
        sync_meta=SynchronousTickMetadata(
            discrete_ticks=True, world_lag_ticks=0, masked_viability=True
        ),
    )
    raw_old = json.loads(base_rec.to_json())
    for opt_key in ("disembodied", "provenance", "split", "probe_fault_type"):
        raw_old.pop(opt_key, None)
    loaded_old = RunRecord.from_json(json.dumps(raw_old))
    assert loaded_old.disembodied is False
    assert loaded_old.provenance == "verified_in_repo"
    assert loaded_old.split == "unspecified"
    assert loaded_old.probe_fault_type is None

    # 2. Direct ParetoFrontier excludes disembodied Class R records
    r_emb = RunRecord(**{**base_rec.__dict__, "agent_id": "emb", "world_class": "R", "g_via": 0.4, "disembodied": False})
    r_dis = RunRecord(**{**base_rec.__dict__, "agent_id": "dis_only", "world_class": "R", "g_via": 0.99, "disembodied": True})
    frontier_r = ParetoFrontier.from_records([r_emb, r_dis])
    assert [p.agent_id for p in frontier_r] == ["emb"]
    by_cls = ParetoFrontier.from_records_by_class([r_dis])
    assert by_cls == {}

    # 3. Valid SHA-256 unverified_external agent is segregated from primary Pareto while AR-5 passes
    ext_archive = S0Archive.pack(
        {
            "agent.py": (
                b"def init(s0, spec): return {'act_dim': int(spec.act_dim), 'alpha': spec.act_alphabet_size}\n"
                b"def step(st, o, v, r):\n"
                b"    return (0 if st['act_dim'] == 1 else [0] * st['act_dim']), st\n"
            )
        }
    )
    ext_bundle = ReferenceAgentBundle(
        agent_id="ext_unverified_ok",
        archive=ext_archive,
        manifest=AgentManifest(
            agent_id="ext_unverified_ok",
            s0_sha256=ext_archive.sha256,
            train_bits=100,
            train_flops=200,
            provenance="unverified_external",
        ),
    )
    cfg = {
        "seed": 20261209,
        "classes": ["D"],
        "tiers": ["low"],
        "seeds_per_slot": 1,
        "include_class_r_disembodied": False,
        "modes": [
            {
                "name": "masked_primary",
                "masked_viability": True,
                "primary": True,
                "classes": ["D"],
                "tiers": ["low"],
            },
            {
                "name": "standard_diagnostic",
                "masked_viability": False,
                "primary": False,
                "classes": ["D"],
                "tiers": ["low"],
            },
        ],
        "horizon": 120,
        "window": 25,
        "lam": 0.0,
        "max_gate_attempts": 150,
        "agents": ["ref_static"],
        "budgets": {
            "max_array_flops": 500000,
            "max_py_ops": 50000,
            "max_state_bits": 4000000,
            "init_max_array_flops": 500000,
            "init_max_py_ops": 50000,
            "init_max_state_bits": 16000000,
            "step_timeout_s": 5.0,
            "memory_budget_bytes": 67108864,
        },
        "run_probes": False,
    }
    cfg_path = tmp_path / "ext_ar5.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    out_dir = tmp_path / "ext_ar5_out"
    summary = run_suite(cfg_path, out_dir, extra_bundles=[ext_bundle])
    pareto = summary["pareto"]

    ar5 = pareto["audit_checks"]["AR-5"]
    assert ar5["passed"] is True, f"AR-5 should pass when unverified_external is segregated: {ar5}"
    assert ar5["segregated_unverified_external"] == ["ext_unverified_ok"]
    assert ar5["unverified_in_primary_pareto"] == []
    assert "ext_unverified_ok" not in {p["agent_id"] for p in pareto["primary_5d"]}
    assert "ext_unverified_ok" not in {p["agent_id"] for p in pareto["secondary_5d"]}
    assert "ext_unverified_ok" not in {p["agent_id"] for p in pareto["diagnostic_5d"]}
    assert "ref_static" in {p["agent_id"] for p in pareto["primary_5d"]}

    records = [
        RunRecord.from_json(line)
        for line in (out_dir / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ext_recs = [r for r in records if r.agent_id == "ext_unverified_ok"]
    assert len(ext_recs) == 2
    assert all(r.provenance == "unverified_external" and not r.disqualified for r in ext_recs)

