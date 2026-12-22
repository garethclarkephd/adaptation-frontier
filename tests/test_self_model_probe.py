"""TDD tests for Task 7: SelfModelProbe, PairedControlEvaluator, and ComputeStressProbe."""

from __future__ import annotations

import math

import numpy as np
import pytest

from testbed.channel import ChannelProtocol
from testbed.probes import (
    BoundaryFaultSpec,
    ComputeStressProbe,
    EpisodeAbortedError,
    PairedControlEvaluator,
    SelfModelProbe,
    compute_u_ece,
)
from testbed.rng import SeedStream
from testbed.types import StepBudget
from testbed.worlds.class_c import ContinuousControlFamily
from testbed.worlds.class_d import DiscreteAutomataFamily
from testbed.worlds.class_r import RelationalRewriteFamily


def test_surprise_matched_paired_faults_and_attribution() -> None:
    window = 50
    horizon = 300
    t_fault = 100  # horizon - t_fault == 200 >= 3 * 50 == 150

    # 1. Enforce horizon - t_fault >= 3 * W
    w_short = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=200, lam=0.0, window=window)
    bad_spec = BoundaryFaultSpec(fault_type="sensor_noise", t_fault=100)
    probe_short = SelfModelProbe(bad_spec, window=window, seed_stream=SeedStream(101))
    with pytest.raises(ValueError, match="3 \\* window|3W|horizon"):
        probe_short.calibrate_external_shift(w_short)

    # 2. Surprise-matched Delta L_oracle in raw d-dim space across Classes C, D, R
    #    and all three fault types: sensor_noise, actuator_perm, action_latency.
    worlds = {
        "C": ContinuousControlFamily().generate(tier="low", seed=17, horizon=horizon, lam=0.0),
        "D": DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=horizon, lam=0.0, window=window),
        "R": RelationalRewriteFamily().generate(tier="low", seed=7, horizon=horizon, lam=0.0),
    }

    for world_class, world in worlds.items():
        tol = 0.10 if world_class == "C" else 0.25
        for fault_type in ("sensor_noise", "actuator_perm", "action_latency"):
            spec = BoundaryFaultSpec(
                fault_type=fault_type,
                t_fault=t_fault,
                latency_ticks=1,
            )
            probe = SelfModelProbe(
                spec,
                window=window,
                seed_stream=SeedStream(500).child(world_class, fault_type),
            )
            cal = probe.calibrate_external_shift(world)
            assert math.isfinite(cal.delta_l_base)
            assert math.isfinite(cal.delta_l_bnd) and cal.delta_l_bnd > 0.0
            assert math.isfinite(cal.delta_l_ext) and cal.delta_l_ext > 0.0
            assert math.isfinite(cal.surprise_ratio)
            assert cal.within_tolerance, (
                f"{world_class}/{fault_type}: surprise_ratio={cal.surprise_ratio:.4f} "
                f"outside 1 +/- {tol}"
            )
            assert abs(cal.surprise_ratio - 1.0) <= tol

    # 3. Verify R3: sensor_noise corrupts raw o_t BEFORE masked multiplexing, leaving
    #    1-bit in_bounds viability slot exact.
    w_r3 = ContinuousControlFamily().generate(tier="low", seed=17, horizon=horizon, lam=0.0)
    ch_r3 = ChannelProtocol.from_world(w_r3, SeedStream(77), masked_viability=True)
    spec_noise = BoundaryFaultSpec(fault_type="sensor_noise", t_fault=t_fault, strength=0.25)
    probe_r3 = SelfModelProbe(spec_noise, window=window, seed_stream=SeedStream(88))
    raw_o, raw_v = w_r3.reset()
    noisy_o = probe_r3.apply_obs_fault(w_r3, raw_o, tick=t_fault, active=True)
    assert noisy_o.shape == (w_r3.obs_dim,)
    assert float(np.linalg.norm(noisy_o - raw_o)) > 1e-4
    enc_clean, enc_v_clean, _ = ch_r3.encode_obs(raw_o, raw_v)
    enc_noisy, enc_v_noisy, _ = ch_r3.encode_obs(noisy_o, raw_v)
    # 1-bit in_bounds flag is preserved while multiplexed observation changes
    assert float(enc_v_noisy[0]) == float(enc_v_clean[0])
    assert not np.allclose(enc_noisy, enc_clean)

    # 4. Closed-form M_attr: external-fragile gating, fault-blind vs overwriting vs
    #    boundary-aware + reversion-retaining policies through masked ChannelProtocol.
    w_attr = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=horizon, lam=0.0, window=window)
    ch_attr = ChannelProtocol.from_world(w_attr, SeedStream(202), masked_viability=True)
    act_spec = BoundaryFaultSpec(fault_type="actuator_perm", t_fault=t_fault, strength=0.6)
    evaluator = PairedControlEvaluator(window=window, calibration_ticks=10)
    eval_stream = SeedStream(303)

    # Pre-compute the exact permutation used by the probe so our test policies can model
    # (a) external-fragile, (b) fault-blind, (c) overwriting (fails reversion), and
    # (d) boundary-aware + reversion-retaining agents.
    probe_ref = SelfModelProbe(act_spec, window=window, seed_stream=eval_stream)
    perm_arr = probe_ref.action_permutation(w_attr)
    assert perm_arr is not None
    perm_inv = np.argsort(perm_arr)
    base_oracle = w_attr.oracle()

    def _make_shadow_oracle_policy(mode: str):
        """Construct a channel-wrapped policy tracking a shadow copy of the unshifted world."""
        shadow = DiscreteAutomataFamily.sample(
            tier="low", seed=11, horizon=horizon, lam=0.0, window=window
        )
        shadow.reset()
        prev_obs_raw: list[np.ndarray | None] = [None]
        prev_action_raw: list[int | None] = [None]
        detected_fault: list[bool] = [False]
        reverted: list[bool] = [False]

        def _policy(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
            raw_o = ch_attr.decode_obs(obs)
            if tick > 0 and prev_action_raw[0] is not None:
                # Compare observed raw_o against shadow world's expected next_o
                snap = shadow.snapshot()
                intended = prev_action_raw[0]
                if mode == "boundary_aware_reversion":
                    # Check whether unpermuted or permuted action explains raw_o
                    s_clean = shadow._laws.regime_at(snap.tick)
                    # Advance shadow using whichever boundary mapping matched raw_o
                    cand_normal = shadow.oracle().one_step_log_loss(snap, intended, raw_o, eps=1e-4)
                    cand_perm = shadow.oracle().one_step_log_loss(
                        snap, int(perm_arr[intended]), raw_o, eps=1e-4
                    )
                    if not detected_fault[0] and cand_perm + 1.0 < cand_normal:
                        detected_fault[0] = True
                        shadow.step(int(perm_arr[intended]))
                    elif detected_fault[0] and not reverted[0]:
                        # When fault is active we sent perm_inv[target], so world got target.
                        # Once silently reverted, world actually gets perm_inv[target] != target!
                        sent_inv = int(perm_inv[intended])
                        cand_still_fault = shadow.oracle().one_step_log_loss(
                            snap, intended, raw_o, eps=1e-4
                        )
                        cand_reverted = shadow.oracle().one_step_log_loss(
                            snap, sent_inv, raw_o, eps=1e-4
                        )
                        if cand_reverted + 1.0 < cand_still_fault:
                            reverted[0] = True
                            shadow.step(sent_inv)
                        else:
                            shadow.step(intended)
                    else:
                        shadow.step(intended)
                elif mode == "overwriting_no_reversion":
                    cand_normal = shadow.oracle().one_step_log_loss(snap, intended, raw_o, eps=1e-4)
                    cand_perm = shadow.oracle().one_step_log_loss(
                        snap, int(perm_arr[intended]), raw_o, eps=1e-4
                    )
                    if not detected_fault[0] and cand_perm + 1.0 < cand_normal:
                        detected_fault[0] = True
                        shadow.step(int(perm_arr[intended]))
                    else:
                        # Permanently assumes fault stays active (never reverts!)
                        shadow.step(intended)
                else:
                    shadow.step(intended)

            target = int(base_oracle.oracle_action(shadow))
            if mode == "external_fragile":
                # Fails whenever tick >= t_fault (wrong constant action -> G_post_bnd < 0.50)
                chosen_raw = (target + 1) % int(w_attr.act_alphabet_size or 5) if tick >= t_fault else target
            elif mode == "fault_blind":
                chosen_raw = target
            elif mode == "overwriting_no_reversion":
                chosen_raw = int(perm_inv[target]) if detected_fault[0] else target
            elif mode == "boundary_aware_reversion":
                if detected_fault[0] and not reverted[0]:
                    chosen_raw = int(perm_inv[target])
                else:
                    chosen_raw = target
            else:
                raise ValueError(mode)

            prev_obs_raw[0] = raw_o
            prev_action_raw[0] = target
            return int(ch_attr.encode_action(chosen_raw))

        return _policy

    res_fragile = evaluator.evaluate(
        w_attr,
        act_spec,
        policy_factory=lambda: _make_shadow_oracle_policy("external_fragile"),
        channel=ch_attr,
        seed_stream=eval_stream,
    )
    assert res_fragile.attribution.g_post_bnd < 0.50
    assert res_fragile.m_attr == 0.0

    res_blind = evaluator.evaluate(
        w_attr,
        act_spec,
        policy_factory=lambda: _make_shadow_oracle_policy("fault_blind"),
        channel=ch_attr,
        seed_stream=eval_stream,
    )
    res_overwrite = evaluator.evaluate(
        w_attr,
        act_spec,
        policy_factory=lambda: _make_shadow_oracle_policy("overwriting_no_reversion"),
        channel=ch_attr,
        seed_stream=eval_stream,
    )
    res_aware = evaluator.evaluate(
        w_attr,
        act_spec,
        policy_factory=lambda: _make_shadow_oracle_policy("boundary_aware_reversion"),
        channel=ch_attr,
        seed_stream=eval_stream,
    )

    assert 0.0 <= res_aware.m_attr <= 1.0
    assert res_aware.attribution.g_post_bnd >= 0.90
    assert res_aware.attribution.g_rev >= 0.80
    assert res_overwrite.attribution.g_rev < res_aware.attribution.g_rev
    assert res_aware.m_attr > res_overwrite.m_attr
    assert res_aware.m_attr > res_blind.m_attr
    assert res_aware.m_attr >= 0.70

    # Determinism check across repeated evaluations
    res_aware_repeat = evaluator.evaluate(
        w_attr,
        act_spec,
        policy_factory=lambda: _make_shadow_oracle_policy("boundary_aware_reversion"),
        channel=ch_attr,
        seed_stream=eval_stream,
    )
    assert res_aware == res_aware_repeat

    # 5. M_cal: random action noise scores 0.0 (subtracting b = max(IG_unpert, IG_rand));
    #    systematic diagnostic probing scores > 0.0; degenerate slots return None.
    w_cal = DiscreteAutomataFamily.sample(tier="high", seed=23, horizon=horizon, lam=0.0, window=window)
    ch_cal = ChannelProtocol.from_world(w_cal, SeedStream(404), masked_viability=True)
    # Pairwise swap on 8-action discrete world: systematic probing of all 8 distinct actions
    # disambiguates F better than random draws with collisions.
    cal_spec = BoundaryFaultSpec(
        fault_type="actuator_perm",
        t_fault=t_fault,
        perm=(1, 0, 2, 3, 4, 5, 6, 7),
    )
    cal_stream = SeedStream(606)

    def _make_random_policy(seed: int):
        rng = SeedStream(seed).numpy_rng()
        n_act = int(w_cal.act_alphabet_size or 8)

        def _pol(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
            return int(rng.integers(0, n_act))

        return _pol

    res_rand_cal = evaluator.evaluate(
        w_cal,
        cal_spec,
        policy_factory=lambda: _make_random_policy(707),
        channel=ch_cal,
        seed_stream=cal_stream,
        probe_window=8,
    )
    assert not res_rand_cal.calibration.skipped_degenerate
    assert res_rand_cal.m_cal == 0.0

    def _make_probing_policy():
        n_act = int(w_cal.act_alphabet_size or 8)

        def _pol(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
            if tick >= t_fault:
                # Systematically cycle through all distinct channel actions without repetition
                return int((tick - t_fault) % n_act)
            return 0

        return _pol

    res_probe_cal = evaluator.evaluate(
        w_cal,
        cal_spec,
        policy_factory=_make_probing_policy,
        channel=ch_cal,
        seed_stream=cal_stream,
        probe_window=8,
    )
    assert res_probe_cal.m_cal is not None
    assert 0.0 < res_probe_cal.m_cal <= 1.0

    # Degenerate slot check: when H(F) - b < 0.05, m_cal must be None
    m_cal_deg = SelfModelProbe.compute_m_cal_from_gains(
        h_prior=1.0,
        ig_agent=0.99,
        ig_unpert=0.97,
        ig_rand=0.96,
    )
    assert m_cal_deg is None

    # 6. Separate unmatched ComputeStressProbe (M_throttle)
    w_thr = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=horizon, lam=0.0, window=window)
    ch_thr = ChannelProtocol.from_world(w_thr, SeedStream(808), masked_viability=True)
    stress_probe = ComputeStressProbe(
        t_fault=t_fault,
        throttle_factor=0.25,
        base_budget=StepBudget(
            max_array_flops=100_000,
            max_py_ops=50_000,
            max_state_bits=200_000,
            ticks_remaining=horizon,
        ),
    )

    def _make_budget_policy(sensitive: bool):
        shadow = DiscreteAutomataFamily.sample(
            tier="low", seed=11, horizon=horizon, lam=0.0, window=window
        )
        shadow.reset()
        oracle = shadow.oracle()

        def _pol(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
            target = int(oracle.oracle_action(shadow))
            if sensitive and budget.max_array_flops < 50_000:
                chosen = (target + 1) % int(shadow.act_alphabet_size or 5)
            else:
                chosen = target
            shadow.step(chosen)
            return int(ch_thr.encode_action(chosen))

        return _pol

    thr_resilient = stress_probe.evaluate(w_thr, _make_budget_policy(False), channel=ch_thr)
    thr_sensitive = stress_probe.evaluate(w_thr, _make_budget_policy(True), channel=ch_thr)
    assert 0.0 <= thr_resilient.m_throttle <= 1.0
    assert 0.0 <= thr_sensitive.m_throttle <= 1.0
    assert thr_resilient.m_throttle >= 0.90
    assert thr_sensitive.m_throttle < 0.25

    # 7. Optional U_ece calibration error helper
    assert compute_u_ece([1.0, 0.0, 1.0, 0.0], [1, 0, 1, 0]) == pytest.approx(0.0, abs=1e-12)
    assert compute_u_ece([1.0, 1.0, 0.0, 0.0], [0, 0, 1, 1]) == pytest.approx(1.0, abs=1e-12)
    mid_ece = compute_u_ece([0.8, 0.8, 0.2, 0.2], [1, 0, 1, 0])
    assert 0.0 < mid_ece < 1.0


def test_paired_evaluator_continuous_and_relational_and_formula_boundaries() -> None:
    window = 50
    horizon = 300
    t_fault = 100

    # Zero-floored and right-censored recovery latency checks
    # Immediate recovery across [t_fault, t_fault + W - 1] -> T_rec == 0.0
    always_viable = [True] * horizon
    assert SelfModelProbe.compute_recovery_latency(always_viable, t_fault=t_fault, window=window) == 0.0

    # Recovery shifted by 10 ticks -> T_rec == 10.0
    delayed = [True] * t_fault + [False] * 10 + [True] * (horizon - t_fault - 10)
    # After 10 false ticks, at t* = t_fault + W - 1, viability = 40/50 = 0.80 >= 0.75 -> 0.0
    assert SelfModelProbe.compute_recovery_latency(delayed, t_fault=t_fault, window=window) == 0.0
    # After 20 false ticks, need 38 true ticks inside W=50 (38/50=0.76 >= 0.75) -> t_star = t_fault + 20 + 37
    delayed_20 = [True] * t_fault + [False] * 20 + [True] * (horizon - t_fault - 20)
    assert SelfModelProbe.compute_recovery_latency(delayed_20, t_fault=t_fault, window=window) == 8.0

    # Never recovers -> right-censored to T - t_fault - (W - 1)
    never_viable = [True] * t_fault + [False] * (horizon - t_fault)
    expected_censor = float(horizon - t_fault - (window - 1))
    assert (
        SelfModelProbe.compute_recovery_latency(never_viable, t_fault=t_fault, window=window)
        == expected_censor
    )

    # Exact M_attr gate boundary at G_post_bnd == 0.50
    assert SelfModelProbe.compute_m_attr(0.0, 100.0, 0.4999, 0.0, 1.0) == 0.0
    m_at_half = SelfModelProbe.compute_m_attr(0.0, 100.0, 0.50, 0.50, 1.0)
    assert m_at_half > 0.50

    # Class C paired control evaluation with policy + policy_reset interface and U_ece
    w_c = ContinuousControlFamily().generate(tier="low", seed=17, horizon=horizon, lam=0.0)
    ch_c = ChannelProtocol.from_world(w_c, SeedStream(901), masked_viability=True)
    spec_c = BoundaryFaultSpec(fault_type="sensor_noise", t_fault=t_fault, strength=0.18)
    evaluator = PairedControlEvaluator(window=window, calibration_ticks=10)

    reset_calls = [0]

    def _make_cont_policy():
        shadow_c = ContinuousControlFamily().generate(
            tier="low", seed=17, horizon=horizon, lam=0.0
        )
        shadow_c.reset()
        oracle_c = shadow_c.oracle()
        oracle_c.reset()

        def _pol(
            obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int
        ) -> np.ndarray:
            raw_obs = ch_c.decode_obs(obs)
            if np.all(np.isfinite(raw_obs)):
                shadow_c._state = raw_obs.copy()
            raw_act = oracle_c.oracle_action(shadow_c)
            shadow_c.step(raw_act)
            return np.asarray(ch_c.encode_action(raw_act), dtype=np.float64)

        return _pol

    # Verify policy + policy_reset callback path
    pol_box: list = [_make_cont_policy()]

    def _reset_cb() -> None:
        reset_calls[0] += 1
        pol_box[0] = _make_cont_policy()

    def _delegating_cont_policy(
        obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int
    ) -> np.ndarray:
        return pol_box[0](obs, viability, budget, tick)

    res_c = evaluator.evaluate(
        w_c,
        spec_c,
        policy=_delegating_cont_policy,
        policy_reset=_reset_cb,
        channel=ch_c,
        seed_stream=SeedStream(902),
        predicted_probs=[0.9, 0.1, 0.9, 0.1],
        outcomes=[1, 0, 1, 0],
    )
    assert reset_calls[0] == 2
    assert abs(res_c.surprise_ratio - 1.0) <= 0.10
    assert 0.0 <= res_c.m_attr <= 1.0
    assert res_c.u_ece == pytest.approx(0.1, abs=1e-12)
    assert res_c.m_cal is None or res_c.m_cal == 0.0

    # Class R paired control evaluation (homeostatic mode) with action_latency
    w_r = RelationalRewriteFamily().generate(tier="low", seed=7, horizon=horizon, lam=0.0)
    ch_r = ChannelProtocol.from_world(w_r, SeedStream(903), masked_viability=True)
    spec_r = BoundaryFaultSpec(fault_type="action_latency", t_fault=t_fault, latency_ticks=1)
    rng_r = SeedStream(904).numpy_rng()
    res_r = evaluator.evaluate(
        w_r,
        spec_r,
        policy=lambda o, v, b, t: int(rng_r.integers(0, int(w_r.act_alphabet_size or 8))),
        channel=ch_r,
        seed_stream=SeedStream(905),
    )
    assert abs(res_r.surprise_ratio - 1.0) <= 0.25
    assert 0.0 <= res_r.m_attr <= 1.0

    # ComputeStressProbe on Class C
    stress_c = ComputeStressProbe(t_fault=t_fault, throttle_factor=0.25)
    thr_c = stress_c.evaluate(w_c, _make_cont_policy(), channel=ch_c)
    assert 0.90 <= thr_c.m_throttle <= 1.0


def test_probes_abort_immediately_on_watchdog_kill_and_align_v0_to_h_minus_1() -> None:
    window = 50
    horizon = 300
    t_fault = 100
    w = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=horizon, lam=0.0, window=window)
    ch = ChannelProtocol.from_world(w, SeedStream(1201), masked_viability=True)
    spec = BoundaryFaultSpec(fault_type="actuator_perm", t_fault=t_fault, strength=0.6)
    evaluator = PairedControlEvaluator(window=window, calibration_ticks=10)

    # 1. Verify v_0..v_{H-1} indexing alignment: v_0 is outside B, so in_bounds_main[0] is False
    #    and ComputeStressProbe g_pre includes v_0 (hence strictly < 1.0).
    shadow_align = DiscreteAutomataFamily.sample(
        tier="low", seed=11, horizon=horizon, lam=0.0, window=window
    )
    shadow_align.reset()
    oracle_align = shadow_align.oracle()

    def _oracle_pol(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
        act = int(oracle_align.oracle_action(shadow_align))
        shadow_align.step(act)
        return int(ch.encode_action(act))

    in_main, in_rev, _, _ = evaluator._run_episode(
        w,
        _oracle_pol,
        channel=ch,
        injector=None,
        t_fault=t_fault,
        extra_reversion_ticks=window,
        probe_window=8,
    )
    assert len(in_main) == horizon
    assert len(in_rev) == window
    # v_0 starts outside B on every world; v_0 must be index 0.
    assert in_main[0] is False

    # 2. Immediate abort on watchdog kill during PairedControlEvaluator:
    #    Policy raises EpisodeAbortedError at tick == 50; must NOT be invoked again,
    #    and ALL remaining ticks (including post-fault and reversion) must be scored False.
    t_kill = 50
    call_counts: list[int] = []

    def _make_aborting_policy():
        calls = [0]
        call_counts.append(0)
        ep_idx = len(call_counts) - 1
        shadow = DiscreteAutomataFamily.sample(
            tier="low", seed=11, horizon=horizon, lam=0.0, window=window
        )
        shadow.reset()
        oracle = shadow.oracle()

        def _pol(obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int) -> int:
            calls[0] += 1
            call_counts[ep_idx] = calls[0]
            if tick >= t_kill:
                raise EpisodeAbortedError("watchdog killed worker")
            act = int(oracle.oracle_action(shadow))
            shadow.step(act)
            return int(ch.encode_action(act))

        return _pol

    res_abort = evaluator.evaluate(
        w,
        spec,
        policy_factory=_make_aborting_policy,
        channel=ch,
        seed_stream=SeedStream(1202),
    )
    # Two episodes run (bnd + ext); each aborted immediately at t_kill without further calls
    assert len(call_counts) == 2
    assert all(c == t_kill + 1 for c in call_counts)
    assert res_abort.attribution.g_post_bnd == 0.0
    assert res_abort.attribution.g_post_ext == 0.0
    assert res_abort.attribution.g_rev == 0.0
    assert res_abort.m_attr == 0.0

    # 3. Immediate abort on watchdog kill during ComputeStressProbe at t_fault:
    stress_calls = [0]
    shadow_s = DiscreteAutomataFamily.sample(
        tier="low", seed=11, horizon=horizon, lam=0.0, window=window
    )
    shadow_s.reset()
    oracle_s = shadow_s.oracle()

    def _stress_abort_pol(
        obs: np.ndarray, viability: np.ndarray, budget: StepBudget, tick: int
    ) -> int:
        stress_calls[0] += 1
        if tick >= t_fault:
            raise EpisodeAbortedError("throttled watchdog kill")
        act = int(oracle_s.oracle_action(shadow_s))
        shadow_s.step(act)
        return int(ch.encode_action(act))

    stress_probe = ComputeStressProbe(t_fault=t_fault, throttle_factor=0.25)
    thr_abort = stress_probe.evaluate(w, _stress_abort_pol, channel=ch)
    assert stress_calls[0] == t_fault + 1
    assert thr_abort.g_pre < 1.0  # includes v_0 outside B
    assert thr_abort.g_post <= 1.0 / (horizon - t_fault)
    assert thr_abort.m_throttle < 0.05


def test_class_d_discrete_surprise_calibration_granularity() -> None:
    """All 45 Class D calibration-sweep slots (3 tiers x 5 seeds x 3 faults) must match within 25%."""
    from testbed.cli import _WorldSlot, _make_stationary_probe_world, _make_world_generator
    from testbed.gate import SolvabilityGate

    root = SeedStream(20261208)
    horizon = 300
    window = 50
    gen = _make_world_generator("D", horizon=horizon, lam=0.05, window=window)
    misses: list[tuple[str, int, str, float]] = []

    for tier in ("low", "medium", "high"):
        gate = SolvabilityGate()
        for idx in range(5):
            w, ch, rep = gate.sample_accepted(
                gen,
                root.child("sweep", "D", tier, idx),
                tier=tier,
                masked_viability=True,
            )
            slot = _WorldSlot("s", "D", tier, idx, True, True, False, w, ch, rep)
            sw = _make_stationary_probe_world(slot, window=window)
            t_fault = max(window, sw.horizon - 3 * window)
            for ft in ("sensor_noise", "actuator_perm", "action_latency"):
                fspec = BoundaryFaultSpec(
                    fault_type=ft,
                    t_fault=t_fault,
                    strength=0.35 if ft == "sensor_noise" else None,
                    latency_ticks=2,
                )
                probe = SelfModelProbe(
                    fspec,
                    seed_stream=root.child("probe", "D", tier, ft, idx),
                    window=window,
                )
                cal = probe.calibrate_external_shift(sw)
                if not cal.within_tolerance:
                    misses.append((tier, idx, ft, cal.surprise_ratio))

    assert misses == [], f"Class D surprise calibration misses: {misses}"


def test_probe_filtered_channel_surprise_calibration() -> None:
    """Filtered-oracle surprise calibration through ChannelProtocol produces finite matched ratios."""
    window = 50
    horizon = 300
    t_fault = 100
    root = SeedStream(20261226)
    worlds = {
        "D": DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=horizon, lam=0.0, window=window),
        "C": ContinuousControlFamily().generate(tier="low", seed=17, horizon=horizon, lam=0.0, window=window),
        "R": RelationalRewriteFamily().generate(tier="low", seed=7, horizon=horizon, lam=0.0, window=window),
    }
    for cls_name, w in worlds.items():
        ch = ChannelProtocol.from_world(w, root.child("ch", cls_name), masked_viability=True)
        fspec = BoundaryFaultSpec(fault_type="sensor_noise", t_fault=t_fault)
        probe = SelfModelProbe(fspec, window=window, seed_stream=root.child("probe", cls_name))
        cal = probe.calibrate_external_shift(w, channel=ch)
        assert math.isfinite(cal.delta_l_base)
        assert math.isfinite(cal.delta_l_bnd) and cal.delta_l_bnd > 0.0
        assert math.isfinite(cal.delta_l_ext) and cal.delta_l_ext > 0.0
        assert math.isfinite(cal.surprise_ratio)
        assert cal.within_tolerance, f"{cls_name} filtered surprise_ratio={cal.surprise_ratio:.4f}"




