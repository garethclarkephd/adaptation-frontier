from __future__ import annotations

import math

import numpy as np

from testbed.rng import SeedStream
from testbed.worlds.class_d import (
    DiscreteAutomataFamily,
    DiscreteAutomataOracle,
    DiscreteAutomataWorld,
)


def _run_oracle_episode(world: DiscreteAutomataWorld) -> tuple[float, list[tuple[tuple[int, ...], tuple[float, ...]]]]:
    oracle = world.oracle()
    assert isinstance(oracle, DiscreteAutomataOracle)
    oracle.reset()
    o_t, v_t = world.reset()
    assert not world.viability_spec.in_bounds(v_t)
    trace: list[tuple[tuple[int, ...], tuple[float, ...]]] = [
        (tuple(int(x) for x in o_t), tuple(float(x) for x in v_t))
    ]
    in_bounds_count = 0
    for _ in range(world.horizon):
        snap = world.snapshot()
        action = oracle.oracle_action(world)
        next_o, next_v, _info = world.step(action)
        nll = oracle.one_step_log_loss(snap, action, next_o, eps=1e-4)
        assert math.isfinite(nll)
        assert nll >= 0.0
        # Perturbing one symbol should yield a strictly larger finite NLL
        perturbed_o = next_o.copy()
        perturbed_o[0] = (int(perturbed_o[0]) + 1) % int(world.obs_alphabet_size or 8)
        nll_bad = oracle.one_step_log_loss(snap, action, perturbed_o, eps=1e-4)
        assert math.isfinite(nll_bad)
        assert nll_bad > nll

        if world.viability_spec.in_bounds(next_v):
            in_bounds_count += 1
        trace.append((tuple(int(x) for x in next_o), tuple(float(x) for x in next_v)))
    return in_bounds_count / world.horizon, trace


def _run_uniform_random(world: DiscreteAutomataWorld, rng: np.random.Generator) -> float:
    assert world.act_alphabet_size is not None
    world.reset()
    in_bounds_count = 0
    for _ in range(world.horizon):
        action = int(rng.integers(0, world.act_alphabet_size))
        _o, v, _ = world.step(action)
        if world.viability_spec.in_bounds(v):
            in_bounds_count += 1
    return in_bounds_count / world.horizon


def _run_best_static(world: DiscreteAutomataWorld) -> float:
    assert world.act_alphabet_size is not None
    best = 0.0
    for action in range(world.act_alphabet_size):
        world.reset()
        in_bounds_count = 0
        for _ in range(world.horizon):
            _o, v, _ = world.step(action)
            if world.viability_spec.in_bounds(v):
                in_bounds_count += 1
        best = max(best, in_bounds_count / world.horizon)
    return best


def _run_markov_1step(world: DiscreteAutomataWorld, rng: np.random.Generator) -> float:
    """Tabular 1-step reactive baseline conditioning only on current obs o_t."""
    assert world.act_alphabet_size is not None
    n_act = world.act_alphabet_size
    o_t, v_t = world.reset()
    counts: dict[tuple[int, ...], list[int]] = {}
    scores: dict[tuple[int, ...], list[float]] = {}
    prev_margin = world.viability_spec.tick_margin(v_t)
    in_bounds_count = 0

    for t in range(world.horizon):
        key = tuple(int(x) for x in o_t)
        if key not in counts:
            counts[key] = [0] * n_act
            scores[key] = [0.0] * n_act
        # Epsilon-greedy online selection over 1-step observed viability margin delta
        if t < 20 or rng.random() < 0.1:
            action = int(rng.integers(0, n_act))
        else:
            row_c = counts[key]
            row_s = scores[key]
            means = [row_s[a] / row_c[a] if row_c[a] > 0 else 0.0 for a in range(n_act)]
            action = int(np.argmax(means))

        next_o, next_v, _ = world.step(action)
        next_margin = world.viability_spec.tick_margin(next_v)
        reward = next_margin - prev_margin + (0.2 if world.viability_spec.in_bounds(next_v) else -0.2)
        counts[key][action] += 1
        scores[key][action] += reward

        if world.viability_spec.in_bounds(next_v):
            in_bounds_count += 1
        o_t = next_o
        prev_margin = next_margin
    return in_bounds_count / world.horizon


def test_class_d_determinism_regime_shift_and_oracle() -> None:
    window = 50
    horizon = 400

    # 1. Determinism per seed and strictly increasing CBOR-zstd L_g across tiers
    for seed in (11, 29, 42):
        w_low_a = DiscreteAutomataFamily.sample(tier="low", seed=seed, horizon=horizon, lam=0.0, window=window)
        w_low_b = DiscreteAutomataFamily.sample(tier="low", seed=seed, horizon=horizon, lam=0.0, window=window)
        w_med = DiscreteAutomataFamily.sample(tier="medium", seed=seed, horizon=horizon, lam=0.0, window=window)
        w_high = DiscreteAutomataFamily.sample(tier="high", seed=seed, horizon=horizon, lam=0.0, window=window)

        assert w_low_a.world_class == "D"
        assert w_low_a.viability_spec.bound_type == "interval"
        assert w_low_a.obs_alphabet_size is not None and w_low_a.obs_alphabet_size >= 8
        assert w_low_a.act_alphabet_size is not None and w_low_a.act_alphabet_size >= 4
        assert w_med.obs_alphabet_size is not None and w_med.obs_alphabet_size >= 8
        assert w_med.act_alphabet_size is not None and w_med.act_alphabet_size >= 4
        assert w_high.obs_alphabet_size is not None and w_high.obs_alphabet_size >= 8
        assert w_high.act_alphabet_size is not None and w_high.act_alphabet_size >= 4

        assert w_low_a.canonical_ast().to_cbor() == w_low_b.canonical_ast().to_cbor()
        lg_low = w_low_a.canonical_ast().description_length_bits()
        lg_med = w_med.canonical_ast().description_length_bits()
        lg_high = w_high.canonical_ast().description_length_bits()
        assert lg_low < lg_med < lg_high

        g_a, trace_a = _run_oracle_episode(w_low_a)
        g_b, trace_b = _run_oracle_episode(w_low_b)
        assert trace_a == trace_b
        assert g_a >= 0.90

    # 2. Shift spacing >= 2*W and quiet final 2*W tail when lam > 0
    saw_multi_shift = False
    for seed in range(100, 110):
        w_shift = DiscreteAutomataFamily.sample(
            tier="medium", seed=seed, horizon=horizon, lam=0.05, window=window
        )
        shifts = w_shift.shift_ticks
        if len(shifts) >= 2:
            saw_multi_shift = True
        if shifts:
            assert shifts[0] >= 2 * window
            for idx in range(1, len(shifts)):
                assert shifts[idx] - shifts[idx - 1] >= 2 * window
            # Zero shifts in the final 2*W ticks: [horizon - 2*W, horizon - 1]
            assert shifts[-1] < horizon - 2 * window
        g_shift, _ = _run_oracle_episode(w_shift)
        assert g_shift >= 0.90
    assert saw_multi_shift

    # 3. Oracle >= 0.90 while random, static <= 0.25, and 1-step Markov <= 0.40 on medium/high
    for tier in ("low", "medium", "high"):
        w = DiscreteAutomataFamily.sample(tier=tier, seed=42, horizon=horizon, lam=0.0, window=window)
        g_oracle, _ = _run_oracle_episode(w)
        assert g_oracle >= 0.90

        rng_rand = SeedStream(42).child("rand", tier).numpy_rng()
        g_rand = _run_uniform_random(w, rng_rand)
        assert g_rand <= 0.25

        g_static = _run_best_static(w)
        assert g_static <= 0.25

        if tier in ("medium", "high"):
            rng_mk = SeedStream(42).child("markov", tier).numpy_rng()
            g_markov = _run_markov_1step(w, rng_mk)
            assert g_markov <= 0.40


def test_class_d_clone_with_external_shift_scales_smoothly() -> None:
    horizon = 300
    shift_tick = 120
    base = DiscreteAutomataFamily.sample(tier="medium", seed=77, horizon=horizon, lam=0.0, window=50)
    pre_oracle = base.oracle()

    def _mean_post_shift_nll(intensity: float) -> tuple[float, list[tuple[int, ...]]]:
        cloned = base.clone_with_external_shift(shift_tick=shift_tick, intensity=intensity)
        pre_obs: list[tuple[int, ...]] = []
        cloned.reset()
        post_losses: list[float] = []
        for t in range(shift_tick + 15):
            snap = cloned.snapshot()
            action = pre_oracle.oracle_action(cloned)
            next_o, _next_v, _ = cloned.step(action)
            if t < shift_tick:
                pre_obs.append(tuple(int(x) for x in next_o))
            else:
                post_losses.append(pre_oracle.one_step_log_loss(snap, action, next_o, eps=1e-4))
        # Cloned world's own oracle must still solve it
        g_cloned_oracle, _ = _run_oracle_episode(cloned)
        assert g_cloned_oracle >= 0.90
        return sum(post_losses) / len(post_losses), pre_obs

    loss_low, pre_low = _mean_post_shift_nll(0.10)
    loss_mid, pre_mid = _mean_post_shift_nll(0.50)
    loss_high, pre_high = _mean_post_shift_nll(1.00)

    # Pre-shift trajectories must match the base world exactly
    base.reset()
    base_pre: list[tuple[int, ...]] = []
    for _t in range(shift_tick):
        a = pre_oracle.oracle_action(base)
        o, _v, _ = base.step(a)
        base_pre.append(tuple(int(x) for x in o))
    assert pre_low == base_pre
    assert pre_mid == base_pre
    assert pre_high == base_pre

    # Surprise must increase smoothly with intensity
    assert 0.0 < loss_low < loss_mid < loss_high


def test_class_d_validation_and_array_actions() -> None:
    import pytest

    world = DiscreteAutomataFamily.sample(tier="low", seed=5, horizon=200, lam=0.0, window=50)
    oracle = world.oracle()
    world.reset()
    snap = world.snapshot()
    action = oracle.oracle_action(world)

    # Accepts both 0-d and (1,) ndarray raw actions identically to int
    o_int, v_int, _ = world.step(action)
    world.reset()
    o_arr, v_arr, _ = world.step(np.array([action], dtype=np.int64))
    assert np.array_equal(o_int, o_arr)
    assert np.allclose(v_int, v_arr)
    assert math.isfinite(oracle.one_step_log_loss(snap, np.array([action]), o_arr, eps=1e-4))

    with pytest.raises(ValueError):
        world.step(-1)
    with pytest.raises(ValueError):
        world.step(int(world.act_alphabet_size or 5))
    with pytest.raises(ValueError):
        oracle.one_step_log_loss(snap, action, o_arr, eps=0.0)
    with pytest.raises(ValueError):
        world.clone_with_external_shift(shift_tick=10, intensity=0.0)
    with pytest.raises(ValueError):
        world.clone_with_external_shift(shift_tick=10, intensity=1.5)


def test_class_d_generate_window_and_step_shifted_flag() -> None:
    horizon = 400
    window = 40
    w_gen = DiscreteAutomataFamily.generate(
        tier="medium", seed=101, horizon=horizon, lam=0.05, window=window
    )
    w_smp = DiscreteAutomataFamily.sample(
        tier="medium", seed=101, horizon=horizon, lam=0.05, window=window
    )
    assert w_gen.canonical_ast().to_cbor() == w_smp.canonical_ast().to_cbor()
    assert w_gen.window == window
    assert w_gen.shift_ticks

    oracle = w_gen.oracle()
    oracle.reset()
    w_gen.reset()
    reported_shifts: list[int] = []
    for tick in range(1, horizon):
        act = oracle.oracle_action(w_gen)
        _o, _v, info = w_gen.step(act)
        assert "shifted" in info
        assert isinstance(info["shifted"], bool)
        if info["shifted"]:
            reported_shifts.append(tick)
    assert tuple(reported_shifts) == w_gen.shift_ticks


