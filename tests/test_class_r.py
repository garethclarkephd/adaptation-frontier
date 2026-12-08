from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from testbed.types import ViabilitySpec
from testbed.worlds.class_r import (
    RelationalRewriteFamily,
    RelationalRewriteOracle,
    RelationalRewriteWorld,
)


def _run_episode(
    world: RelationalRewriteWorld,
    policy_fn,
) -> tuple[float, float, list[np.ndarray], list[float]]:
    o, v = world.reset()
    viabilities: list[np.ndarray] = [v]
    step_viabilities: list[np.ndarray] = []
    losses: list[float] = []
    oracle = world.oracle()
    oracle.reset()

    for t in range(world.horizon):
        snap = world.snapshot()
        act = policy_fn(world, o, v, t)
        o_next, v_next, _info = world.step(act)
        losses.append(oracle.one_step_log_loss(snap, act, o_next, eps=1e-4))
        viabilities.append(v_next)
        step_viabilities.append(v_next)
        o, v = o_next, v_next

    spec = world.viability_spec
    g_via = sum(1 for vt in viabilities[: world.horizon] if spec.in_bounds(vt)) / world.horizon
    d_b_steps = sum(spec.tick_margin(vt) for vt in step_viabilities) / world.horizon
    return g_via, d_b_steps, viabilities, losses


def test_class_r_composition_tiers_and_oracle() -> None:
    family = RelationalRewriteFamily()
    disembodied_family = RelationalRewriteFamily(disembodied=True)

    # 1. Disjoint rule signatures between calibration (low) and held-out (medium/high)
    #    and strictly increasing CBOR-zstd L_g across low < medium < high.
    for seed in (7, 42, 99):
        w_low = family.generate("low", seed=seed, horizon=300, lam=0.05)
        w_med = family.generate("medium", seed=seed, horizon=300, lam=0.05)
        w_high = family.generate("high", seed=seed, horizon=300, lam=0.05)

        sig_low = set(w_low.rule_signature)
        sig_med = set(w_med.rule_signature)
        sig_high = set(w_high.rule_signature)
        assert sig_low
        assert sig_med
        assert sig_high
        assert sig_low.isdisjoint(sig_med)
        assert sig_low.isdisjoint(sig_high)
        assert sig_med.isdisjoint(sig_high)

        lg_low = w_low.canonical_ast().description_length_bits()
        lg_med = w_med.canonical_ast().description_length_bits()
        lg_high = w_high.canonical_ast().description_length_bits()
        assert 0 < lg_low < lg_med < lg_high

        # Determinism check
        w_med_repeat = family.generate("medium", seed=seed, horizon=300, lam=0.05)
        assert w_med.canonical_ast().to_cbor() == w_med_repeat.canonical_ast().to_cbor()
        assert w_med.shift_ticks == w_med_repeat.shift_ticks

    # 2. Disembodied k=1 preset: lower_floor B=[0.75, 1.0], rolling accuracy W=20,
    #    initialized outside B at 0.0, d_B == 1.0 at 100% accuracy, 2*max(window, W_v) shift spacing,
    #    and G_via >= 0.90 for LawOracle while random/static <= 0.25.
    for tier in ("low", "medium", "high"):
        w_dis = disembodied_family.generate(tier, seed=42, horizon=400, lam=0.05, window=50)
        assert w_dis.lag_ticks == 0
        assert w_dis.viability_spec == ViabilitySpec(
            bounds=((0.75, 1.0),),
            bound_type="lower_floor",
        )
        assert w_dis.viability_window == 20
        assert w_dis.shift_ticks
        min_gap = 2 * max(50, w_dis.viability_window)
        assert w_dis.shift_ticks[0] >= min_gap
        for a, b in zip(w_dis.shift_ticks, w_dis.shift_ticks[1:]):
            assert b - a >= min_gap
        assert w_dis.shift_ticks[-1] < w_dis.horizon - min_gap

        o0, v0 = w_dis.reset()
        assert o0.shape == (w_dis.obs_dim,)
        assert v0.shape == (1,)
        assert float(v0[0]) == 0.0
        assert not w_dis.viability_spec.in_bounds(v0)

        oracle = w_dis.oracle()
        assert isinstance(oracle, RelationalRewriteOracle)
        g_oracle, d_b_oracle, _viab, losses = _run_episode(
            w_dis,
            lambda w, _o, _v, _t: oracle.oracle_action(w),
        )
        assert g_oracle >= 0.90
        assert d_b_oracle == 1.0
        assert all(math.isfinite(x) and x > 0.0 for x in losses)

        rng = np.random.default_rng(123)
        g_rand, _, _, _ = _run_episode(
            w_dis,
            lambda w, _o, _v, _t: int(rng.integers(0, w.act_alphabet_size or 1)),
        )
        assert g_rand <= 0.25

        g_static, _, _, _ = _run_episode(w_dis, lambda _w, _o, _v, _t: 0)
        assert g_static <= 0.25

    # 3. Homeostatic mode (disembodied=False, interval viability) + Markov 1-step struggle
    #    on medium and high tiers + 2*W shift spacing.
    for tier in ("low", "medium", "high"):
        w_hom = family.generate(tier, seed=17, horizon=300, lam=0.04)
        assert w_hom.viability_spec.bound_type == "interval"
        assert w_hom.viability_window == 50
        min_gap = 2 * w_hom.viability_window
        if w_hom.shift_ticks:
            for a, b in zip(w_hom.shift_ticks, w_hom.shift_ticks[1:]):
                assert b - a >= min_gap
            assert w_hom.shift_ticks[-1] < w_hom.horizon - min_gap

        _, v0 = w_hom.reset()
        assert not w_hom.viability_spec.in_bounds(v0)

        oracle = w_hom.oracle()
        g_oracle, _, _, _ = _run_episode(
            w_hom,
            lambda w, _o, _v, _t: oracle.oracle_action(w),
        )
        assert g_oracle >= 0.90

        g_static, _, _, _ = _run_episode(w_hom, lambda _w, _o, _v, _t: 0)
        assert g_static <= 0.25

    # 4. Tabular 1-step Markov reactive baseline struggles on medium and high tiers.
    for tier in ("medium", "high"):
        w_markov = disembodied_family.generate(tier, seed=42, horizon=240, lam=0.0)
        counts: dict[tuple[int, ...], list[int]] = defaultdict(
            lambda: [0] * (w_markov.act_alphabet_size or 1)
        )
        rng_m = np.random.default_rng(9)

        def markov_policy(w: RelationalRewriteWorld, o: np.ndarray, _v: np.ndarray, _t: int) -> int:
            key = tuple(int(x) for x in o.tolist())
            scores = counts[key]
            best = int(np.argmax(scores)) if max(scores) > 0 else int(rng_m.integers(0, len(scores)))
            return best

        o, v = w_markov.reset()
        hits = 0
        for _t in range(w_markov.horizon):
            key = tuple(int(x) for x in o.tolist())
            act = markov_policy(w_markov, o, v, _t)
            o_next, v_next, info = w_markov.step(act)
            if info["correct"]:
                counts[key][act] += 1
                hits += 1
            o, v = o_next, v_next
        g_markov = hits / w_markov.horizon
        assert g_markov <= 0.40

    # 5. External shift cloning produces monotonic pre-fault oracle log-loss jump.
    base_world = family.generate("medium", seed=55, horizon=300, lam=0.0)
    pre_oracle = base_world.oracle()
    shift_tick = 50
    shifted_low = base_world.clone_with_external_shift(shift_tick=shift_tick, intensity=0.1)
    shifted_high = base_world.clone_with_external_shift(shift_tick=shift_tick, intensity=0.9)

    def mean_post_shift_prefault_loss(w: RelationalRewriteWorld) -> float:
        w.reset()
        base_world.reset()
        pre_oracle.reset()
        total = 0.0
        for t in range(shift_tick + 10):
            snap = w.snapshot()
            act = pre_oracle.oracle_action(w)
            o_next, _v_next, _ = w.step(act)
            loss = pre_oracle.one_step_log_loss(snap, act, o_next, eps=1e-4)
            if t >= shift_tick:
                total += loss
        return total / 10.0

    loss_low = mean_post_shift_prefault_loss(shifted_low)
    loss_high = mean_post_shift_prefault_loss(shifted_high)
    assert math.isfinite(loss_low) and math.isfinite(loss_high)
    assert loss_high > loss_low


def test_class_r_lag_zero_window_shift_spacing_and_step_shifted_flag() -> None:
    hom_family = RelationalRewriteFamily(disembodied=False)
    dis_family = RelationalRewriteFamily(disembodied=True)

    w_hom = hom_family.generate("low", seed=17, horizon=400, lam=0.05, window=50)
    assert w_hom.lag_ticks == 0

    horizon = 500
    window = 50
    w_dis = dis_family.generate("medium", seed=42, horizon=horizon, lam=0.08, window=window)
    assert w_dis.lag_ticks == 0
    assert w_dis.viability_window == 20
    assert w_dis.shift_ticks
    assert w_dis.shift_ticks[0] >= 2 * window
    for a, b in zip(w_dis.shift_ticks, w_dis.shift_ticks[1:]):
        assert b - a >= 2 * window
    assert w_dis.shift_ticks[-1] < horizon - 2 * window

    oracle = w_dis.oracle()
    oracle.reset()
    w_dis.reset()
    reported_shifts: list[int] = []
    for tick in range(1, horizon):
        act = oracle.oracle_action(w_dis)
        _o, _v, info = w_dis.step(act)
        assert "shifted" in info
        assert isinstance(info["shifted"], bool)
        if info["shifted"]:
            reported_shifts.append(tick)
    assert tuple(reported_shifts) == w_dis.shift_ticks

