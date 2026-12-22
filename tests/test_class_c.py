"""TDD tests for Class C Continuous Dynamical Control world generator."""

from __future__ import annotations

import numpy as np
import pytest

from testbed.rng import SeedStream
from testbed.worlds.class_c import (
    ContinuousControlFamily,
    ContinuousControlOracle,
    ContinuousControlWorld,
)


def _rollout_g_via(world: ContinuousControlWorld, policy_fn) -> float:
    _, v_0 = world.reset()
    hits = int(world.viability_spec.in_bounds(v_0))
    for t in range(world.horizon - 1):
        action = policy_fn(world, t)
        _, v_next, _ = world.step(action)
        hits += int(world.viability_spec.in_bounds(v_next))
    return hits / world.horizon


def test_class_c_lag_viability_and_oracle() -> None:
    family = ContinuousControlFamily()
    tiers = ("low", "medium", "high")
    lg_by_tier: dict[str, int] = {}
    window = 50
    horizon = 400

    for tier in tiers:
        world = family.generate(tier=tier, seed=17, horizon=horizon, lam=0.02)
        assert isinstance(world, ContinuousControlWorld)
        assert world.world_class == "C"
        assert world.obs_alphabet_size is None
        assert world.act_alphabet_size is None
        assert world.viability_spec.bound_type == "interval"
        assert world.lag_ticks >= 1

        # 1. Verify non-diagonal coupled dynamics matrices.
        reg = world.regime_at(0)
        off_a = np.linalg.norm(reg.A - np.diag(np.diag(reg.A)))
        off_w = np.linalg.norm(reg.W - np.diag(np.diag(reg.W)))
        assert off_a > 0.1
        assert off_w > 0.05
        # B is rectangular (obs_dim x act_dim); ensure multi-row coupling per actuator.
        assert np.all(np.count_nonzero(np.abs(reg.B) > 1e-6, axis=0) >= 2)

        # 2. Verify shift spacing >= 2*W and zero shifts in final 2*W ticks.
        shifts = world.shift_ticks
        assert len(shifts) >= 1
        for i in range(len(shifts) - 1):
            assert shifts[i + 1] - shifts[i] >= 2 * window
        for s in shifts:
            assert s >= 2 * window
            assert s <= horizon - 2 * window - 1

        # 3. Record CBOR-zstd L_g.
        lg_by_tier[tier] = world.canonical_ast().description_length_bits()

        # 4. Verify outside-B start and nonzero observation-to-action lag (AR-1).
        _, v_0 = world.reset()
        assert not world.viability_spec.in_bounds(v_0)

        w_a = family.generate(tier=tier, seed=17, horizon=horizon, lam=0.02)
        w_b = family.generate(tier=tier, seed=17, horizon=horizon, lam=0.02)
        w_a.reset()
        w_b.reset()
        u_a = np.ones(world.act_dim, dtype=np.float64)
        u_b = -np.ones(world.act_dim, dtype=np.float64)
        o_a1, _, _ = w_a.step(u_a)
        o_b1, _, _ = w_b.step(u_b)
        # Because lag_ticks >= 1, tick-0 action cannot affect o_1.
        np.testing.assert_allclose(o_a1, o_b1, atol=1e-12)
        # Advance lag_ticks more steps with zero action; action u_a vs u_b must diverge o_{lag+1}.
        o_a_late, o_b_late = o_a1, o_b1
        zeros = np.zeros(world.act_dim, dtype=np.float64)
        for _ in range(world.lag_ticks):
            o_a_late, _, _ = w_a.step(zeros)
            o_b_late, _, _ = w_b.step(zeros)
        assert float(np.linalg.norm(o_a_late - o_b_late)) > 0.1

        # 5. Verify LawOracle achieves G_via >= 0.90 and finite Gaussian one_step_log_loss().
        oracle = world.oracle()
        assert isinstance(oracle, ContinuousControlOracle)
        oracle.reset()
        _, v_cur = world.reset()
        hits = int(world.viability_spec.in_bounds(v_cur))
        losses: list[float] = []
        for _ in range(horizon - 1):
            snap = world.snapshot()
            act = oracle.oracle_action(world)
            o_next, v_next, _ = world.step(act)
            loss = oracle.one_step_log_loss(snap, act, o_next)
            assert np.isfinite(loss)
            losses.append(loss)
            hits += int(world.viability_spec.in_bounds(v_next))
        g_via_oracle = hits / horizon
        assert g_via_oracle >= 0.90, f"{tier} oracle G_via={g_via_oracle:.3f}"
        assert len(losses) == horizon - 1

        # 6. Verify divergence / <= 0.25 under zero and random control.
        w_zero = family.generate(tier=tier, seed=17, horizon=horizon, lam=0.0)
        g_zero = _rollout_g_via(w_zero, lambda w, _t: np.zeros(w.act_dim, dtype=np.float64))
        assert g_zero <= 0.25, f"{tier} zero control G_via={g_zero:.3f}"

        rng = SeedStream(999).child(tier).numpy_rng()
        w_rand = family.generate(tier=tier, seed=17, horizon=horizon, lam=0.0)
        g_rand = _rollout_g_via(w_rand, lambda w, _t: rng.uniform(-1.0, 1.0, size=w.act_dim))
        assert g_rand <= 0.25, f"{tier} random control G_via={g_rand:.3f}"

    assert lg_by_tier["low"] < lg_by_tier["medium"] < lg_by_tier["high"]


def test_class_c_determinism_and_external_shift_scaling() -> None:
    family = ContinuousControlFamily()
    w1 = family.generate(tier="medium", seed=42, horizon=400, lam=0.0)
    w2 = family.generate(tier="medium", seed=42, horizon=400, lam=0.0)
    assert w1.canonical_ast().description_length_bits() == w2.canonical_ast().description_length_bits()

    o1, v1 = w1.reset()
    o2, v2 = w2.reset()
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(v1, v2)

    oracle1 = w1.oracle()
    oracle2 = w2.oracle()
    oracle1.reset()
    oracle2.reset()
    for _ in range(30):
        a1 = oracle1.oracle_action(w1)
        a2 = oracle2.oracle_action(w2)
        np.testing.assert_array_equal(a1, a2)
        no1, nv1, _ = w1.step(a1)
        no2, nv2, _ = w2.step(a2)
        np.testing.assert_array_equal(no1, no2)
        np.testing.assert_array_equal(nv1, nv2)

    # External shift: pre-shift trajectory is identical, post-shift delta log-loss scales monotonically.
    shift_tick = 200
    base = family.generate(tier="medium", seed=42, horizon=400, lam=0.0)
    base_oracle = base.oracle()

    deltas: list[float] = []
    for intensity in (0.1, 0.5, 1.5):
        shifted = base.clone_with_external_shift(shift_tick=shift_tick, intensity=intensity)
        base.reset()
        shifted.reset()
        base_oracle.reset()
        pre_losses: list[float] = []
        post_losses: list[float] = []
        for t in range(shift_tick + 10):
            snap = shifted.snapshot()
            act = base_oracle.oracle_action(shifted)
            o_next, _, _ = shifted.step(act)
            if t == shift_tick - 1:
                o_base, _, _ = base.step(act)
                np.testing.assert_allclose(o_next, o_base, atol=1e-12)
            else:
                base.step(act)
            loss = base_oracle.one_step_log_loss(snap, act, o_next)
            if shift_tick - 10 <= t < shift_tick:
                pre_losses.append(loss)
            elif shift_tick <= t < shift_tick + 10:
                post_losses.append(loss)
        deltas.append(float(np.mean(post_losses) - np.mean(pre_losses)))

    assert deltas[0] > 0.0
    assert deltas[0] < deltas[1] < deltas[2]


def test_class_c_lag_defeats_naive_one_step_markov_on_medium_high() -> None:
    family = ContinuousControlFamily()
    for tier in ("medium", "high"):
        world = family.generate(tier=tier, seed=23, horizon=400, lam=0.0)
        o_t, v_t = world.reset()
        hits = int(world.viability_spec.in_bounds(v_t))
        rng = SeedStream(77).child(tier).numpy_rng()

        # Simple online 1-step ridge regressor predicting delta_o from [o_t, a_t, 1].
        feat_dim = world.obs_dim + world.act_dim + 1
        xtx = 1.0 * np.eye(feat_dim, dtype=np.float64)
        xty = np.zeros((feat_dim, world.obs_dim), dtype=np.float64)
        for t in range(world.horizon - 1):
            if t < 15:
                act = rng.uniform(-1.0, 1.0, size=world.act_dim)
            else:
                weights = np.linalg.solve(xtx, xty)
                # Pick action minimizing predicted next-state norm.
                w_a = weights[world.obs_dim : world.obs_dim + world.act_dim, :]
                bias = weights[-1, :] + o_t + o_t @ weights[: world.obs_dim, :]
                act = np.clip(-np.linalg.pinv(w_a.T) @ bias, -1.0, 1.0)
            o_next, v_next, _ = world.step(act)
            hits += int(world.viability_spec.in_bounds(v_next))
            feat = np.concatenate([o_t, act, [1.0]])
            xtx += np.outer(feat, feat)
            xty += np.outer(feat, o_next - o_t)
            o_t = o_next
        g_markov = hits / world.horizon
        assert g_markov <= 0.40, f"{tier} 1-step Markov G_via={g_markov:.3f}"


def test_class_c_generate_window_and_step_shifted_flag() -> None:
    family = ContinuousControlFamily()
    horizon = 400
    window = 30
    world = family.generate(tier="low", seed=17, horizon=horizon, lam=0.05, window=window)
    assert world.shift_ticks
    assert world.shift_ticks[0] >= 2 * window
    for a, b in zip(world.shift_ticks, world.shift_ticks[1:]):
        assert b - a >= 2 * window
    assert world.shift_ticks[-1] < horizon - 2 * window

    oracle = world.oracle()
    oracle.reset()
    world.reset()
    reported_shifts: list[int] = []
    for tick in range(1, horizon):
        act = oracle.oracle_action(world)
        _o, _v, info = world.step(act)
        assert "shifted" in info
        assert isinstance(info["shifted"], bool)
        if info["shifted"]:
            reported_shifts.append(tick)
    assert tuple(reported_shifts) == world.shift_ticks


def test_class_c_explicit_v_range_and_particle_filtered_oracle() -> None:
    import math
    from testbed.channel import ChannelProtocol

    class _SignCollapsedObsChannel(ChannelProtocol):
        def encode_obs(self, raw_obs, raw_viability):
            enc_o, enc_v, stream = super().encode_obs(raw_obs, raw_viability)
            return np.sign(enc_o).astype(np.float16), enc_v, stream

    family = ContinuousControlFamily()
    root = SeedStream(20261223)

    for tier in ("low", "medium", "high"):
        world = family.generate(tier=tier, seed=17, horizon=300, lam=0.02, window=50)
        assert world.viability_spec.v_range is not None
        _, v0 = world.reset()
        for j, (vr_lo, vr_hi) in enumerate(world.viability_spec.v_range):
            b_lo, b_hi = world.viability_spec.bounds[j]
            assert vr_lo <= b_lo < b_hi <= vr_hi
            assert vr_lo <= float(v0[j]) <= vr_hi

        for masked in (True, False):
            ch = ChannelProtocol.from_world(
                world, root.child("ch", tier, str(masked)), masked_viability=masked
            )
            spec = ch.channel_spec()
            assert not hasattr(spec, "v_range")

            def _run_pf_episode(stream: SeedStream) -> tuple[float, list[float]]:
                oracle = world.oracle()
                assert oracle.num_particles == 128

                def _forbid_peek(*_args, **_kwargs):
                    raise AssertionError("oracle_action(world) must not be called in filtered mode")

                oracle.oracle_action = _forbid_peek  # type: ignore[method-assign]
                oracle.reset_filter(ch, stream)
                o_cur, v_cur = world.reset()
                enc_o, enc_v, _ = ch.encode_obs(o_cur, v_cur)
                oracle.observe_initial(enc_o, enc_v)
                hits = int(world.viability_spec.in_bounds(v_cur))
                losses: list[float] = []
                for tick in range(world.horizon - 1):
                    enc_act = oracle.select_channel_action()
                    dec_act = ch.decode_action(enc_act)
                    o_next, v_next, _ = world.step(dec_act)
                    enc_o_next, enc_v_next, _ = ch.encode_obs(o_next, v_next)
                    nll = oracle.predict_log_loss_and_update(
                        enc_act, enc_o_next, enc_v_next, tick=tick, eps=1e-4
                    )
                    assert math.isfinite(nll)
                    losses.append(nll)
                    hits += int(world.viability_spec.in_bounds(v_next))
                return hits / world.horizon, losses

            g1, l1 = _run_pf_episode(root.child("pf", tier, str(masked)))
            g2, l2 = _run_pf_episode(root.child("pf", tier, str(masked)))
            assert g1 == g2
            np.testing.assert_allclose(l1, l2, atol=1e-12)
            assert g1 >= 0.90, f"Class C {tier} masked={masked} PF G_via={g1:.3f}"

    # Extreme quantization destroying observability must cause particle filter to lose lock (< 0.90)
    w_dead = family.generate(tier="medium", seed=17, horizon=250, lam=0.0, window=50)
    ch_dead = _SignCollapsedObsChannel.from_world(w_dead, root.child("dead_c"), masked_viability=True)
    orc_dead = w_dead.oracle()
    orc_dead.reset_filter(ch_dead, root.child("dead_c_pf"))
    o_d, v_d = w_dead.reset()
    enc_od, enc_vd, _ = ch_dead.encode_obs(o_d, v_d)
    orc_dead.observe_initial(enc_od, enc_vd)
    dead_hits = int(w_dead.viability_spec.in_bounds(v_d))
    for tick in range(w_dead.horizon - 1):
        enc_act = orc_dead.select_channel_action()
        o_n, v_n, _ = w_dead.step(ch_dead.decode_action(enc_act))
        enc_on, enc_vn, _ = ch_dead.encode_obs(o_n, v_n)
        nll = orc_dead.predict_log_loss_and_update(enc_act, enc_on, enc_vn, tick=tick)
        assert math.isfinite(nll)
        dead_hits += int(w_dead.viability_spec.in_bounds(v_n))
    assert dead_hits / w_dead.horizon < 0.90


