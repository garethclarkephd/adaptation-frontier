"""TDD tests for SolvabilityGate and channel-wrapped floor baselines (Task 6)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from testbed.channel import ChannelProtocol
from testbed.gate import (
    FAIL_MARKOV_ABOVE_THRESHOLD,
    FAIL_ORACLE_BELOW_THRESHOLD,
    FAIL_QUANTIZATION_BROKEN,
    GateExhaustedError,
    GateReport,
    MarkovOneStepBaseline,
    MemorylessStaticPolicy,
    RejectionRecord,
    SolvabilityGate,
    UniformRandomPolicy,
)
from testbed.rng import SeedStream
from testbed.types import CanonicalWorldAST, TierName, ViabilitySpec, WorldClass
from testbed.worlds.base import LawOracle, WorldBase
from testbed.worlds.class_c import ContinuousControlFamily
from testbed.worlds.class_d import DiscreteAutomataFamily
from testbed.worlds.class_r import RelationalRewriteFamily


class _MarkovSolvableDiscreteOracle(LawOracle):
    def __init__(self) -> None:
        self._channel: ChannelProtocol | None = None
        self._obs_states = ((0, 1), (1, 2), (2, 3), (3, 0))
        self._targets = (0, 2, 4, 1)
        self._idx: int = 0

    def reset(self) -> None:
        self._idx = 0

    def reset_filter(self, channel: ChannelProtocol, seed_stream: SeedStream) -> None:
        self._channel = channel
        self._idx = 0

    def observe_initial(self, enc_obs: np.ndarray, enc_v: np.ndarray) -> None:
        assert self._channel is not None
        dec = tuple(int(x) for x in self._channel.decode_obs(enc_obs).tolist())
        self._idx = self._obs_states.index(dec) if dec in self._obs_states else 0

    def select_channel_action(self) -> np.ndarray | int:
        assert self._channel is not None
        return self._channel.encode_action(self._targets[self._idx])

    def predict_log_loss_and_update(
        self,
        enc_action: np.ndarray | int,
        enc_next_obs: np.ndarray,
        enc_next_v: np.ndarray,
        tick: int,
        eps: float = 1e-4,
    ) -> float:
        assert self._channel is not None
        dec = tuple(int(x) for x in self._channel.decode_obs(enc_next_obs).tolist())
        self._idx = self._obs_states.index(dec) if dec in self._obs_states else 0
        return float(math.log(len(self._obs_states)))

    def oracle_action(self, world: WorldBase) -> int:
        assert isinstance(world, _MarkovSolvableDiscreteWorld)
        return world.current_target_action()

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        return float(-math.log(1.0 - eps))


class _MarkovSolvableDiscreteWorld(WorldBase):
    """Synthetic discrete world where o_t uniquely reveals the optimal 1-step action."""

    world_class: WorldClass = "D"

    def __init__(self, tier: TierName = "medium", seed: int = 0, horizon: int = 300) -> None:
        self.tier: TierName = tier
        self.seed = seed
        self.horizon = horizon
        self.lam = 0.0
        self.lag_ticks = 0
        self.obs_dim = 2
        self.act_dim = 1
        self.obs_alphabet_size = 4
        self.act_alphabet_size = 5
        self.viability_spec = ViabilitySpec(bounds=((-1.0, 1.0),), bound_type="interval")
        self.shift_ticks = ()
        self._rng = SeedStream(seed).child("synthetic_markov_d").numpy_rng()
        self._obs_states = ((0, 1), (1, 2), (2, 3), (3, 0))
        self._targets = (0, 2, 4, 1)
        self._idx = 0
        self._v = 2.0

    def canonical_ast(self) -> CanonicalWorldAST:
        return CanonicalWorldAST(world_class="D", tier=self.tier, params={"seed": self.seed})

    def current_target_action(self) -> int:
        return self._targets[self._idx]

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._rng = SeedStream(self.seed).child("synthetic_markov_d").numpy_rng()
        self._idx = 0
        self._v = 2.0
        return np.array(self._obs_states[self._idx], dtype=np.int64), np.array([self._v])

    def snapshot(self) -> int:
        return self._idx

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        act = int(np.asarray(raw_action).reshape(-1)[0])
        if act == self.current_target_action():
            self._v = 0.0
        else:
            self._v = 2.0
        self._idx = int(self._rng.integers(0, len(self._obs_states)))
        return (
            np.array(self._obs_states[self._idx], dtype=np.int64),
            np.array([self._v], dtype=np.float64),
            {"in_bounds": self.viability_spec.in_bounds([self._v])},
        )

    def oracle(self) -> LawOracle:
        return _MarkovSolvableDiscreteOracle()

    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> WorldBase:
        return self


class _MarkovSolvableContinuousOracle(LawOracle):
    def __init__(self) -> None:
        self._channel: ChannelProtocol | None = None
        self._x_hat = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self._x_hat = np.zeros(2, dtype=np.float64)

    def reset_filter(self, channel: ChannelProtocol, seed_stream: SeedStream) -> None:
        self._channel = channel
        self._x_hat = np.zeros(2, dtype=np.float64)

    def observe_initial(self, enc_obs: np.ndarray, enc_v: np.ndarray) -> None:
        assert self._channel is not None
        self._x_hat = np.asarray(self._channel.decode_obs(enc_obs), dtype=np.float64).reshape(2)

    def select_channel_action(self) -> np.ndarray:
        assert self._channel is not None
        raw_u = np.clip(-0.25 * self._x_hat, -1.0, 1.0)
        return np.asarray(self._channel.encode_action(raw_u), dtype=np.float64)

    def predict_log_loss_and_update(
        self,
        enc_action: np.ndarray | int,
        enc_next_obs: np.ndarray,
        enc_next_v: np.ndarray,
        tick: int,
        eps: float = 1e-4,
    ) -> float:
        assert self._channel is not None
        u_dec = np.clip(
            np.asarray(self._channel.decode_action(enc_action), dtype=np.float64).reshape(2),
            -1.0,
            1.0,
        )
        mu = 0.25 * self._x_hat + u_dec
        obs_dec = np.asarray(self._channel.decode_obs(enc_next_obs), dtype=np.float64).reshape(2)
        diff = obs_dec - mu
        var = max(0.01**2, eps**2)
        self._x_hat = obs_dec
        return float(0.5 * (2.0 * math.log(2.0 * math.pi * var) + float(np.dot(diff, diff)) / var))

    def oracle_action(self, world: WorldBase) -> np.ndarray:
        assert isinstance(world, _MarkovSolvableContinuousWorld)
        return np.clip(-0.25 * world.state, -1.0, 1.0)

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        return 0.1


class _MarkovSolvableContinuousWorld(WorldBase):
    """Synthetic lag-free linear continuous world solvable by 1-step ridge regression."""

    world_class: WorldClass = "C"

    def __init__(self, tier: TierName = "medium", seed: int = 0, horizon: int = 250) -> None:
        self.tier: TierName = tier
        self.seed = seed
        self.horizon = horizon
        self.lam = 0.0
        self.lag_ticks = 1
        self.obs_dim = 2
        self.act_dim = 2
        self.obs_alphabet_size = None
        self.act_alphabet_size = None
        self.viability_spec = ViabilitySpec(
            bounds=((-1.0, 1.0), (-1.0, 1.0)), bound_type="interval"
        )
        self.shift_ticks = ()
        self._rng = SeedStream(seed).child("synthetic_markov_c").numpy_rng()
        self.state = np.array([1.3, -1.3], dtype=np.float64)

    def canonical_ast(self) -> CanonicalWorldAST:
        return CanonicalWorldAST(world_class="C", tier=self.tier, params={"seed": self.seed})

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._rng = SeedStream(self.seed).child("synthetic_markov_c").numpy_rng()
        self.state = np.array([1.3, -1.3], dtype=np.float64)
        return self.state.copy(), self.state.copy()

    def snapshot(self) -> np.ndarray:
        return self.state.copy()

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        act = np.clip(np.asarray(raw_action, dtype=np.float64).reshape(2), -1.0, 1.0)
        noise = self._rng.normal(0.0, 0.01, size=2)
        self.state = 0.25 * self.state + act + noise
        return self.state.copy(), self.state.copy(), {}

    def oracle(self) -> LawOracle:
        return _MarkovSolvableContinuousOracle()

    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> WorldBase:
        return self


class _UnsolvableOracle(LawOracle):
    def __init__(self) -> None:
        self._channel: ChannelProtocol | None = None

    def reset(self) -> None:
        return None

    def reset_filter(self, channel: ChannelProtocol, seed_stream: SeedStream) -> None:
        self._channel = channel

    def observe_initial(self, enc_obs: np.ndarray, enc_v: np.ndarray) -> None:
        assert self._channel is not None
        self._channel.decode_obs(enc_obs)

    def select_channel_action(self) -> np.ndarray:
        assert self._channel is not None
        return np.asarray(
            self._channel.encode_action(np.zeros(self._channel.codec.act_dim, dtype=np.float64)),
            dtype=np.float64,
        )

    def predict_log_loss_and_update(
        self,
        enc_action: np.ndarray | int,
        enc_next_obs: np.ndarray,
        enc_next_v: np.ndarray,
        tick: int,
        eps: float = 1e-4,
    ) -> float:
        assert self._channel is not None
        self._channel.decode_obs(enc_next_obs)
        return 1.0

    def oracle_action(self, world: WorldBase) -> np.ndarray:
        return np.zeros(world.act_dim, dtype=np.float64)

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        return 1.0


class _UnsolvableWorld(WorldBase):
    """Synthetic world whose state stays permanently outside B."""

    world_class: WorldClass = "C"

    def __init__(self, tier: TierName = "low", seed: int = 0, horizon: int = 120) -> None:
        self.tier: TierName = tier
        self.seed = seed
        self.horizon = horizon
        self.lam = 0.0
        self.lag_ticks = 1
        self.obs_dim = 2
        self.act_dim = 2
        self.obs_alphabet_size = None
        self.act_alphabet_size = None
        self.viability_spec = ViabilitySpec(
            bounds=((-1.0, 1.0), (-1.0, 1.0)), bound_type="interval"
        )
        self.shift_ticks = ()
        self._state = np.array([3.0, -3.0], dtype=np.float64)

    def canonical_ast(self) -> CanonicalWorldAST:
        return CanonicalWorldAST(world_class="C", tier=self.tier, params={"seed": self.seed})

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._state = np.array([3.0, -3.0], dtype=np.float64)
        return self._state.copy(), self._state.copy()

    def snapshot(self) -> np.ndarray:
        return self._state.copy()

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return self._state.copy(), self._state.copy(), {}

    def oracle(self) -> LawOracle:
        return _UnsolvableOracle()

    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> WorldBase:
        return self


class _QuantizationBrokenChannel(ChannelProtocol):
    """ChannelProtocol wrapper whose coarse action quantization collapses oracle control."""

    def encode_action(self, raw_action: np.ndarray | int) -> np.ndarray | int:
        enc = super().encode_action(raw_action)
        if isinstance(enc, (int, np.integer)):
            return 0
        # Coarse 1-bit sign collapse in encoded space destroys fine stabilization
        return np.zeros_like(enc)


def test_gate_accepts_nontrivial_and_rejects_trivial_worlds() -> None:
    gate = SolvabilityGate()
    root = SeedStream(2026)

    # 1. Accept valid channel-wrapped worlds across Classes D, C, and R (standard & masked).
    d_family = DiscreteAutomataFamily()
    c_family = ContinuousControlFamily()
    r_family = RelationalRewriteFamily()

    for masked in (True, False):
        for tier in ("low", "medium", "high"):
            w_d, ch_d, rep_d = gate.sample_accepted(
                lambda t, s: d_family.sample(tier=t, seed=s, horizon=300, lam=0.0),
                root.child("accept", "D", str(masked)),
                tier=tier,
                masked_viability=masked,
                max_attempts=20,
            )
            assert isinstance(rep_d, GateReport)
            assert rep_d.accepted is True
            assert rep_d.world_class == "D"
            assert rep_d.masked_viability is masked
            assert ch_d.channel_spec().masked_viability is masked
            assert rep_d.oracle_g_via >= 0.90
            assert rep_d.random_g_via <= 0.25
            assert rep_d.static_g_via <= 0.25
            assert math.isfinite(rep_d.markov_g_via)
            if tier in ("medium", "high"):
                assert rep_d.markov_g_via <= 0.40
            assert w_d.world_class == "D"

            w_c, ch_c, rep_c = gate.sample_accepted(
                lambda t, s: c_family.generate(tier=t, seed=s, horizon=300, lam=0.0),
                root.child("accept", "C", str(masked)),
                tier=tier,
                masked_viability=masked,
                max_attempts=20,
            )
            assert rep_c.accepted is True
            assert rep_c.world_class == "C"
            assert ch_c.channel_spec().masked_viability is masked
            assert rep_c.oracle_g_via >= 0.90
            assert rep_c.random_g_via <= 0.25
            assert rep_c.static_g_via <= 0.25
            assert math.isfinite(rep_c.markov_g_via)
            if tier in ("medium", "high"):
                assert rep_c.markov_g_via <= 0.40
            assert w_c.world_class == "C"

            w_r, ch_r, rep_r = gate.sample_accepted(
                lambda t, s: r_family.generate(tier=t, seed=s, horizon=240, lam=0.0),
                root.child("accept", "R", str(masked)),
                tier=tier,
                masked_viability=masked,
                max_attempts=20,
            )
            assert rep_r.accepted is True
            assert rep_r.world_class == "R"
            assert ch_r.channel_spec().masked_viability is masked
            assert rep_r.oracle_g_via >= 0.90
            assert rep_r.random_g_via <= 0.25
            assert rep_r.static_g_via <= 0.25
            assert math.isfinite(rep_r.markov_g_via)
            if tier in ("medium", "high"):
                assert rep_r.markov_g_via <= 0.40
            assert w_r.world_class == "R"

    # Also verify disembodied Class R (lower_floor k=1) passes in masked and standard modes.
    r_dis = RelationalRewriteFamily(disembodied=True)
    for masked in (True, False):
        _, _, rep_rd = gate.sample_accepted(
            lambda t, s: r_dis.generate(tier=t, seed=s, horizon=200, lam=0.0),
            root.child("accept", "R_dis", str(masked)),
            tier="medium",
            masked_viability=masked,
            max_attempts=20,
        )
        assert rep_rd.accepted is True
        assert rep_rd.oracle_g_via >= 0.90
        assert rep_rd.markov_g_via <= 0.40

    # 2. Reject synthetic 1-step Markov-solvable fixtures (both discrete and continuous).
    rej_gate = SolvabilityGate()
    with pytest.raises(GateExhaustedError) as exc_d:
        rej_gate.sample_accepted(
            lambda t, s: _MarkovSolvableDiscreteWorld(tier=t, seed=s),
            root.child("reject_markov_d"),
            tier="medium",
            masked_viability=True,
            max_attempts=3,
        )
    assert exc_d.value.tier == "medium"
    assert exc_d.value.max_attempts == 3
    assert len(exc_d.value.rejections) == 3
    for rec in exc_d.value.rejections:
        assert isinstance(rec, RejectionRecord)
        assert FAIL_MARKOV_ABOVE_THRESHOLD in rec.failure_codes
        assert rec.markov_g_via > 0.40

    with pytest.raises(GateExhaustedError) as exc_c:
        rej_gate.sample_accepted(
            lambda t, s: _MarkovSolvableContinuousWorld(tier=t, seed=s),
            root.child("reject_markov_c"),
            tier="high",
            masked_viability=True,
            max_attempts=2,
        )
    assert len(exc_c.value.rejections) == 2
    for rec in exc_c.value.rejections:
        assert FAIL_MARKOV_ABOVE_THRESHOLD in rec.failure_codes
        assert rec.markov_g_via > 0.40

    # 3. Reject unsolvable and quantization-broken fixtures with structured failure codes.
    with pytest.raises(GateExhaustedError) as exc_unsolv:
        rej_gate.sample_accepted(
            lambda t, s: _UnsolvableWorld(tier=t, seed=s),
            root.child("reject_unsolvable"),
            tier="low",
            masked_viability=True,
            max_attempts=2,
        )
    assert len(exc_unsolv.value.rejections) == 2
    for rec in exc_unsolv.value.rejections:
        assert FAIL_ORACLE_BELOW_THRESHOLD in rec.failure_codes
        assert rec.oracle_g_via < 0.90

    # Quantization-broken channel: world is solvable raw, but broken ChannelProtocol drops oracle < 0.90.
    valid_c = c_family.generate(tier="medium", seed=17, horizon=300, lam=0.0)
    broken_ch = _QuantizationBrokenChannel.from_world(
        valid_c, root.child("broken_ch"), masked_viability=True
    )
    q_report = rej_gate.evaluate(valid_c, broken_ch, seed_stream=root.child("q_eval"))
    assert q_report.accepted is False
    assert FAIL_ORACLE_BELOW_THRESHOLD in q_report.failure_codes
    assert FAIL_QUANTIZATION_BROKEN in q_report.failure_codes
    assert q_report.oracle_g_via < 0.90

    # 4. Verify per-tier acceptance rate logging and clean termination counts.
    rates = gate.acceptance_rates()
    assert set(rates.keys()) == {"low", "medium", "high"}
    for tier in ("low", "medium", "high"):
        assert 0.0 < rates[tier] <= 1.0

    rej_rates = rej_gate.acceptance_rates()
    assert rej_rates["low"] == 0.0
    assert rej_rates["medium"] == 0.0
    assert rej_rates["high"] == 0.0
    assert rej_gate.tier_stats["low"].attempted == 2
    assert rej_gate.tier_stats["medium"].attempted == 4  # 3 exhausted + 1 direct evaluate
    assert rej_gate.tier_stats["high"].attempted == 2
    assert len(rej_gate.rejection_log) == 8


def test_floor_baselines_determinism_and_channel_contract() -> None:
    root = SeedStream(77)
    c_world = ContinuousControlFamily().generate(tier="low", seed=17, horizon=200, lam=0.0)
    c_ch = ChannelProtocol.from_world(c_world, root.child("c_ch"), masked_viability=True)
    spec_c = c_ch.channel_spec()

    # MemorylessStaticPolicy: 64 deterministic candidates including exact zero vector
    cands_1 = MemorylessStaticPolicy.candidates(spec_c)
    cands_2 = MemorylessStaticPolicy.candidates(spec_c)
    assert len(cands_1) == 64
    for a, b in zip(cands_1, cands_2):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(cands_1[0], np.zeros(spec_c.act_dim, dtype=np.float64))

    # UniformRandomPolicy: respects ChannelSpec action bounds & determinism
    rand_a = UniformRandomPolicy(spec_c, root.child("rand"))
    rand_b = UniformRandomPolicy(spec_c, root.child("rand"))
    o_c, v_c = c_world.reset()
    enc_o_c, enc_v_c, _ = c_ch.encode_obs(o_c, v_c)
    act_a = rand_a.select_action(enc_o_c, enc_v_c)
    act_b = rand_b.select_action(enc_o_c, enc_v_c)
    np.testing.assert_array_equal(act_a, act_b)
    assert act_a.shape == (spec_c.act_dim,)
    assert np.all((act_a >= -1.0) & (act_a <= 1.0))

    # MarkovOneStepBaseline supports both ridge and knn on Class C
    mk_knn = MarkovOneStepBaseline(spec_c, root.child("knn"), continuous_method="knn")
    g_knn = SolvabilityGate.rollout_policy(c_world, c_ch, mk_knn)
    assert 0.0 <= g_knn <= 0.40


class _LossyObsChannel(ChannelProtocol):
    """ChannelProtocol with coarse 1-bit observation quantization destroying fidelity."""

    def encode_obs(self, raw_obs, raw_viability):
        enc_o, enc_v, stream_bytes = super().encode_obs(raw_obs, raw_viability)
        if self.codec.obs_alphabet_size is None:
            corrupted = np.sign(enc_o).astype(np.float16)
            return corrupted, enc_v, stream_bytes
        corrupted = np.zeros_like(enc_o)
        return corrupted, enc_v, stream_bytes


class _CorruptedMaskedViabilityFlagChannel(ChannelProtocol):
    """ChannelProtocol emitting inverted 1-bit masked viability flag."""

    def encode_obs(self, raw_obs, raw_viability):
        enc_o, enc_v, stream_bytes = super().encode_obs(raw_obs, raw_viability)
        flipped_v = np.array([0.0 if float(enc_v[0]) > 0.5 else 1.0], dtype=np.float64)
        return enc_o, flipped_v, stream_bytes


def test_gate_rejects_corrupted_and_lossy_channel_protocols() -> None:
    root = SeedStream(20260)
    gate = SolvabilityGate()

    # 1. Non-orthogonal Q_obs on Class C must FAIL SolvabilityGate
    w_c = ContinuousControlFamily().generate(tier="low", seed=17, horizon=250, lam=0.0)
    ch_non_orth = ChannelProtocol.from_world(w_c, root.child("non_orth"), masked_viability=True)
    assert ch_non_orth.codec.q_obs is not None
    ch_non_orth.codec.q_obs = ch_non_orth.codec.q_obs.copy()
    ch_non_orth.codec.q_obs[0, :] += 0.5
    rep_non_orth = gate.evaluate(w_c, ch_non_orth, seed_stream=root.child("eval_non_orth"))
    assert rep_non_orth.accepted is False
    assert FAIL_QUANTIZATION_BROKEN in rep_non_orth.failure_codes
    assert FAIL_ORACLE_BELOW_THRESHOLD in rep_non_orth.failure_codes

    # 2. Lossy observation quantization on Class C must FAIL SolvabilityGate
    ch_lossy_c = _LossyObsChannel.from_world(w_c, root.child("lossy_c"), masked_viability=True)
    rep_lossy_c = gate.evaluate(w_c, ch_lossy_c, seed_stream=root.child("eval_lossy_c"))
    assert rep_lossy_c.accepted is False
    assert FAIL_QUANTIZATION_BROKEN in rep_lossy_c.failure_codes

    # 3. Corrupted discrete observation encoding on Class D must FAIL SolvabilityGate
    w_d = DiscreteAutomataFamily.sample(tier="low", seed=11, horizon=250, lam=0.0)
    ch_lossy_d = _LossyObsChannel.from_world(w_d, root.child("lossy_d"), masked_viability=True)
    rep_lossy_d = gate.evaluate(w_d, ch_lossy_d, seed_stream=root.child("eval_lossy_d"))
    assert rep_lossy_d.accepted is False
    assert FAIL_QUANTIZATION_BROKEN in rep_lossy_d.failure_codes

    # 4. Corrupted discrete bijection (non-bijective pi_obs) must FAIL SolvabilityGate
    ch_bad_bij = ChannelProtocol.from_world(w_d, root.child("bad_bij"), masked_viability=True)
    assert ch_bad_bij.codec.pi_obs is not None
    ch_bad_bij.codec.pi_obs = np.zeros_like(ch_bad_bij.codec.pi_obs)
    rep_bad_bij = gate.evaluate(w_d, ch_bad_bij, seed_stream=root.child("eval_bad_bij"))
    assert rep_bad_bij.accepted is False
    assert FAIL_QUANTIZATION_BROKEN in rep_bad_bij.failure_codes

    # 5. Corrupted masked viability flag must FAIL SolvabilityGate
    ch_bad_flag = _CorruptedMaskedViabilityFlagChannel.from_world(
        w_d, root.child("bad_flag"), masked_viability=True
    )
    rep_bad_flag = gate.evaluate(w_d, ch_bad_flag, seed_stream=root.child("eval_bad_flag"))
    assert rep_bad_flag.accepted is False
    assert FAIL_QUANTIZATION_BROKEN in rep_bad_flag.failure_codes


def test_gate_and_diagnostic_oracle_strictly_channel_filtered() -> None:
    from testbed.reference_agents import DiagnosticLawOracle, get_reference_agent
    from testbed.types import S0Archive

    root = SeedStream(20261225)
    worlds = [
        DiscreteAutomataFamily.sample(tier="medium", seed=42, horizon=220, lam=0.0, window=50),
        ContinuousControlFamily().generate(tier="medium", seed=17, horizon=220, lam=0.0, window=50),
        RelationalRewriteFamily().generate(tier="medium", seed=42, horizon=220, lam=0.0, window=50),
    ]

    for w in worlds:
        ch = ChannelProtocol.from_world(w, root.child("ch", w.world_class), masked_viability=True)
        orig_oracle = w.oracle

        def _non_peeking_oracle(fn=orig_oracle):
            orc = fn()

            def _forbid(*_args, **_kwargs):
                raise AssertionError("Live world oracle_action() peek detected!")

            orc.oracle_action = _forbid  # type: ignore[method-assign]
            return orc

        w.oracle = _non_peeking_oracle  # type: ignore[method-assign]
        g_gate = SolvabilityGate.rollout_oracle(w, ch)
        assert g_gate >= 0.90, f"{w.world_class} gate filtered oracle G_via={g_gate:.3f}"

        diag_res = DiagnosticLawOracle.evaluate(w, ch, window=50)
        assert diag_res.g_via >= 0.90, f"{w.world_class} diagnostic filtered oracle G_via={diag_res.g_via:.3f}"

    # Verify Mezzadri Q invariance with channel-filtered particle filter on Class C
    w_c = ContinuousControlFamily().generate(tier="medium", seed=17, horizon=220, lam=0.0, window=50)
    ar2 = DiagnosticLawOracle.check_mezzadri_q_invariance(
        w_c, root.child("ar2"), masked_viability=True, n_rotations=3, window=50
    )
    assert ar2["passed"] is True
    assert min(ar2["oracle_g_via_rotations"]) >= 0.90
    assert ar2["max_g_via_spread"] <= 0.05

    # Verify ref_markov_1step handles extended discrete masked alphabet (|O| + 256 == 272)
    w_d_hi = DiscreteAutomataFamily.sample(tier="high", seed=11, horizon=80, lam=0.0, window=20)
    ch_d_hi = ChannelProtocol.from_world(w_d_hi, root.child("mk_hi"), masked_viability=True)
    spec_hi = ch_d_hi.channel_spec()
    assert spec_hi.obs_alphabet_size == 16 + 256
    bundle = get_reference_agent("ref_markov_1step")
    files = S0Archive.unpack(bundle.archive.archive_bytes)
    ns: dict[str, Any] = {}
    exec(files["agent.py"].decode("utf-8"), ns)
    st = ns["init"](files, spec_hi)
    o_cur, v_cur = w_d_hi.reset()
    enc_o, enc_v, _ = ch_d_hi.encode_obs(o_cur, v_cur)
    for _ in range(30):
        act, st = ns["step"](st, enc_o, enc_v, None)
        assert 0 <= int(act) < int(spec_hi.act_alphabet_size or 8)
        o_cur, v_cur, _ = w_d_hi.step(ch_d_hi.decode_action(int(act)))
        enc_o, enc_v, _ = ch_d_hi.encode_obs(o_cur, v_cur)


