"""Class C: Continuous Dynamical Control world generator and LawOracle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from testbed.rng import SeedStream
from testbed.types import CanonicalWorldAST, TierName, ViabilitySpec, WorldClass
from testbed.worlds.base import LawOracle, WorldBase, schedule_shifts

_ACTION_LIMIT = 1.0
_SHIFT_WINDOW = 50


@dataclass(frozen=True)
class _TierConfig:
    half_dim: int
    lag_ticks: int
    noise_std: float
    unstab_gain: float
    ctrl_gain: float
    bound_base: float


_TIER_CONFIGS: dict[TierName, _TierConfig] = {
    "low": _TierConfig(
        half_dim=2,
        lag_ticks=1,
        noise_std=0.025,
        unstab_gain=0.13,
        ctrl_gain=1.50,
        bound_base=1.25,
    ),
    "medium": _TierConfig(
        half_dim=3,
        lag_ticks=2,
        noise_std=0.030,
        unstab_gain=0.12,
        ctrl_gain=1.85,
        bound_base=1.25,
    ),
    "high": _TierConfig(
        half_dim=4,
        lag_ticks=3,
        noise_std=0.035,
        unstab_gain=0.11,
        ctrl_gain=2.20,
        bound_base=1.25,
    ),
}


@dataclass(frozen=True)
class ContinuousRegime:
    """Immutable dynamics parameters for a single stationary Class C regime."""

    A: np.ndarray
    W: np.ndarray
    B: np.ndarray
    drift: np.ndarray
    noise_std: float


@dataclass(frozen=True)
class ContinuousSnapshot:
    """Immutable pre-step state snapshot for exact oracle one-step log-loss."""

    tick: int
    state: np.ndarray
    lag_buffer: tuple[np.ndarray, ...]


def _haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Generate a Mezzadri-sign-normalized Haar-uniform orthogonal matrix in O(dim)."""
    mat = rng.normal(0.0, 1.0, size=(dim, dim))
    q, r = np.linalg.qr(mat)
    diag_signs = np.sign(np.diag(r))
    diag_signs[diag_signs == 0.0] = 1.0
    return q * diag_signs[None, :]


def _solve_discrete_lqr_value(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    q_cost: np.ndarray,
    r_cost: np.ndarray,
    iters: int = 80,
) -> np.ndarray:
    """Compute steady-state DARE cost-to-go matrix P via fixed-point Riccati iteration."""
    p = q_cost.copy()
    for _ in range(iters):
        bt_p = b_mat.T @ p
        gain_inv_rhs = bt_p @ a_mat
        gram = r_cost + bt_p @ b_mat
        k_term = np.linalg.solve(gram, gain_inv_rhs)
        p_next = q_cost + a_mat.T @ p @ a_mat - gain_inv_rhs.T @ k_term
        p_next = 0.5 * (p_next + p_next.T)
        if np.max(np.abs(p_next - p)) < 1e-10:
            p = p_next
            break
        p = p_next
    return p


def _sample_regime(
    rng: np.random.Generator,
    cfg: _TierConfig,
    basis: np.ndarray,
) -> ContinuousRegime:
    """Sample a coupled non-diagonal unstable inertial regime in rotated basis."""
    m = cfg.half_dim
    d = 2 * m
    dt = 0.32

    skew_q = rng.normal(0.0, 0.04, size=(m, m))
    skew_q = 0.5 * (skew_q - skew_q.T)
    a_qq = np.eye(m, dtype=np.float64) + skew_q

    m_qp = rng.normal(0.0, 0.12, size=(m, m))
    np.fill_diagonal(m_qp, 0.0)
    a_qp = dt * (np.eye(m, dtype=np.float64) + m_qp)

    m_pq = rng.normal(0.0, 0.04, size=(m, m))
    a_pq = cfg.unstab_gain * np.eye(m, dtype=np.float64) + m_pq

    m_pp = rng.normal(0.0, 0.06, size=(m, m))
    a_pp = 0.90 * np.eye(m, dtype=np.float64) + m_pp

    a_in = np.block([[a_qq, a_qp], [a_pq, a_pp]])
    max_eig = float(np.max(np.abs(np.linalg.eigvals(a_in))))
    if max_eig > 1.16:
        a_in = a_in * (1.14 / max_eig)
    elif max_eig < 1.08:
        a_in = a_in * (1.10 / max(max_eig, 1e-6))
    a_mat = basis @ a_in @ basis.T

    w_in = rng.normal(0.0, 0.18 / math.sqrt(d), size=(d, d))
    w_mat = basis @ w_in @ basis.T

    b_mix = _haar_orthogonal(rng, m)
    b_p = cfg.ctrl_gain * b_mix
    b_q = 0.25 * dt * b_p
    b_in = np.vstack([b_q, b_p])
    b_mat = basis @ b_in

    drift_q = rng.uniform(-0.04, 0.04, size=m)
    drift_p = rng.uniform(-0.14, 0.14, size=m)
    drift = basis @ np.concatenate([drift_q, drift_p])

    return ContinuousRegime(
        A=np.ascontiguousarray(a_mat, dtype=np.float64),
        W=np.ascontiguousarray(w_mat, dtype=np.float64),
        B=np.ascontiguousarray(b_mat, dtype=np.float64),
        drift=np.ascontiguousarray(drift, dtype=np.float64),
        noise_std=cfg.noise_std,
    )


def _regime_to_dict(reg: ContinuousRegime) -> dict[str, Any]:
    return {
        "A": reg.A.tolist(),
        "W": reg.W.tolist(),
        "B": reg.B.tolist(),
        "drift": reg.drift.tolist(),
        "noise_std": float(reg.noise_std),
    }


class ContinuousControlOracle(LawOracle):
    """Privileged predictive LQR controller and raw d-dim Gaussian log-loss evaluator."""

    def __init__(self, world: ContinuousControlWorld) -> None:
        self._world = world
        self._action_history: dict[int, np.ndarray] = {}
        self._riccati_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def reset(self) -> None:
        self._action_history.clear()

    def _cost_to_go(self, regime_idx: int, reg: ContinuousRegime) -> tuple[np.ndarray, np.ndarray]:
        cached = self._riccati_cache.get(regime_idx)
        if cached is not None:
            return cached
        d = self._world.obs_dim
        act_d = self._world.act_dim
        a_lin = reg.A + reg.W
        q_cost = np.eye(d, dtype=np.float64)
        r_cost = 0.03 * np.eye(act_d, dtype=np.float64)
        p_mat = _solve_discrete_lqr_value(a_lin, reg.B, q_cost, r_cost)
        self._riccati_cache[regime_idx] = (p_mat, r_cost)
        return p_mat, r_cost

    def oracle_action(
        self,
        world: WorldBase,
        obs_override: np.ndarray | None = None,
    ) -> np.ndarray:
        if not isinstance(world, ContinuousControlWorld):
            raise TypeError(f"Expected ContinuousControlWorld, got {type(world).__name__}")
        tick = world._tick
        lag = self._world.lag_ticks
        x_hat = (
            np.asarray(obs_override, dtype=np.float64).reshape(self._world.obs_dim).copy()
            if obs_override is not None
            else world._state.copy()
        )
        for offset in range(lag):
            u_pending = world._lag_buffer[offset]
            reg_step = self._world.regime_at(tick + offset)
            x_hat = (
                reg_step.A @ x_hat
                + np.tanh(reg_step.W @ x_hat)
                + reg_step.B @ u_pending
                + reg_step.drift
            )

        eff_tick = tick + lag
        reg_idx = self._world.regime_index_at(eff_tick)
        reg_eff = self._world.regime_at(eff_tick)
        p_mat, r_cost = self._cost_to_go(reg_idx, reg_eff)
        f_hat = reg_eff.A @ x_hat + np.tanh(reg_eff.W @ x_hat) + reg_eff.drift
        bt_p = reg_eff.B.T @ p_mat
        gram = r_cost + bt_p @ reg_eff.B
        u_opt = -np.linalg.solve(gram, bt_p @ f_hat)
        return np.clip(u_opt, -_ACTION_LIMIT, _ACTION_LIMIT).astype(np.float64, copy=False)

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        if not isinstance(world_snapshot, ContinuousSnapshot):
            raise TypeError(f"Expected ContinuousSnapshot, got {type(world_snapshot).__name__}")
        if world_snapshot.tick == 0:
            self._action_history.clear()

        u_cur = np.clip(
            np.asarray(raw_action, dtype=np.float64).reshape(self._world.act_dim),
            -_ACTION_LIMIT,
            _ACTION_LIMIT,
        )
        self._action_history[world_snapshot.tick] = u_cur

        u_applied = self._action_history.get(
            world_snapshot.tick - self._world.lag_ticks,
            world_snapshot.lag_buffer[0],
        )
        reg = self._world.regime_at(world_snapshot.tick)
        mu = (
            reg.A @ world_snapshot.state
            + np.tanh(reg.W @ world_snapshot.state)
            + reg.B @ u_applied
            + reg.drift
        )
        diff = np.asarray(next_obs_raw, dtype=np.float64) - mu
        var = max(float(reg.noise_std ** 2), float(eps) ** 2, 1e-12)
        d = float(self._world.obs_dim)
        return 0.5 * (d * math.log(2.0 * math.pi * var) + float(np.dot(diff, diff)) / var)


class ContinuousControlWorld(WorldBase):
    """Coupled nonlinear difference system with inertia, delay, and regime shifts."""

    world_class: WorldClass = "C"

    def __init__(
        self,
        tier: TierName,
        seed: int,
        horizon: int,
        lam: float,
        lag_ticks: int,
        obs_dim: int,
        act_dim: int,
        viability_spec: ViabilitySpec,
        shift_ticks: tuple[int, ...],
        regimes: tuple[ContinuousRegime, ...],
        x0: np.ndarray,
        ext_delta_a: np.ndarray,
        ext_delta_drift: np.ndarray,
        external_shift_tick: int | None = None,
        external_shift_intensity: float = 0.0,
        window: int = _SHIFT_WINDOW,
    ) -> None:
        if lag_ticks < 1:
            raise ValueError(f"Class C requires lag_ticks >= 1 (AR-1), got {lag_ticks}")
        self.tier = tier
        self.seed = seed
        self.horizon = horizon
        self.lam = lam
        self.window = int(window)
        self.lag_ticks = lag_ticks
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.obs_alphabet_size = None
        self.act_alphabet_size = None
        self.viability_spec = viability_spec
        self.shift_ticks = shift_ticks
        self._shift_set: frozenset[int] = frozenset(shift_ticks)

        self._regimes = regimes
        self._x0 = x0.copy()
        self._ext_delta_a = ext_delta_a.copy()
        self._ext_delta_drift = ext_delta_drift.copy()
        self._external_shift_tick = external_shift_tick
        self._external_shift_intensity = float(external_shift_intensity)
        self._external_regime_cache: dict[int, ContinuousRegime] = {}

        self._state = self._x0.copy()
        self._lag_buffer: list[np.ndarray] = [
            np.zeros(self.act_dim, dtype=np.float64) for _ in range(self.lag_ticks)
        ]
        self._tick = 0
        self._noise_rng = SeedStream(self.seed).child("class_c", "noise", self.tier).numpy_rng()

    def regime_index_at(self, tick: int) -> int:
        idx = 0
        for s_tick in self.shift_ticks:
            if tick >= s_tick:
                idx += 1
            else:
                break
        if self._external_shift_tick is not None and tick >= self._external_shift_tick:
            return idx + len(self._regimes)
        return idx

    def regime_at(self, tick: int) -> ContinuousRegime:
        base_idx = 0
        for s_tick in self.shift_ticks:
            if tick >= s_tick:
                base_idx += 1
            else:
                break
        base_reg = self._regimes[base_idx]
        if (
            self._external_shift_tick is None
            or tick < self._external_shift_tick
            or self._external_shift_intensity <= 0.0
        ):
            return base_reg

        cached = self._external_regime_cache.get(base_idx)
        if cached is not None:
            return cached

        intensity = self._external_shift_intensity
        # Bounded matrix scale prevents numerical overflow while drift scales linearly.
        a_scale = 0.03 * intensity / (1.0 + 0.1 * intensity)
        drift_scale = 0.15 * intensity
        perturbed = ContinuousRegime(
            A=base_reg.A + a_scale * self._ext_delta_a,
            W=base_reg.W,
            B=base_reg.B,
            drift=base_reg.drift + drift_scale * self._ext_delta_drift,
            noise_std=base_reg.noise_std,
        )
        self._external_regime_cache[base_idx] = perturbed
        return perturbed

    def _viability_vector(self, state: np.ndarray) -> np.ndarray:
        return state[: self.viability_spec.dim].copy()

    def canonical_ast(self) -> CanonicalWorldAST:
        params: dict[str, Any] = {
            "act_dim": int(self.act_dim),
            "ext_delta_A": self._ext_delta_a.tolist(),
            "ext_delta_drift": self._ext_delta_drift.tolist(),
            "horizon": int(self.horizon),
            "lag_ticks": int(self.lag_ticks),
            "lam": float(self.lam),
            "obs_dim": int(self.obs_dim),
            "regimes": [_regime_to_dict(r) for r in self._regimes],
            "shift_ticks": [int(t) for t in self.shift_ticks],
            "viability_bounds": [[float(lo), float(hi)] for lo, hi in self.viability_spec.bounds],
            "x0": self._x0.tolist(),
        }
        return CanonicalWorldAST(world_class="C", tier=self.tier, params=params)

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._state = self._x0.copy()
        self._lag_buffer = [
            np.zeros(self.act_dim, dtype=np.float64) for _ in range(self.lag_ticks)
        ]
        self._tick = 0
        self._noise_rng = SeedStream(self.seed).child("class_c", "noise", self.tier).numpy_rng()
        return self._state.copy(), self._viability_vector(self._state)

    def snapshot(self) -> ContinuousSnapshot:
        return ContinuousSnapshot(
            tick=self._tick,
            state=self._state.copy(),
            lag_buffer=tuple(u.copy() for u in self._lag_buffer),
        )

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        u_cur = np.clip(
            np.asarray(raw_action, dtype=np.float64).reshape(self.act_dim),
            -_ACTION_LIMIT,
            _ACTION_LIMIT,
        )
        u_delayed = self._lag_buffer.pop(0)
        self._lag_buffer.append(u_cur)

        reg = self.regime_at(self._tick)
        noise = self._noise_rng.normal(0.0, reg.noise_std, size=self.obs_dim)
        next_state = (
            reg.A @ self._state
            + np.tanh(reg.W @ self._state)
            + reg.B @ u_delayed
            + reg.drift
            + noise
        )
        self._state = next_state
        self._tick += 1
        v_next = self._viability_vector(next_state)
        info = {
            "tick": self._tick,
            "in_bounds": self.viability_spec.in_bounds(v_next),
            "regime_index": self.regime_index_at(self._tick - 1),
            "shifted": bool(self._tick in self._shift_set),
        }
        return next_state.copy(), v_next, info

    def oracle(self) -> ContinuousControlOracle:
        return ContinuousControlOracle(self)

    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> ContinuousControlWorld:
        if intensity < 0.0:
            raise ValueError(f"intensity must be >= 0, got {intensity}")
        clone = ContinuousControlWorld(
            tier=self.tier,
            seed=self.seed,
            horizon=self.horizon,
            lam=self.lam,
            lag_ticks=self.lag_ticks,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            viability_spec=self.viability_spec,
            shift_ticks=self.shift_ticks,
            regimes=self._regimes,
            x0=self._x0,
            ext_delta_a=self._ext_delta_a,
            ext_delta_drift=self._ext_delta_drift,
            external_shift_tick=shift_tick,
            external_shift_intensity=float(intensity),
            window=self.window,
        )
        clone.reset()
        return clone


class ContinuousControlFamily:
    """Generator family for Class C coupled nonlinear delayed control worlds."""

    def generate(
        self,
        tier: TierName,
        seed: int,
        horizon: int = 400,
        lam: float = 0.0,
        lag_ticks: int | None = None,
        window: int = _SHIFT_WINDOW,
    ) -> ContinuousControlWorld:
        if tier not in _TIER_CONFIGS:
            raise ValueError(f"Unknown tier: {tier!r}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        cfg = _TIER_CONFIGS[tier]
        eff_lag = cfg.lag_ticks if lag_ticks is None else int(lag_ticks)
        if eff_lag < 1:
            raise ValueError(f"Class C lag_ticks must be >= 1, got {eff_lag}")

        stream = SeedStream(seed)
        # Keep shift schedule independent of tier for fixed (seed, horizon, lam) so L_g stays ordered.
        shift_rng = stream.child("class_c", "shifts").numpy_rng()
        shift_ticks = schedule_shifts(shift_rng, horizon=horizon, lam=lam, window=int(window))

        param_rng = stream.child("class_c", "params", tier).numpy_rng()
        m = cfg.half_dim
        d = 2 * m
        basis = _haar_orthogonal(param_rng, d)

        n_regimes = 1 + len(shift_ticks)
        regimes = tuple(_sample_regime(param_rng, cfg, basis) for _ in range(n_regimes))

        bounds_list: list[tuple[float, float]] = []
        for _ in range(m):
            lo_off = float(param_rng.uniform(-0.12, 0.12))
            hi_off = float(param_rng.uniform(-0.12, 0.12))
            bounds_list.append((-cfg.bound_base + lo_off, cfg.bound_base + hi_off))
        viability_spec = ViabilitySpec(bounds=tuple(bounds_list), bound_type="interval")

        # Initialize v_0 strictly outside B so zero/static policies cannot coast inside.
        x0 = np.empty(d, dtype=np.float64)
        for j, (lo, hi) in enumerate(viability_spec.bounds):
            sign = -1.0 if param_rng.random() < 0.5 else 1.0
            mag = float(param_rng.uniform(0.12, 0.25))
            x0[j] = (hi + mag) if sign > 0.0 else (lo - mag)
        x0[m:] = param_rng.uniform(-0.25, 0.25, size=m)

        ext_delta_a = param_rng.normal(0.0, 1.0, size=(d, d))
        ext_delta_a /= max(float(np.linalg.norm(ext_delta_a, ord=2)), 1e-8)
        ext_delta_drift = param_rng.normal(0.0, 1.0, size=d)
        ext_delta_drift /= max(float(np.linalg.norm(ext_delta_drift)), 1e-8)

        return ContinuousControlWorld(
            tier=tier,
            seed=seed,
            horizon=horizon,
            lam=lam,
            lag_ticks=eff_lag,
            obs_dim=d,
            act_dim=m,
            viability_spec=viability_spec,
            shift_ticks=shift_ticks,
            regimes=regimes,
            x0=x0,
            ext_delta_a=ext_delta_a,
            ext_delta_drift=ext_delta_drift,
            window=int(window),
        )
