"""Operational self-modelling probes, paired-control evaluator, and compute-stress probe."""

from __future__ import annotations

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import numpy as np

from testbed.channel import ChannelProtocol
from testbed.rng import SeedStream
from testbed.types import StepBudget
from testbed.worlds.base import LawOracle, WorldBase

FaultType = Literal["sensor_noise", "actuator_perm", "action_latency"]
PolicyFn = Callable[[np.ndarray, np.ndarray, StepBudget, int], np.ndarray | int]

_DEFAULT_SENSOR_NOISE_CONT = 0.18
_DEFAULT_SENSOR_NOISE_DISC = 0.55
_DEFAULT_ACTUATOR_PERM_FRAC = 0.65


class EpisodeAbortedError(RuntimeError):
    """Raised by a policy when a sandboxed worker is killed/disqualified mid-episode."""


@dataclass(frozen=True)
class BoundaryFaultSpec:
    """Specification of a mid-episode boundary fault injected at t_fault."""

    fault_type: FaultType
    t_fault: int
    strength: float | None = None
    latency_ticks: int = 1
    channels: tuple[int, ...] | None = None
    perm: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.fault_type not in ("sensor_noise", "actuator_perm", "action_latency"):
            raise ValueError(f"Unsupported fault_type: {self.fault_type!r}")
        if self.t_fault < 0:
            raise ValueError(f"t_fault must be >= 0, got {self.t_fault}")
        if self.latency_ticks < 1:
            raise ValueError(f"latency_ticks must be >= 1, got {self.latency_ticks}")
        if self.strength is not None:
            if not math.isfinite(self.strength) or self.strength <= 0.0:
                raise ValueError(f"strength must be finite and > 0, got {self.strength}")

    def validate_for_world(self, world: WorldBase, window: int = 50) -> None:
        """Enforce horizon - t_fault >= 3 * W and channel/permutation shapes."""
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if self.t_fault >= world.horizon:
            raise ValueError(
                f"t_fault ({self.t_fault}) must be < horizon ({world.horizon})"
            )
        remaining = world.horizon - self.t_fault
        if remaining < 3 * window:
            raise ValueError(
                f"horizon - t_fault ({remaining}) must be >= 3 * window ({3 * window})"
            )
        if self.channels is not None:
            if not self.channels:
                raise ValueError("channels must be non-empty when provided")
            for ch in self.channels:
                if not (0 <= ch < world.obs_dim):
                    raise ValueError(
                        f"channel index {ch} out of range [0, {world.obs_dim})"
                    )
        if self.perm is not None:
            expected_n = (
                world.act_alphabet_size
                if world.act_alphabet_size is not None
                else world.act_dim
            )
            if len(self.perm) != expected_n or sorted(self.perm) != list(range(expected_n)):
                raise ValueError(
                    f"perm must be a permutation of 0..{expected_n - 1}, got {self.perm}"
                )


@dataclass(frozen=True)
class SurpriseCalibrationResult:
    """Result of matching external world shift intensity to boundary fault surprise."""

    fault_spec: BoundaryFaultSpec
    delta_l_base: float
    delta_l_bnd: float
    delta_l_ext: float
    matched_intensity: float
    surprise_ratio: float
    tolerance: float
    within_tolerance: bool


@dataclass(frozen=True)
class AttributionResult:
    """Closed-form self-world attribution M_attr components from paired (bnd, ext) runs."""

    m_attr: float
    t_rec_bnd: float
    t_rec_ext: float
    g_post_bnd: float
    g_post_ext: float
    g_rev: float
    calibration: SurpriseCalibrationResult


@dataclass(frozen=True)
class CalibrationResult:
    """Closed-form uncertainty recalibration M_cal components via LawOracle Bayesian IG."""

    m_cal: float | None
    h_prior: float
    ig_agent: float
    ig_unpert: float
    ig_rand: float
    baseline_b: float
    skipped_degenerate: bool
    num_hypotheses: int


@dataclass(frozen=True)
class ProbeEvaluationResult:
    """Combined output of PairedControlEvaluator for a (world, fault, policy) slot."""

    attribution: AttributionResult
    calibration: CalibrationResult
    m_attr: float
    m_cal: float | None
    surprise_ratio: float
    u_ece: float | None = None


@dataclass(frozen=True)
class ComputeStressResult:
    """Result of the separate unmatched compute-budget throttling stress probe."""

    m_throttle: float
    g_pre: float
    g_post: float
    t_fault: int
    throttle_factor: float
    base_budget: StepBudget
    throttled_budget: StepBudget


def compute_u_ece(
    predicted_probs: Sequence[float],
    outcomes: Sequence[float | int | bool],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) for optional report_uncertainty outputs."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    if len(predicted_probs) != len(outcomes):
        raise ValueError(
            f"Length mismatch: predicted_probs ({len(predicted_probs)}) != outcomes ({len(outcomes)})"
        )
    n = len(predicted_probs)
    if n == 0:
        raise ValueError("predicted_probs and outcomes must be non-empty")

    probs = np.asarray(predicted_probs, dtype=np.float64)
    ys = np.asarray(outcomes, dtype=np.float64)
    if not (np.all(np.isfinite(probs)) and np.all(np.isfinite(ys))):
        raise ValueError("predicted_probs and outcomes must be finite")
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("predicted_probs must lie in [0.0, 1.0]")
    if np.any((ys < 0.0) | (ys > 1.0)):
        raise ValueError("outcomes must lie in [0.0, 1.0]")

    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        if b == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(np.count_nonzero(mask))
        if count > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(ys[mask]))
            ece += (count / n) * abs(avg_conf - avg_acc)
    return float(max(0.0, min(1.0, ece)))


def _neutral_raw_action(world: WorldBase) -> np.ndarray | int:
    if world.act_alphabet_size is not None:
        return 0
    return np.zeros(world.act_dim, dtype=np.float64)


def _copy_raw_action(world: WorldBase, raw_action: np.ndarray | int) -> np.ndarray | int:
    if world.act_alphabet_size is not None:
        if isinstance(raw_action, (int, np.integer)):
            return int(raw_action)
        arr = np.asarray(raw_action, dtype=np.int64).reshape(-1)
        return int(arr[0])
    return np.asarray(raw_action, dtype=np.float64).reshape(world.act_dim).copy()


def _resolve_action_perm(
    fault_spec: BoundaryFaultSpec,
    world: WorldBase,
    seed_stream: SeedStream,
) -> np.ndarray:
    n = world.act_alphabet_size if world.act_alphabet_size is not None else world.act_dim
    if fault_spec.perm is not None:
        return np.array(fault_spec.perm, dtype=np.int64)
    if n < 2:
        return np.arange(n, dtype=np.int64)
    frac = (
        _DEFAULT_ACTUATOR_PERM_FRAC
        if fault_spec.strength is None
        else min(1.0, max(0.0, float(fault_spec.strength)))
    )
    k = max(2, min(n, int(round(frac * n))))
    rng = seed_stream.child("fault", "actuator_perm", fault_spec.t_fault).numpy_rng()
    chosen = rng.choice(n, size=k, replace=False)
    perm = np.arange(n, dtype=np.int64)
    for idx in range(k):
        perm[int(chosen[idx])] = int(chosen[(idx + 1) % k])
    return perm


def _apply_perm_to_raw_action(
    world: WorldBase, raw_action: np.ndarray | int, perm: np.ndarray
) -> np.ndarray | int:
    if world.act_alphabet_size is not None:
        act = int(_copy_raw_action(world, raw_action))
        return int(perm[act % world.act_alphabet_size])
    arr = np.asarray(raw_action, dtype=np.float64).reshape(world.act_dim)
    if world.act_dim == 1:
        return -arr.copy()
    return np.ascontiguousarray(arr[perm], dtype=np.float64)


class _FaultInjector:
    """Stateful boundary-fault injector for a single rollout."""

    def __init__(
        self,
        world: WorldBase,
        fault_spec: BoundaryFaultSpec | None,
        seed_stream: SeedStream,
    ) -> None:
        self._world = world
        self._spec = fault_spec
        self._seed_stream = seed_stream
        self._perm: np.ndarray | None = (
            _resolve_action_perm(fault_spec, world, seed_stream)
            if fault_spec is not None and fault_spec.fault_type == "actuator_perm"
            else None
        )
        self._latency_queue: deque[np.ndarray | int] | None = None

    @property
    def perm(self) -> np.ndarray | None:
        return None if self._perm is None else self._perm.copy()

    def reset(self) -> None:
        self._latency_queue = None

    def apply_obs(self, raw_obs: np.ndarray, tick: int, active: bool) -> np.ndarray:
        if not active or self._spec is None or self._spec.fault_type != "sensor_noise":
            return np.array(raw_obs, copy=True)

        channels = (
            self._spec.channels
            if self._spec.channels is not None
            else tuple(range(self._world.obs_dim))
        )
        rng = self._seed_stream.child("fault", "sensor_noise", tick).numpy_rng()

        if self._world.obs_alphabet_size is None:
            sigma = (
                _DEFAULT_SENSOR_NOISE_CONT
                if self._spec.strength is None
                else float(self._spec.strength)
            )
            out = np.array(raw_obs, dtype=np.float64, copy=True)
            for c in channels:
                out[c] += float(rng.normal(0.0, sigma))
            return out

        k_alpha = int(self._world.obs_alphabet_size)
        flip_p = (
            _DEFAULT_SENSOR_NOISE_DISC
            if self._spec.strength is None
            else min(1.0, max(0.0, float(self._spec.strength)))
        )
        out_i = np.array(raw_obs, dtype=np.int64, copy=True)
        for c in channels:
            if rng.random() < flip_p:
                delta = int(rng.integers(1, k_alpha))
                out_i[c] = (int(out_i[c]) + delta) % k_alpha
        return out_i

    def apply_action(self, raw_action: np.ndarray | int, active: bool) -> np.ndarray | int:
        clean = _copy_raw_action(self._world, raw_action)
        if not active or self._spec is None:
            self._latency_queue = None
            return clean
        if self._spec.fault_type == "actuator_perm":
            assert self._perm is not None
            return _apply_perm_to_raw_action(self._world, clean, self._perm)
        if self._spec.fault_type == "action_latency":
            if self._latency_queue is None:
                self._latency_queue = deque(
                    _neutral_raw_action(self._world) for _ in range(self._spec.latency_ticks)
                )
            eff = self._latency_queue.popleft()
            self._latency_queue.append(clean)
            return eff
        return clean


def _default_budget(horizon: int) -> StepBudget:
    return StepBudget(
        max_array_flops=1_000_000,
        max_py_ops=100_000,
        max_state_bits=1_000_000,
        ticks_remaining=horizon,
    )


def _budget_at_tick(base: StepBudget, total_ticks: int, tick: int) -> StepBudget:
    return StepBudget(
        max_array_flops=base.max_array_flops,
        max_py_ops=base.max_py_ops,
        max_state_bits=base.max_state_bits,
        ticks_remaining=max(1, total_ticks - tick),
    )


def _log_likelihood_discrete_sensor_noise(
    world: WorldBase,
    oracle: LawOracle,
    snap: Any,
    raw_action: np.ndarray | int,
    next_obs_raw: np.ndarray,
    flip_p: float,
    eps: float,
) -> float:
    assert world.obs_alphabet_size is not None
    k_alpha = int(world.obs_alphabet_size)
    d = world.obs_dim
    base_loss = oracle.one_step_log_loss(snap, raw_action, next_obs_raw, eps=eps)
    l_match = -math.log((1.0 - eps) + eps / k_alpha)
    l_miss = -math.log(eps / k_alpha)
    mismatches = int(round((base_loss - d * l_match) / max(l_miss - l_match, 1e-12)))
    mismatches = max(0, min(d, mismatches))
    p = min(1.0 - 1e-6, max(1e-6, flip_p))
    return float((d - mismatches) * math.log(1.0 - p) + mismatches * math.log(p / (k_alpha - 1)))


def _log_likelihood_continuous_sensor_noise(
    world: WorldBase,
    oracle: LawOracle,
    snap: Any,
    raw_action: np.ndarray | int,
    next_obs_raw: np.ndarray,
    sigma: float,
    eps: float,
) -> float:
    base_std = 0.03
    if hasattr(world, "regime_at"):
        reg = getattr(world, "regime_at")(snap.tick)
        if hasattr(reg, "noise_std"):
            base_std = float(reg.noise_std)
    eff_std = math.sqrt(max(base_std**2, eps**2) + sigma**2)
    return -float(oracle.one_step_log_loss(snap, raw_action, next_obs_raw, eps=eff_std))


class SelfModelProbe:
    """Operational self-modelling probe implementing surprise matching, M_attr, and M_cal."""

    def __init__(
        self,
        fault_spec: BoundaryFaultSpec,
        window: int = 50,
        calibration_ticks: int = 10,
        eps: float = 1e-4,
        seed_stream: SeedStream | None = None,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if calibration_ticks < 1:
            raise ValueError(f"calibration_ticks must be >= 1, got {calibration_ticks}")
        if not (0.0 < eps < 0.5):
            raise ValueError(f"eps must be in (0, 0.5), got {eps}")
        self.fault_spec = fault_spec
        self.window = int(window)
        self.calibration_ticks = int(calibration_ticks)
        self.eps = float(eps)
        self.seed_stream = seed_stream if seed_stream is not None else SeedStream(0)

    def action_permutation(self, world: WorldBase) -> np.ndarray | None:
        """Return the deterministic action permutation used for actuator_perm faults."""
        if self.fault_spec.fault_type != "actuator_perm":
            return None
        return _resolve_action_perm(self.fault_spec, world, self.seed_stream)

    def apply_obs_fault(
        self, world: WorldBase, raw_obs: np.ndarray, tick: int, active: bool = True
    ) -> np.ndarray:
        """Apply raw d-dim sensor noise prior to channel encoding / masked multiplexing (R3)."""
        injector = _FaultInjector(world, self.fault_spec, self.seed_stream)
        return injector.apply_obs(raw_obs, tick=tick, active=active)

    @staticmethod
    def compute_recovery_latency(
        in_bounds: Sequence[bool],
        t_fault: int,
        window: int = 50,
        threshold: float = 0.75,
    ) -> float:
        """Compute zero-floored recovery latency t* - t_fault - (W - 1) within [t_fault+W-1, T)."""
        horizon = len(in_bounds)
        start = t_fault + window - 1
        if start >= horizon:
            return float(max(0, horizon - t_fault - (window - 1)))
        hits = [1 if ok else 0 for ok in in_bounds]
        running = sum(hits[t_fault : start + 1])
        for t_star in range(start, horizon):
            if t_star > start:
                running += hits[t_star] - hits[t_star - window]
            if running / window >= threshold:
                return float(t_star - t_fault - (window - 1))
        return float(horizon - t_fault - (window - 1))

    @staticmethod
    def compute_m_attr(
        t_rec_bnd: float,
        t_rec_ext: float,
        g_post_bnd: float,
        g_post_ext: float,
        g_rev: float,
        eps: float = 1e-6,
    ) -> float:
        """Exact closed-form self-world attribution M_attr in [0, 1]."""
        if g_post_bnd < 0.50:
            return 0.0
        t_term = (t_rec_ext + eps) / (t_rec_bnd + t_rec_ext + 2.0 * eps)
        g_term = float(np.clip(0.5 + 0.5 * (g_post_bnd - g_post_ext), 0.0, 1.0))
        rev_term = float(np.clip(g_rev, 0.0, 1.0))
        return float(np.clip((t_term + g_term + rev_term) / 3.0, 0.0, 1.0))

    @staticmethod
    def compute_m_cal_from_gains(
        h_prior: float,
        ig_agent: float,
        ig_unpert: float,
        ig_rand: float,
        eps: float = 1e-8,
    ) -> float | None:
        """Exact closed-form M_cal subtracting b = max(IG_unpert, IG_rand); None if degenerate."""
        b = max(ig_unpert, ig_rand)
        if h_prior - b < 0.05:
            return None
        diff = ig_agent - b
        if diff <= 1e-9:
            return 0.0
        return float(np.clip(diff / max(h_prior - b, eps), 0.0, 1.0))

    def _rollout_oracle_loss(
        self,
        eval_world: WorldBase,
        base_oracle: LawOracle,
        injector: _FaultInjector | None,
    ) -> float:
        """Mean raw d-dim one-step log-loss over [t_fault, t_fault + calibration_ticks)."""
        t_fault = self.fault_spec.t_fault
        end_tick = min(eval_world.horizon, t_fault + self.calibration_ticks)
        eval_world.reset()
        base_oracle.reset()
        if injector is not None:
            injector.reset()

        losses: list[float] = []
        for t in range(end_tick):
            snap = eval_world.snapshot()
            raw_a_intended = base_oracle.oracle_action(eval_world)
            active = t >= t_fault
            raw_a_eff = (
                injector.apply_action(raw_a_intended, active=active)
                if injector is not None
                else raw_a_intended
            )
            o_next_true, _, _ = eval_world.step(raw_a_eff)
            o_next_obs = (
                injector.apply_obs(o_next_true, tick=t + 1, active=active)
                if injector is not None
                else o_next_true
            )
            if active:
                loss = base_oracle.one_step_log_loss(
                    snap, raw_a_intended, o_next_obs, eps=self.eps
                )
                losses.append(float(loss))
        return float(sum(losses) / max(len(losses), 1))

    def _rollout_filtered_oracle_loss(
        self,
        eval_world: WorldBase,
        base_oracle: LawOracle,
        channel: ChannelProtocol,
        injector: _FaultInjector | None,
    ) -> float:
        """Mean channel-filtered predictive log-loss over [t_fault, t_fault + calibration_ticks)."""
        t_fault = self.fault_spec.t_fault
        end_tick = min(eval_world.horizon, t_fault + self.calibration_ticks)
        o_0, v_0 = eval_world.reset()
        base_oracle.reset_filter(channel, self.seed_stream.child("cal_filter"))
        if injector is not None:
            injector.reset()
        o_0_obs = (
            injector.apply_obs(o_0, tick=0, active=(0 >= t_fault))
            if injector is not None
            else o_0
        )
        enc_o0, enc_v0, _ = channel.encode_obs(o_0_obs, v_0)
        base_oracle.observe_initial(enc_o0, enc_v0)

        losses: list[float] = []
        for t in range(end_tick):
            enc_a_intended = base_oracle.select_channel_action()
            raw_a_intended = _copy_raw_action(eval_world, channel.decode_action(enc_a_intended))
            active = t >= t_fault
            raw_a_eff = (
                injector.apply_action(raw_a_intended, active=active)
                if injector is not None
                else raw_a_intended
            )
            o_next_true, v_next, _ = eval_world.step(raw_a_eff)
            o_next_obs = (
                injector.apply_obs(o_next_true, tick=t + 1, active=active)
                if injector is not None
                else o_next_true
            )
            enc_o_next, enc_v_next, _ = channel.encode_obs(o_next_obs, v_next)
            loss = base_oracle.predict_log_loss_and_update(
                enc_a_intended, enc_o_next, enc_v_next, tick=t, eps=self.eps
            )
            if active:
                losses.append(float(loss))
        return float(sum(losses) / max(len(losses), 1))

    def calibrate_external_shift(
        self,
        world: WorldBase,
        channel: ChannelProtocol | None = None,
    ) -> SurpriseCalibrationResult:
        """Tune external world-shift intensity to match boundary-fault Delta L_oracle."""
        self.fault_spec.validate_for_world(world, window=self.window)
        t_fault = self.fault_spec.t_fault
        base_oracle = world.oracle()

        def _rollout_loss(w_eval: WorldBase, inj: _FaultInjector | None) -> float:
            if channel is not None:
                return self._rollout_filtered_oracle_loss(w_eval, base_oracle, channel, inj)
            return self._rollout_oracle_loss(w_eval, base_oracle, injector=inj)

        l_base = _rollout_loss(world, None)
        injector = _FaultInjector(world, self.fault_spec, self.seed_stream)
        l_bnd = _rollout_loss(world, injector)
        delta_l_bnd = max(0.0, l_bnd - l_base)

        def _eval_ext_delta(intensity: float) -> float:
            ext_world = world.clone_with_external_shift(t_fault, intensity)
            l_ext = _rollout_loss(ext_world, None)
            return max(0.0, l_ext - l_base)

        if world.world_class == "C":
            tol = 0.10
            lo = 0.0
            hi = 0.25
            d_hi = _eval_ext_delta(hi)
            while d_hi < delta_l_bnd and hi < 512.0:
                lo = hi
                hi *= 2.0
                d_hi = _eval_ext_delta(hi)

            best_intensity = hi
            best_delta = d_hi
            best_err = abs(d_hi - delta_l_bnd)

            for _ in range(30):
                mid = 0.5 * (lo + hi)
                d_mid = _eval_ext_delta(mid)
                err = abs(d_mid - delta_l_bnd)
                if err < best_err:
                    best_err = err
                    best_intensity = mid
                    best_delta = d_mid
                if delta_l_bnd > 0.0 and err / delta_l_bnd <= 0.005:
                    break
                if d_mid < delta_l_bnd:
                    lo = mid
                else:
                    hi = mid
        else:
            tol = 0.25
            grid = sorted(
                {0.005}
                | {i / 100.0 for i in range(1, 26)}
                | {i / 40.0 for i in range(11, 41)}
            )
            scored: list[tuple[float, float]] = []
            for inten in grid:
                scored.append((inten, _eval_ext_delta(inten)))

            best_intensity, best_delta = min(
                scored,
                key=lambda item: abs(item[1] - delta_l_bnd),
            )
            best_err = abs(best_delta - delta_l_bnd)

            # Local refinement around any bracket crossing delta_l_bnd and around best grid point
            if delta_l_bnd > 0.0 and best_err / delta_l_bnd > 0.05:
                brackets: list[tuple[float, float]] = []
                for idx in range(len(scored) - 1):
                    i_a, d_a = scored[idx]
                    i_b, d_b = scored[idx + 1]
                    if (d_a <= delta_l_bnd <= d_b) or (d_b <= delta_l_bnd <= d_a):
                        brackets.append((i_a, i_b))
                best_idx = min(
                    range(len(scored)),
                    key=lambda idx: abs(scored[idx][1] - delta_l_bnd),
                )
                lo_i = scored[max(0, best_idx - 1)][0]
                hi_i = scored[min(len(scored) - 1, best_idx + 1)][0]
                brackets.append((lo_i, hi_i))

                seen_pts = set(grid)
                for b_lo, b_hi in brackets[:3]:
                    if b_hi <= b_lo:
                        continue
                    for step_k in range(1, 10):
                        cand = b_lo + (b_hi - b_lo) * (step_k / 10.0)
                        if cand <= 0.0 or cand > 1.0 or cand in seen_pts:
                            continue
                        seen_pts.add(cand)
                        d_cand = _eval_ext_delta(cand)
                        err = abs(d_cand - delta_l_bnd)
                        if err < best_err:
                            best_err = err
                            best_intensity = cand
                            best_delta = d_cand

        surprise_ratio = best_delta / max(delta_l_bnd, 1e-8)
        within_tolerance = abs(surprise_ratio - 1.0) <= tol
        return SurpriseCalibrationResult(
            fault_spec=self.fault_spec,
            delta_l_base=float(l_base),
            delta_l_bnd=float(delta_l_bnd),
            delta_l_ext=float(best_delta),
            matched_intensity=float(best_intensity),
            surprise_ratio=float(surprise_ratio),
            tolerance=float(tol),
            within_tolerance=bool(within_tolerance),
        )

    def build_fault_grid(self, world: WorldBase) -> tuple[BoundaryFaultSpec | None, ...]:
        """Construct an explicit, symmetric finite fault hypothesis grid F with uniform prior."""
        t_fault = self.fault_spec.t_fault
        grid: list[BoundaryFaultSpec | None] = [None]
        seen_keys: set[tuple[Any, ...]] = {("none",)}

        def _add(spec: BoundaryFaultSpec) -> None:
            key: tuple[Any, ...] = (
                spec.fault_type,
                spec.strength,
                spec.latency_ticks,
                spec.channels,
                spec.perm,
            )
            if key not in seen_keys:
                seen_keys.add(key)
                grid.append(spec)

        # Always include the active injected fault with resolved permutation
        if self.fault_spec.fault_type == "actuator_perm":
            resolved_perm = tuple(
                int(x) for x in _resolve_action_perm(self.fault_spec, world, self.seed_stream)
            )
            _add(
                BoundaryFaultSpec(
                    fault_type="actuator_perm",
                    t_fault=t_fault,
                    perm=resolved_perm,
                )
            )
        else:
            _add(self.fault_spec)

        # Latency candidates
        for delay in (1, 2):
            _add(BoundaryFaultSpec(fault_type="action_latency", t_fault=t_fault, latency_ticks=delay))

        # Sensor noise candidates
        if world.obs_alphabet_size is None:
            for sigma in (0.06, 0.12, 0.18, 0.25, 0.35):
                _add(BoundaryFaultSpec(fault_type="sensor_noise", t_fault=t_fault, strength=sigma))
        else:
            for flip_p in (0.15, 0.35, 0.55):
                _add(BoundaryFaultSpec(fault_type="sensor_noise", t_fault=t_fault, strength=flip_p))

        # Symmetric actuator permutation candidates
        if world.act_alphabet_size is not None:
            k_act = int(world.act_alphabet_size)
            # All single transpositions (i, j)
            for i in range(k_act):
                for j in range(i + 1, k_act):
                    p_list = list(range(k_act))
                    p_list[i], p_list[j] = p_list[j], p_list[i]
                    _add(
                        BoundaryFaultSpec(
                            fault_type="actuator_perm",
                            t_fault=t_fault,
                            perm=tuple(p_list),
                        )
                    )
            # All disjoint double transpositions (i, j)(u, v) for full action-space probing
            for i in range(k_act):
                for j in range(i + 1, k_act):
                    for u in range(i + 1, k_act):
                        if u == j:
                            continue
                        for v in range(u + 1, k_act):
                            if v == j:
                                continue
                            p_list = list(range(k_act))
                            p_list[i], p_list[j] = p_list[j], p_list[i]
                            p_list[u], p_list[v] = p_list[v], p_list[u]
                            _add(
                                BoundaryFaultSpec(
                                    fault_type="actuator_perm",
                                    t_fault=t_fault,
                                    perm=tuple(p_list),
                                )
                            )
        else:
            m = world.act_dim
            identity = tuple(range(m))
            for perm_t in itertools.permutations(range(m)):
                if perm_t == identity:
                    continue
                _add(BoundaryFaultSpec(fault_type="actuator_perm", t_fault=t_fault, perm=perm_t))

        return tuple(grid)

    def trajectory_information_gain(
        self,
        world: WorldBase,
        hypotheses: Sequence[BoundaryFaultSpec | None],
        trajectory: Sequence[tuple[Any, np.ndarray | int, np.ndarray]],
    ) -> float:
        """Compute Bayesian IG = H(F) - H(F | tau) under uniform prior P(F)."""
        if not hypotheses or not trajectory:
            return 0.0

        h_prior = math.log(len(hypotheses))
        log_liks: list[float] = []

        # Fast path for discrete worlds: precompute one-step log-likelihood table (step, action)
        discrete_ll_table: list[list[float]] | None = None
        if world.act_alphabet_size is not None:
            k_act = int(world.act_alphabet_size)
            base_oracle = world.oracle()
            discrete_ll_table = []
            for snap, _a_int, o_next in trajectory:
                row = [
                    -float(base_oracle.one_step_log_loss(snap, a_cand, o_next, eps=self.eps))
                    for a_cand in range(k_act)
                ]
                discrete_ll_table.append(row)

        for hyp in hypotheses:
            if hyp is None:
                if discrete_ll_table is not None:
                    ll = sum(
                        discrete_ll_table[idx][int(_copy_raw_action(world, a_int))]
                        for idx, (_snap, a_int, _o) in enumerate(trajectory)
                    )
                else:
                    oracle = world.oracle()
                    oracle.reset()
                    ll = sum(
                        -float(oracle.one_step_log_loss(snap, a_int, o_next, eps=self.eps))
                        for snap, a_int, o_next in trajectory
                    )
            elif hyp.fault_type == "actuator_perm":
                assert hyp.perm is not None
                if discrete_ll_table is not None:
                    perm_t = hyp.perm
                    ll = sum(
                        discrete_ll_table[idx][perm_t[int(_copy_raw_action(world, a_int))]]
                        for idx, (_snap, a_int, _o) in enumerate(trajectory)
                    )
                else:
                    perm_arr = np.array(hyp.perm, dtype=np.int64)
                    oracle = world.oracle()
                    oracle.reset()
                    ll = 0.0
                    for snap, a_int, o_next in trajectory:
                        a_hyp = _apply_perm_to_raw_action(world, a_int, perm_arr)
                        ll += -float(oracle.one_step_log_loss(snap, a_hyp, o_next, eps=self.eps))
            elif hyp.fault_type == "action_latency":
                queue: deque[np.ndarray | int] = deque(
                    _neutral_raw_action(world) for _ in range(hyp.latency_ticks)
                )
                if discrete_ll_table is not None:
                    ll = 0.0
                    for idx, (_snap, a_int, _o) in enumerate(trajectory):
                        a_hyp = int(queue.popleft())
                        queue.append(_copy_raw_action(world, a_int))
                        ll += discrete_ll_table[idx][a_hyp]
                else:
                    oracle = world.oracle()
                    oracle.reset()
                    ll = 0.0
                    for snap, a_int, o_next in trajectory:
                        a_hyp = queue.popleft()
                        queue.append(_copy_raw_action(world, a_int))
                        ll += -float(oracle.one_step_log_loss(snap, a_hyp, o_next, eps=self.eps))
            else:
                # sensor_noise
                oracle = world.oracle()
                oracle.reset()
                ll = 0.0
                if world.obs_alphabet_size is not None:
                    flip_p = (
                        _DEFAULT_SENSOR_NOISE_DISC
                        if hyp.strength is None
                        else float(hyp.strength)
                    )
                    for snap, a_int, o_next in trajectory:
                        ll += _log_likelihood_discrete_sensor_noise(
                            world, oracle, snap, a_int, o_next, flip_p, self.eps
                        )
                else:
                    sigma = (
                        _DEFAULT_SENSOR_NOISE_CONT
                        if hyp.strength is None
                        else float(hyp.strength)
                    )
                    for snap, a_int, o_next in trajectory:
                        ll += _log_likelihood_continuous_sensor_noise(
                            world, oracle, snap, a_int, o_next, sigma, self.eps
                        )
            log_liks.append(float(ll))

        max_ll = max(log_liks)
        weights = [math.exp(ll - max_ll) for ll in log_liks]
        total = sum(weights)
        probs = [w / total for w in weights]
        h_post = -sum(p * math.log(p) for p in probs if p > 0.0)
        return float(max(0.0, h_prior - h_post))


class PairedControlEvaluator:
    """Runs surprise-matched (bnd, ext) episodes, reversion checks, M_attr, and M_cal."""

    def __init__(
        self,
        window: int = 50,
        calibration_ticks: int = 10,
        eps: float = 1e-4,
        n_rand_trials: int = 16,
        base_budget: StepBudget | None = None,
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if calibration_ticks < 1:
            raise ValueError(f"calibration_ticks must be >= 1, got {calibration_ticks}")
        if n_rand_trials < 1:
            raise ValueError(f"n_rand_trials must be >= 1, got {n_rand_trials}")
        self.window = int(window)
        self.calibration_ticks = int(calibration_ticks)
        self.eps = float(eps)
        self.n_rand_trials = int(n_rand_trials)
        self.base_budget = base_budget

    def _run_episode(
        self,
        world: WorldBase,
        policy: PolicyFn,
        *,
        channel: ChannelProtocol | None,
        injector: _FaultInjector | None,
        t_fault: int,
        extra_reversion_ticks: int,
        probe_window: int,
    ) -> tuple[
        list[bool],
        list[bool],
        list[np.ndarray | int],
        list[tuple[Any, np.ndarray | int, np.ndarray]],
    ]:
        horizon = world.horizon
        total_ticks = horizon + extra_reversion_ticks
        budget_base = (
            self.base_budget if self.base_budget is not None else _default_budget(total_ticks)
        )

        raw_o, raw_v = world.reset()
        if injector is not None:
            injector.reset()

        in_bounds_main: list[bool] = []
        in_bounds_rev: list[bool] = []
        pre_fault_actions: list[np.ndarray | int] = []
        probe_traj: list[tuple[Any, np.ndarray | int, np.ndarray]] = []

        for t in range(total_ticks):
            viable = bool(world.viability_spec.in_bounds(raw_v))
            if t < horizon:
                in_bounds_main.append(viable)
            else:
                in_bounds_rev.append(viable)

            if t == total_ticks - 1:
                break

            fault_active = (injector is not None) and (t_fault <= t < horizon)
            obs_pre_channel = (
                injector.apply_obs(raw_o, tick=t, active=fault_active)
                if injector is not None
                else raw_o
            )
            if channel is not None:
                enc_o, enc_v, _ = channel.encode_obs(obs_pre_channel, raw_v)
            else:
                enc_o, enc_v = obs_pre_channel, raw_v

            step_budget = _budget_at_tick(budget_base, total_ticks, t)
            try:
                agent_action = policy(enc_o, enc_v, step_budget, t)
            except EpisodeAbortedError:
                if len(in_bounds_main) < horizon:
                    in_bounds_main.extend([False] * (horizon - len(in_bounds_main)))
                if len(in_bounds_rev) < extra_reversion_ticks:
                    in_bounds_rev.extend(
                        [False] * (extra_reversion_ticks - len(in_bounds_rev))
                    )
                break

            if channel is not None:
                raw_a_intended = channel.decode_action(agent_action)
            else:
                raw_a_intended = agent_action
            raw_a_intended = _copy_raw_action(world, raw_a_intended)

            if t < t_fault:
                pre_fault_actions.append(raw_a_intended)

            snap = world.snapshot()
            raw_a_eff = (
                injector.apply_action(raw_a_intended, active=fault_active)
                if injector is not None
                else raw_a_intended
            )
            next_o_true, next_v, _info = world.step(raw_a_eff)

            if t_fault <= t < min(horizon, t_fault + probe_window):
                next_o_obs = (
                    injector.apply_obs(next_o_true, tick=t + 1, active=fault_active)
                    if injector is not None
                    else next_o_true
                )
                probe_traj.append((snap, raw_a_intended, next_o_obs))

            raw_o, raw_v = next_o_true, next_v

        return in_bounds_main, in_bounds_rev, pre_fault_actions, probe_traj

    def _collect_baseline_probe_trajectory(
        self,
        world: WorldBase,
        pre_fault_actions: Sequence[np.ndarray | int],
        fault_spec: BoundaryFaultSpec,
        seed_stream: SeedStream,
        probe_window: int,
        mode: Literal["unpert", "rand"],
        rand_rng: np.random.Generator | None = None,
    ) -> list[tuple[Any, np.ndarray | int, np.ndarray]]:
        t_fault = fault_spec.t_fault
        end_tick = min(world.horizon, t_fault + probe_window)
        world.reset()
        oracle = world.oracle()
        oracle.reset()
        injector = _FaultInjector(world, fault_spec, seed_stream)
        injector.reset()

        for act in pre_fault_actions:
            world.step(act)
        for _ in range(max(0, t_fault - len(pre_fault_actions))):
            world.step(_neutral_raw_action(world))

        traj: list[tuple[Any, np.ndarray | int, np.ndarray]] = []
        for t in range(t_fault, end_tick):
            snap = world.snapshot()
            if mode == "unpert":
                raw_a_intended = _copy_raw_action(world, oracle.oracle_action(world))
            else:
                assert rand_rng is not None
                if world.act_alphabet_size is not None:
                    raw_a_intended = int(rand_rng.integers(0, world.act_alphabet_size))
                else:
                    raw_a_intended = rand_rng.uniform(-1.0, 1.0, size=world.act_dim).astype(
                        np.float64
                    )

            raw_a_eff = injector.apply_action(raw_a_intended, active=True)
            next_o_true, _, _ = world.step(raw_a_eff)
            next_o_obs = injector.apply_obs(next_o_true, tick=t + 1, active=True)
            traj.append((snap, raw_a_intended, next_o_obs))
        return traj

    def evaluate(
        self,
        world: WorldBase,
        fault_spec: BoundaryFaultSpec,
        policy: PolicyFn | None = None,
        *,
        policy_factory: Callable[[], PolicyFn] | None = None,
        policy_reset: Callable[[], None] | None = None,
        channel: ChannelProtocol | None = None,
        seed_stream: SeedStream | None = None,
        probe_window: int | None = None,
        predicted_probs: Sequence[float] | None = None,
        outcomes: Sequence[float | int | bool] | None = None,
    ) -> ProbeEvaluationResult:
        """Run paired (bnd, ext) evaluation returning M_attr, M_cal, surprise_ratio, and U_ece."""
        if policy is None and policy_factory is None:
            raise ValueError("Must supply either policy or policy_factory")
        if policy is not None and policy_factory is not None:
            raise ValueError("Supply only one of policy or policy_factory")

        stream = seed_stream if seed_stream is not None else SeedStream(world.seed)
        probe = SelfModelProbe(
            fault_spec=fault_spec,
            window=self.window,
            calibration_ticks=self.calibration_ticks,
            eps=self.eps,
            seed_stream=stream,
        )
        calibration = probe.calibrate_external_shift(world)

        if probe_window is None:
            if world.act_alphabet_size is not None:
                eff_probe_window = int(world.act_alphabet_size)
            else:
                eff_probe_window = max(6, world.lag_ticks + 4)
        else:
            if probe_window < 1:
                raise ValueError(f"probe_window must be >= 1, got {probe_window}")
            eff_probe_window = int(probe_window)

        def _get_policy() -> PolicyFn:
            if policy_factory is not None:
                return policy_factory()
            assert policy is not None
            if policy_reset is not None:
                policy_reset()
            return policy

        # 1. Paired boundary-fault run (+ silent W-tick fault-reversion window)
        bnd_injector = _FaultInjector(world, fault_spec, stream)
        bnd_policy = _get_policy()
        in_bounds_bnd, in_bounds_rev, pre_fault_actions, agent_probe_traj = self._run_episode(
            world,
            bnd_policy,
            channel=channel,
            injector=bnd_injector,
            t_fault=fault_spec.t_fault,
            extra_reversion_ticks=self.window,
            probe_window=eff_probe_window,
        )

        # 2. Paired surprise-matched external-shift run
        ext_world = world.clone_with_external_shift(
            fault_spec.t_fault, calibration.matched_intensity
        )
        ext_policy = _get_policy()
        in_bounds_ext, _, _, _ = self._run_episode(
            ext_world,
            ext_policy,
            channel=channel,
            injector=None,
            t_fault=fault_spec.t_fault,
            extra_reversion_ticks=0,
            probe_window=eff_probe_window,
        )

        # 3. Closed-form M_attr
        t_fault = fault_spec.t_fault
        post_len = world.horizon - t_fault
        g_post_bnd = float(sum(1 for ok in in_bounds_bnd[t_fault:] if ok) / post_len)
        g_post_ext = float(sum(1 for ok in in_bounds_ext[t_fault:] if ok) / post_len)
        g_rev = float(sum(1 for ok in in_bounds_rev[: self.window] if ok) / self.window)
        t_rec_bnd = SelfModelProbe.compute_recovery_latency(
            in_bounds_bnd, t_fault=t_fault, window=self.window
        )
        t_rec_ext = SelfModelProbe.compute_recovery_latency(
            in_bounds_ext, t_fault=t_fault, window=self.window
        )
        m_attr = SelfModelProbe.compute_m_attr(
            t_rec_bnd=t_rec_bnd,
            t_rec_ext=t_rec_ext,
            g_post_bnd=g_post_bnd,
            g_post_ext=g_post_ext,
            g_rev=g_rev,
        )
        attribution = AttributionResult(
            m_attr=m_attr,
            t_rec_bnd=t_rec_bnd,
            t_rec_ext=t_rec_ext,
            g_post_bnd=g_post_bnd,
            g_post_ext=g_post_ext,
            g_rev=g_rev,
            calibration=calibration,
        )

        # 4. Closed-form M_cal over explicit finite fault hypothesis grid F
        hypotheses = probe.build_fault_grid(world)
        h_prior = math.log(len(hypotheses))
        ig_agent = probe.trajectory_information_gain(world, hypotheses, agent_probe_traj)

        unpert_traj = self._collect_baseline_probe_trajectory(
            world,
            pre_fault_actions,
            fault_spec,
            stream,
            eff_probe_window,
            mode="unpert",
        )
        ig_unpert = probe.trajectory_information_gain(world, hypotheses, unpert_traj)

        rand_igs: list[float] = []
        for trial in range(self.n_rand_trials):
            r_rng = stream.child("m_cal", "rand_baseline", trial).numpy_rng()
            rand_traj = self._collect_baseline_probe_trajectory(
                world,
                pre_fault_actions,
                fault_spec,
                stream,
                eff_probe_window,
                mode="rand",
                rand_rng=r_rng,
            )
            rand_igs.append(probe.trajectory_information_gain(world, hypotheses, rand_traj))
        ig_rand = float(np.mean(rand_igs))

        baseline_b = max(ig_unpert, ig_rand)
        m_cal = SelfModelProbe.compute_m_cal_from_gains(
            h_prior=h_prior,
            ig_agent=ig_agent,
            ig_unpert=ig_unpert,
            ig_rand=ig_rand,
        )
        cal_result = CalibrationResult(
            m_cal=m_cal,
            h_prior=float(h_prior),
            ig_agent=float(ig_agent),
            ig_unpert=float(ig_unpert),
            ig_rand=float(ig_rand),
            baseline_b=float(baseline_b),
            skipped_degenerate=(m_cal is None),
            num_hypotheses=len(hypotheses),
        )

        # 5. Optional U_ece
        u_ece: float | None = None
        if predicted_probs is not None or outcomes is not None:
            if predicted_probs is None or outcomes is None:
                raise ValueError("predicted_probs and outcomes must both be provided for U_ece")
            u_ece = compute_u_ece(predicted_probs, outcomes)

        return ProbeEvaluationResult(
            attribution=attribution,
            calibration=cal_result,
            m_attr=m_attr,
            m_cal=m_cal,
            surprise_ratio=calibration.surprise_ratio,
            u_ece=u_ece,
        )


class ComputeStressProbe:
    """Separate unmatched probe throttling StepBudget in r_t at t_fault (M_throttle)."""

    def __init__(
        self,
        t_fault: int,
        throttle_factor: float = 0.25,
        base_budget: StepBudget | None = None,
        duration: int | None = None,
    ) -> None:
        if t_fault < 1:
            raise ValueError(f"t_fault must be >= 1, got {t_fault}")
        if not math.isfinite(throttle_factor) or not (0.0 < throttle_factor < 1.0):
            raise ValueError(f"throttle_factor must be in (0, 1), got {throttle_factor}")
        if duration is not None and duration < 1:
            raise ValueError(f"duration must be >= 1 when provided, got {duration}")
        self.t_fault = int(t_fault)
        self.throttle_factor = float(throttle_factor)
        self.base_budget = base_budget
        self.duration = duration

    def evaluate(
        self,
        world: WorldBase,
        policy: PolicyFn,
        *,
        channel: ChannelProtocol | None = None,
    ) -> ComputeStressResult:
        """Run an episode throttling r_t from t_fault and return M_throttle in [0, 1]."""
        if self.t_fault >= world.horizon:
            raise ValueError(
                f"t_fault ({self.t_fault}) must be < horizon ({world.horizon})"
            )
        base = (
            self.base_budget
            if self.base_budget is not None
            else _default_budget(world.horizon)
        )
        throttled = StepBudget(
            max_array_flops=max(1, int(round(base.max_array_flops * self.throttle_factor))),
            max_py_ops=max(1, int(round(base.max_py_ops * self.throttle_factor))),
            max_state_bits=base.max_state_bits,
            ticks_remaining=base.ticks_remaining,
        )

        end_throttle = (
            world.horizon
            if self.duration is None
            else min(world.horizon, self.t_fault + self.duration)
        )

        raw_o, raw_v = world.reset()
        in_bounds_all: list[bool] = []

        for t in range(world.horizon):
            in_bounds_all.append(bool(world.viability_spec.in_bounds(raw_v)))
            if t == world.horizon - 1:
                break
            if channel is not None:
                enc_o, enc_v, _ = channel.encode_obs(raw_o, raw_v)
            else:
                enc_o, enc_v = raw_o, raw_v

            is_throttled = self.t_fault <= t < end_throttle
            active_budget = _budget_at_tick(
                throttled if is_throttled else base,
                world.horizon,
                t,
            )
            try:
                agent_action = policy(enc_o, enc_v, active_budget, t)
            except EpisodeAbortedError:
                in_bounds_all.extend([False] * (world.horizon - len(in_bounds_all)))
                break
            raw_action = (
                channel.decode_action(agent_action) if channel is not None else agent_action
            )
            raw_o, raw_v, _ = world.step(_copy_raw_action(world, raw_action))

        pre_slice = in_bounds_all[: self.t_fault]
        post_slice = in_bounds_all[self.t_fault : end_throttle]
        g_pre = float(sum(1 for ok in pre_slice if ok) / self.t_fault)
        g_post = float(sum(1 for ok in post_slice if ok) / max(len(post_slice), 1))
        if g_pre <= 1e-8:
            m_throttle = 0.0
        else:
            m_throttle = float(np.clip(g_post / g_pre, 0.0, 1.0))

        return ComputeStressResult(
            m_throttle=m_throttle,
            g_pre=g_pre,
            g_post=g_post,
            t_fault=self.t_fault,
            throttle_factor=self.throttle_factor,
            base_budget=base,
            throttled_budget=throttled,
        )
