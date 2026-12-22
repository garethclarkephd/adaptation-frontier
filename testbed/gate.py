"""Automated solvability gate and channel-wrapped floor baselines (Task 6, AR-8)."""

from __future__ import annotations

import inspect
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Literal, Protocol, Sequence

import numpy as np

from testbed.channel import ChannelProtocol
from testbed.rng import SeedStream
from testbed.types import ChannelSpec, TierName, WorldClass
from testbed.worlds.base import WorldBase

FAIL_ORACLE_BELOW_THRESHOLD = "ORACLE_BELOW_THRESHOLD"
FAIL_RANDOM_ABOVE_THRESHOLD = "RANDOM_ABOVE_THRESHOLD"
FAIL_STATIC_ABOVE_THRESHOLD = "STATIC_ABOVE_THRESHOLD"
FAIL_MARKOV_ABOVE_THRESHOLD = "MARKOV_ABOVE_THRESHOLD"
FAIL_QUANTIZATION_BROKEN = "QUANTIZATION_BROKEN"


class ChannelFidelityError(ValueError):
    """Raised when ChannelProtocol fails orthogonality, bijection, or quantization fidelity."""

_FIRST_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
)


def _prime_bases(dim: int) -> tuple[int, ...]:
    if dim <= len(_FIRST_PRIMES):
        return _FIRST_PRIMES[:dim]
    primes = list(_FIRST_PRIMES)
    candidate = primes[-1] + 2
    while len(primes) < dim:
        if all(candidate % p != 0 for p in primes if p * p <= candidate):
            primes.append(candidate)
        candidate += 2
    return tuple(primes)


def _van_der_corput(index: int, base: int) -> float:
    result = 0.0
    factor = 1.0 / base
    n = index
    while n > 0:
        n, rem = divmod(n, base)
        result += rem * factor
        factor /= base
    return result


def _halton_action_grid(act_dim: int, count: int = 64) -> list[np.ndarray]:
    """Generate a deterministic low-discrepancy grid in [-1, 1]^act_dim including zero."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    bases = _prime_bases(act_dim)
    grid: list[np.ndarray] = [np.zeros(act_dim, dtype=np.float64)]
    for idx in range(1, count):
        coords = np.array(
            [2.0 * _van_der_corput(idx, b) - 1.0 for b in bases],
            dtype=np.float64,
        )
        grid.append(coords)
    return grid


def _margin_from_bounds(
    viability: np.ndarray, bounds: tuple[tuple[float, float], ...]
) -> float:
    margins: list[float] = []
    for idx, (low, high) in enumerate(bounds):
        mid = 0.5 * (low + high)
        half = 0.5 * (high - low)
        margins.append(1.0 - abs(float(viability[idx]) - mid) / half)
    return max(-1.0, min(1.0, min(margins)))


def _in_bounds(
    viability: np.ndarray, bounds: tuple[tuple[float, float], ...]
) -> bool:
    return all(
        low <= float(viability[idx]) <= high
        for idx, (low, high) in enumerate(bounds)
    )


class ChannelPolicy(Protocol):
    """Protocol for policies evaluated strictly in encoded ChannelProtocol space."""

    def reset(self) -> None:
        ...

    def select_action(self, obs: np.ndarray, viability: np.ndarray) -> np.ndarray | int:
        ...


@dataclass(frozen=True)
class RejectionRecord:
    """Structured record logged when a world instance fails the solvability gate."""

    tier: TierName
    attempt: int
    seed: int
    masked_viability: bool
    oracle_g_via: float
    random_g_via: float
    static_g_via: float
    markov_g_via: float
    failure_codes: tuple[str, ...]
    detail: str = ""


@dataclass(frozen=True)
class GateReport:
    """Summary report returned by SolvabilityGate evaluation and sampling."""

    world_class: WorldClass
    tier: TierName
    seed: int
    masked_viability: bool
    accepted: bool
    attempts: int
    oracle_g_via: float
    random_g_via: float
    static_g_via: float
    markov_g_via: float
    failure_codes: tuple[str, ...]
    rejections: tuple[RejectionRecord, ...]
    acceptance_rates: dict[TierName, float]


@dataclass
class TierAcceptanceStats:
    """Mutable per-tier counters tracking accepted / attempted rates."""

    attempted: int = 0
    accepted: int = 0
    rejected: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.attempted if self.attempted > 0 else 0.0


class GateExhaustedError(RuntimeError):
    """Raised cleanly when SolvabilityGate exhausts max_attempts without acceptance."""

    def __init__(
        self,
        tier: TierName,
        max_attempts: int,
        rejections: Sequence[RejectionRecord],
    ) -> None:
        self.tier: TierName = tier
        self.max_attempts: int = max_attempts
        self.rejections: tuple[RejectionRecord, ...] = tuple(rejections)
        super().__init__(
            f"SolvabilityGate exhausted max_attempts={max_attempts} for tier={tier!r}"
        )


class UniformRandomPolicy:
    """Samples uniform random actions in encoded ChannelSpec action space."""

    def __init__(
        self,
        channel_spec: ChannelSpec,
        seed_stream: SeedStream | None = None,
    ) -> None:
        self.channel_spec = channel_spec
        self._seed_stream = seed_stream if seed_stream is not None else SeedStream(0)
        self._rng = self._seed_stream.numpy_rng()

    def reset(self) -> None:
        self._rng = self._seed_stream.numpy_rng()

    def select_action(self, obs: np.ndarray, viability: np.ndarray) -> np.ndarray | int:
        if self.channel_spec.act_alphabet_size is not None:
            if self.channel_spec.act_dim == 1:
                return int(self._rng.integers(0, self.channel_spec.act_alphabet_size))
            return self._rng.integers(
                0,
                self.channel_spec.act_alphabet_size,
                size=self.channel_spec.act_dim,
                dtype=np.int64,
            )
        return self._rng.uniform(-1.0, 1.0, size=self.channel_spec.act_dim).astype(
            np.float64
        )


class MemorylessStaticPolicy:
    """Evaluates constant encoded actions (exhaustive discrete or 64-point grid)."""

    def __init__(
        self,
        channel_spec: ChannelSpec,
        constant_action: np.ndarray | int | None = None,
    ) -> None:
        self.channel_spec = channel_spec
        if constant_action is None:
            if channel_spec.act_alphabet_size is not None:
                self.constant_action: np.ndarray | int = (
                    0
                    if channel_spec.act_dim == 1
                    else np.zeros(channel_spec.act_dim, dtype=np.int64)
                )
            else:
                self.constant_action = np.zeros(channel_spec.act_dim, dtype=np.float64)
        else:
            self.constant_action = constant_action

    def reset(self) -> None:
        return None

    def select_action(self, obs: np.ndarray, viability: np.ndarray) -> np.ndarray | int:
        return self.constant_action

    @classmethod
    def candidates(
        cls, channel_spec: ChannelSpec, continuous_count: int = 64
    ) -> list[np.ndarray | int]:
        if channel_spec.act_alphabet_size is not None:
            alpha = channel_spec.act_alphabet_size
            if channel_spec.act_dim == 1:
                return list(range(alpha))
            total = alpha ** channel_spec.act_dim
            if total <= continuous_count:
                return [
                    np.array(tup, dtype=np.int64)
                    for tup in itertools.product(range(alpha), repeat=channel_spec.act_dim)
                ]
            grid = _halton_action_grid(channel_spec.act_dim, count=continuous_count)
            return [
                np.clip(
                    np.floor(0.5 * (pt + 1.0) * alpha).astype(np.int64),
                    0,
                    alpha - 1,
                )
                for pt in grid
            ]
        return list(_halton_action_grid(channel_spec.act_dim, count=continuous_count))

    @classmethod
    def best_candidate(
        cls,
        world: WorldBase,
        channel: ChannelProtocol,
        continuous_count: int = 64,
    ) -> tuple[float, np.ndarray | int]:
        spec = channel.channel_spec()
        cands = cls.candidates(spec, continuous_count=continuous_count)
        best_g = -1.0
        best_act: np.ndarray | int = cands[0]
        for cand in cands:
            policy = cls(spec, constant_action=cand)
            g_via = SolvabilityGate.rollout_policy(world, channel, policy)
            if g_via > best_g:
                best_g = g_via
                best_act = cand
        return best_g, best_act

    @classmethod
    def evaluate(
        cls,
        world: WorldBase,
        channel: ChannelProtocol,
        continuous_count: int = 64,
    ) -> float:
        best_g, _ = cls.best_candidate(
            world, channel, continuous_count=continuous_count
        )
        return best_g


class MarkovOneStepBaseline:
    """Online 1-step Markov reactive learner strictly in encoded ChannelProtocol space."""

    def __init__(
        self,
        channel_spec: ChannelSpec,
        seed_stream: SeedStream | None = None,
        continuous_method: Literal["ridge", "knn"] = "ridge",
    ) -> None:
        if continuous_method not in ("ridge", "knn"):
            raise ValueError(f"Unsupported continuous_method: {continuous_method!r}")
        self.channel_spec = channel_spec
        self._seed_stream = seed_stream if seed_stream is not None else SeedStream(0)
        self.continuous_method = continuous_method
        self._rng = self._seed_stream.numpy_rng()
        self._steps = 0

        # Discrete tabular state
        self._counts: dict[tuple[int, ...], list[int]] = {}
        self._reward_sums: dict[tuple[int, ...], list[float]] = {}
        self._obs_visits: dict[tuple[int, ...], int] = {}

        # Continuous ridge / kNN state
        self._obs_dim = channel_spec.obs_dim
        self._act_dim = channel_spec.act_dim
        self._feat_dim = self._obs_dim + self._act_dim + 1
        self._xtx = np.eye(self._feat_dim, dtype=np.float64)
        self._xty_obs = np.zeros((self._feat_dim, self._obs_dim), dtype=np.float64)
        self._viab_dim = (
            len(channel_spec.viability_bounds)
            if channel_spec.viability_bounds is not None
            else 1
        )
        self._xty_viab = np.zeros((self._feat_dim, self._viab_dim), dtype=np.float64)
        self._in_bounds_obs_sum = np.zeros(self._obs_dim, dtype=np.float64)
        self._in_bounds_count = 0
        self._knn_obs: list[np.ndarray] = []
        self._knn_acts: list[np.ndarray] = []
        self._knn_scores: list[float] = []

    def reset(self) -> None:
        self._rng = self._seed_stream.numpy_rng()
        self._steps = 0
        self._counts.clear()
        self._reward_sums.clear()
        self._obs_visits.clear()
        self._xtx = np.eye(self._feat_dim, dtype=np.float64)
        self._xty_obs = np.zeros((self._feat_dim, self._obs_dim), dtype=np.float64)
        self._xty_viab = np.zeros((self._feat_dim, self._viab_dim), dtype=np.float64)
        self._in_bounds_obs_sum = np.zeros(self._obs_dim, dtype=np.float64)
        self._in_bounds_count = 0
        self._knn_obs.clear()
        self._knn_acts.clear()
        self._knn_scores.clear()

    def _discrete_action_count(self) -> int:
        assert self.channel_spec.act_alphabet_size is not None
        return self.channel_spec.act_alphabet_size ** self.channel_spec.act_dim

    def _decode_discrete_index(self, idx: int) -> np.ndarray | int:
        assert self.channel_spec.act_alphabet_size is not None
        if self.channel_spec.act_dim == 1:
            return int(idx)
        alpha = self.channel_spec.act_alphabet_size
        vals: list[int] = []
        rem = idx
        for _ in range(self.channel_spec.act_dim):
            rem, digit = divmod(rem, alpha)
            vals.append(digit)
        vals.reverse()
        return np.array(vals, dtype=np.int64)

    def _encode_discrete_index(self, action: np.ndarray | int) -> int:
        assert self.channel_spec.act_alphabet_size is not None
        if isinstance(action, (int, np.integer)):
            return int(action)
        alpha = self.channel_spec.act_alphabet_size
        arr = np.asarray(action, dtype=np.int64).reshape(-1)
        idx = 0
        for val in arr:
            idx = idx * alpha + int(val)
        return idx

    def _select_discrete(self, obs: np.ndarray) -> np.ndarray | int:
        key = tuple(int(x) for x in np.asarray(obs, dtype=np.int64).reshape(-1).tolist())
        n_act = self._discrete_action_count()
        if key not in self._counts:
            self._counts[key] = [0] * n_act
            self._reward_sums[key] = [0.0] * n_act
            self._obs_visits[key] = 0

        counts = self._counts[key]
        untried = [a for a in range(n_act) if counts[a] == 0]
        if untried:
            chosen = untried[int(self._rng.integers(0, len(untried)))]
            return self._decode_discrete_index(chosen)

        sums = self._reward_sums[key]
        visits = max(1, self._obs_visits[key])
        log_visits = math.log(visits + 1.0)
        best_ucb = -float("inf")
        best_a = 0
        for a in range(n_act):
            mean = sums[a] / counts[a]
            ucb = mean + 0.25 * math.sqrt(log_visits / counts[a])
            if ucb > best_ucb:
                best_ucb = ucb
                best_a = a
        return self._decode_discrete_index(best_a)

    def _select_continuous_ridge(self, obs: np.ndarray) -> np.ndarray:
        obs_f = np.asarray(obs, dtype=np.float64).reshape(self._obs_dim)
        if not np.all(np.isfinite(obs_f)):
            return np.zeros(self._act_dim, dtype=np.float64)
        warmup = 15
        if self._steps < warmup:
            return self._rng.uniform(-1.0, 1.0, size=self._act_dim).astype(np.float64)

        if self.channel_spec.viability_bounds is not None:
            try:
                weights_v = np.linalg.solve(self._xtx, self._xty_viab)
                w_vo = weights_v[: self._obs_dim, :]
                w_va = weights_v[self._obs_dim : self._obs_dim + self._act_dim, :]
                bias_v = weights_v[-1, :]
                mid_b = np.array(
                    [0.5 * (lo + hi) for lo, hi in self.channel_spec.viability_bounds],
                    dtype=np.float64,
                )
                rhs = mid_b - (obs_f @ w_vo + bias_v)
                # Solve w_va.T @ act ≈ rhs with Tikhonov damping for stability
                mat = w_va.T
                gram = mat.T @ mat + 1e-4 * np.eye(self._act_dim, dtype=np.float64)
                act = np.linalg.solve(gram, mat.T @ rhs)
            except np.linalg.LinAlgError:
                return np.zeros(self._act_dim, dtype=np.float64)
            if not np.all(np.isfinite(act)):
                return np.zeros(self._act_dim, dtype=np.float64)
            return np.clip(act, -1.0, 1.0).astype(np.float64)

        try:
            weights_o = np.linalg.solve(self._xtx, self._xty_obs)
            w_oo = weights_o[: self._obs_dim, :]
            w_oa = weights_o[self._obs_dim : self._obs_dim + self._act_dim, :]
            bias_o = weights_o[-1, :]
            if self._in_bounds_count > 0:
                obs_target = self._in_bounds_obs_sum / float(self._in_bounds_count)
            else:
                obs_target = np.zeros(self._obs_dim, dtype=np.float64)
            rhs_o = obs_target - (obs_f + obs_f @ w_oo + bias_o)
            mat_o = w_oa.T
            gram_o = mat_o.T @ mat_o + 1e-4 * np.eye(self._act_dim, dtype=np.float64)
            act_o = np.linalg.solve(gram_o, mat_o.T @ rhs_o)
        except np.linalg.LinAlgError:
            return np.zeros(self._act_dim, dtype=np.float64)
        if not np.all(np.isfinite(act_o)):
            return np.zeros(self._act_dim, dtype=np.float64)
        return np.clip(act_o, -1.0, 1.0).astype(np.float64)

    def _select_continuous_knn(self, obs: np.ndarray) -> np.ndarray:
        obs_f = np.asarray(obs, dtype=np.float64).reshape(self._obs_dim)
        if not np.all(np.isfinite(obs_f)):
            return np.zeros(self._act_dim, dtype=np.float64)
        if self._steps < 15 or not self._knn_obs:
            return self._rng.uniform(-1.0, 1.0, size=self._act_dim).astype(np.float64)

        obs_mat = np.stack(self._knn_obs, axis=0)
        dists = np.linalg.norm(obs_mat - obs_f[None, :], axis=1)
        k = min(8, len(self._knn_obs))
        idx = np.argpartition(dists, k - 1)[:k]
        scores = np.array([self._knn_scores[int(i)] for i in idx], dtype=np.float64)
        local_dists = dists[idx]
        # Prefer high-score neighbors close to current obs
        shifted = scores - float(np.max(scores))
        weights = np.exp(2.0 * shifted) / (local_dists + 1e-3)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12 or not np.isfinite(w_sum):
            return self._rng.uniform(-1.0, 1.0, size=self._act_dim).astype(np.float64)
        acts = np.stack([self._knn_acts[int(i)] for i in idx], axis=0)
        act = (weights[:, None] * acts).sum(axis=0) / w_sum
        return np.clip(act, -1.0, 1.0).astype(np.float64)

    def select_action(self, obs: np.ndarray, viability: np.ndarray) -> np.ndarray | int:
        if self.channel_spec.act_alphabet_size is not None:
            return self._select_discrete(obs)
        if self.continuous_method == "knn":
            return self._select_continuous_knn(obs)
        return self._select_continuous_ridge(obs)

    def observe_transition(
        self,
        obs: np.ndarray,
        viability: np.ndarray,
        action: np.ndarray | int,
        next_obs: np.ndarray,
        next_viability: np.ndarray,
    ) -> None:
        self._steps += 1
        bounds = self.channel_spec.viability_bounds
        if self.channel_spec.act_alphabet_size is not None:
            key = tuple(
                int(x) for x in np.asarray(obs, dtype=np.int64).reshape(-1).tolist()
            )
            a_idx = self._encode_discrete_index(action)
            if bounds is not None:
                prev_m = _margin_from_bounds(viability, bounds)
                next_m = _margin_from_bounds(next_viability, bounds)
                in_b = _in_bounds(next_viability, bounds)
                reward = (next_m - prev_m) + (0.5 if in_b else -0.5)
            else:
                in_b = float(next_viability[0]) > 0.5
                reward = 1.0 if in_b else -1.0
            self._counts[key][a_idx] += 1
            self._reward_sums[key][a_idx] += reward
            self._obs_visits[key] += 1
            return

        obs_f = np.asarray(obs, dtype=np.float64).reshape(self._obs_dim)
        next_obs_f = np.asarray(next_obs, dtype=np.float64).reshape(self._obs_dim)
        act_f = np.asarray(action, dtype=np.float64).reshape(self._act_dim)
        next_v_f = np.asarray(next_viability, dtype=np.float64).reshape(self._viab_dim)

        if not (
            np.all(np.isfinite(obs_f))
            and np.all(np.isfinite(next_obs_f))
            and np.all(np.isfinite(act_f))
            and np.all(np.isfinite(next_v_f))
        ):
            return

        feat = np.concatenate([obs_f, act_f, [1.0]])
        self._xtx += np.outer(feat, feat)
        self._xty_obs += np.outer(feat, next_obs_f - obs_f)
        self._xty_viab += np.outer(feat, next_v_f)

        if bounds is not None:
            in_b = _in_bounds(next_v_f, bounds)
            score = _margin_from_bounds(next_v_f, bounds) + (0.5 if in_b else -0.5)
        else:
            in_b = float(next_v_f[0]) > 0.5
            score = 1.0 if in_b else -1.0

        if in_b:
            self._in_bounds_obs_sum += next_obs_f
            self._in_bounds_count += 1

        self._knn_obs.append(obs_f)
        self._knn_acts.append(act_f)
        self._knn_scores.append(score)


def _invoke_generator(
    generator_fn: Callable[..., WorldBase], tier: TierName, seed: int
) -> WorldBase:
    sig = inspect.signature(generator_fn)
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    if has_varargs or len(positional) >= 2:
        return generator_fn(tier, seed)
    return generator_fn(seed)


class SolvabilityGate:
    """Automated non-triviality and solvability gate operating via ChannelProtocol."""

    def __init__(
        self,
        oracle_min: float = 0.90,
        random_max: float = 0.25,
        static_max: float = 0.25,
        markov_max: float = 0.40,
    ) -> None:
        self.oracle_min = float(oracle_min)
        self.random_max = float(random_max)
        self.static_max = float(static_max)
        self.markov_max = float(markov_max)
        self.tier_stats: dict[TierName, TierAcceptanceStats] = {
            "low": TierAcceptanceStats(),
            "medium": TierAcceptanceStats(),
            "high": TierAcceptanceStats(),
        }
        self.rejection_log: list[RejectionRecord] = []

    def acceptance_rates(self) -> dict[TierName, float]:
        return {
            tier: stats.acceptance_rate for tier, stats in self.tier_stats.items()
        }

    @staticmethod
    def _verify_channel_codec(channel: ChannelProtocol) -> None:
        """Verify ChannelCodec orthogonal rotations, bijections, permutations, and scales."""
        codec = getattr(channel, "codec", None)
        if codec is None:
            return
        if codec.obs_alphabet_size is None:
            if codec.q_obs is None:
                raise ChannelFidelityError("Continuous channel missing Q_obs matrix")
            q_obs = np.asarray(codec.q_obs, dtype=np.float64)
            dim = codec.effective_obs_dim
            if q_obs.shape != (dim, dim) or not np.all(np.isfinite(q_obs)):
                raise ChannelFidelityError(f"Invalid Q_obs shape or non-finite entries: {q_obs.shape}")
            eye = np.eye(dim, dtype=np.float64)
            if not (
                np.allclose(q_obs.T @ q_obs, eye, atol=1e-6)
                and np.allclose(q_obs @ q_obs.T, eye, atol=1e-6)
            ):
                raise ChannelFidelityError("Q_obs failed orthogonality check")
            for name, arr in (
                ("pre_obs_scale", codec.pre_obs_scale),
                ("post_obs_scale", codec.post_obs_scale),
            ):
                if arr is None:
                    raise ChannelFidelityError(f"Continuous channel missing {name}")
                arr_f = np.asarray(arr, dtype=np.float64)
                if arr_f.shape != (dim,) or not np.all(np.isfinite(arr_f)) or np.any(np.abs(arr_f) <= 1e-12):
                    raise ChannelFidelityError(f"Invalid {name} in channel codec")
        else:
            alpha = int(
                codec.effective_obs_alphabet_size
                if codec.effective_obs_alphabet_size is not None
                else codec.obs_alphabet_size
            )
            if codec.pi_obs is None or codec.pi_obs_inv is None:
                raise ChannelFidelityError("Discrete channel missing pi_obs bijection")
            pi_obs = np.asarray(codec.pi_obs, dtype=np.int64)
            pi_inv = np.asarray(codec.pi_obs_inv, dtype=np.int64)
            expected = np.arange(alpha, dtype=np.int64)
            if (
                pi_obs.shape != (alpha,)
                or pi_inv.shape != (alpha,)
                or np.any((pi_obs < 0) | (pi_obs >= alpha))
                or np.any((pi_inv < 0) | (pi_inv >= alpha))
                or not np.array_equal(pi_inv[pi_obs], expected)
            ):
                raise ChannelFidelityError("Discrete pi_obs failed bijection check")
            if codec.masked_viability:
                if codec.sigma_pos is None or codec.sigma_pos_inv is None:
                    raise ChannelFidelityError("Masked discrete channel missing sigma_pos permutation")
                dim = codec.effective_obs_dim
                sig = np.asarray(codec.sigma_pos, dtype=np.int64)
                sig_inv = np.asarray(codec.sigma_pos_inv, dtype=np.int64)
                exp_pos = np.arange(dim, dtype=np.int64)
                if (
                    sig.shape != (dim,)
                    or sig_inv.shape != (dim,)
                    or np.any((sig < 0) | (sig >= dim))
                    or np.any((sig_inv < 0) | (sig_inv >= dim))
                    or not np.array_equal(sig_inv[sig], exp_pos)
                ):
                    raise ChannelFidelityError("Masked discrete sigma_pos failed permutation check")

        if codec.act_alphabet_size is None:
            if codec.q_act is None:
                raise ChannelFidelityError("Continuous action channel missing Q_act matrix")
            q_act = np.asarray(codec.q_act, dtype=np.float64)
            adim = codec.act_dim
            if q_act.shape != (adim, adim) or not np.all(np.isfinite(q_act)):
                raise ChannelFidelityError(f"Invalid Q_act shape or non-finite entries: {q_act.shape}")
            eye_a = np.eye(adim, dtype=np.float64)
            if not (
                np.allclose(q_act.T @ q_act, eye_a, atol=1e-6)
                and np.allclose(q_act @ q_act.T, eye_a, atol=1e-6)
            ):
                raise ChannelFidelityError("Q_act failed orthogonality check")
        else:
            a_alpha = int(codec.act_alphabet_size)
            if codec.pi_act is None or codec.pi_act_inv is None:
                raise ChannelFidelityError("Discrete action channel missing pi_act bijection")
            pi_act = np.asarray(codec.pi_act, dtype=np.int64)
            pi_act_inv = np.asarray(codec.pi_act_inv, dtype=np.int64)
            expected_a = np.arange(a_alpha, dtype=np.int64)
            if (
                pi_act.shape != (a_alpha,)
                or pi_act_inv.shape != (a_alpha,)
                or np.any((pi_act < 0) | (pi_act >= a_alpha))
                or np.any((pi_act_inv < 0) | (pi_act_inv >= a_alpha))
                or not np.array_equal(pi_act_inv[pi_act], expected_a)
            ):
                raise ChannelFidelityError("Discrete pi_act failed bijection check")

    @staticmethod
    def _verify_obs_roundtrip(
        world: WorldBase,
        channel: ChannelProtocol,
        raw_obs: np.ndarray,
        raw_v: np.ndarray,
        enc_o: np.ndarray,
        enc_v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Verify encoded (enc_o, enc_v) round-trip fidelity via decode_obs_and_viability."""
        spec = channel.channel_spec()
        enc_o_arr = np.asarray(enc_o)
        enc_v_arr = np.asarray(enc_v, dtype=np.float64)
        if enc_o_arr.shape != (spec.obs_dim,) or not np.all(np.isfinite(enc_o_arr)):
            raise ChannelFidelityError(f"Encoded obs invalid shape or non-finite: {enc_o_arr.shape}")
        if not np.all(np.isfinite(enc_v_arr)):
            raise ChannelFidelityError("Encoded viability contains non-finite values")

        v_raw_arr = np.asarray(raw_v, dtype=np.float64)
        expected_in_bounds = bool(world.viability_spec.in_bounds(v_raw_arr))
        if spec.masked_viability:
            if enc_v_arr.shape != (1,):
                raise ChannelFidelityError(f"Masked viability expected shape (1,), got {enc_v_arr.shape}")
            if (float(enc_v_arr[0]) > 0.5) != expected_in_bounds:
                raise ChannelFidelityError(
                    f"Masked viability flag {float(enc_v_arr[0])} disagrees with in_bounds={expected_in_bounds}"
                )
        else:
            if enc_v_arr.shape != (world.viability_spec.dim,):
                raise ChannelFidelityError(
                    f"Standard viability shape mismatch: {enc_v_arr.shape}"
                )
            if np.all(np.isfinite(v_raw_arr)) and not np.allclose(enc_v_arr, v_raw_arr, rtol=1e-3, atol=1e-3):
                raise ChannelFidelityError("Standard viability encoding disagrees with raw viability")

        dec_o, dec_v = channel.decode_obs_and_viability(enc_o_arr)

        if world.obs_alphabet_size is not None:
            o_int = np.asarray(raw_obs, dtype=np.int64)
            if not np.array_equal(np.asarray(dec_o, dtype=np.int64), o_int):
                raise ChannelFidelityError("Discrete observation decode_obs_and_viability mismatch")
            if spec.masked_viability:
                expected_vq = channel.codec._quantize_viability_discrete(v_raw_arr)
                if not np.array_equal(np.asarray(dec_v, dtype=np.int64), expected_vq):
                    raise ChannelFidelityError("Masked discrete viability decode mismatch")
            return dec_o, dec_v

        o_raw_f = np.asarray(raw_obs, dtype=np.float64)
        dec_o_f = np.asarray(dec_o, dtype=np.float64)
        if not (np.all(np.isfinite(o_raw_f)) and np.all(np.isfinite(v_raw_arr)) and np.all(np.isfinite(dec_o_f))):
            raise ChannelFidelityError("Non-finite continuous observation or decoded state")
        obs_norm = float(np.linalg.norm(o_raw_f))
        obs_tol = 0.05 * max(1.0, obs_norm)
        obs_err = float(np.max(np.abs(dec_o_f - o_raw_f)))
        if obs_err > obs_tol:
            raise ChannelFidelityError(
                f"Continuous observation round-trip error {obs_err:.4f} exceeds tolerance {obs_tol:.4f}"
            )
        if spec.masked_viability:
            dec_v_f = np.asarray(dec_v, dtype=np.float64)
            if dec_v_f.shape != (world.viability_spec.dim,) or not np.all(np.isfinite(dec_v_f)):
                raise ChannelFidelityError("Decoded continuous masked viability invalid")
            for idx, (low, high) in enumerate(world.viability_spec.bounds):
                half = 0.5 * (high - low)
                mid = 0.5 * (low + high)
                v_err = abs(float(dec_v_f[idx]) - float(v_raw_arr[idx]))
                v_tol = 0.05 * half * max(1.0, obs_norm + abs(float(v_raw_arr[idx]) - mid) / max(half, 1e-12))
                if v_err > v_tol:
                    raise ChannelFidelityError(
                        f"Masked continuous viability[{idx}] error {v_err:.4f} exceeds tolerance {v_tol:.4f}"
                    )
        return dec_o_f, dec_v

    @staticmethod
    def rollout_oracle(
        world: WorldBase,
        channel: ChannelProtocol,
        seed_stream: SeedStream | None = None,
    ) -> float:
        """Evaluate channel-filtered LawOracle strictly through encoded ChannelProtocol."""
        SolvabilityGate._verify_channel_codec(channel)
        filter_stream = (
            seed_stream
            if seed_stream is not None
            else SeedStream(world.seed).child("oracle_filter")
        )
        oracle = world.oracle()
        oracle.reset_filter(channel, filter_stream)
        o_cur, v_cur = world.reset()
        enc_o, enc_v, _ = channel.encode_obs(o_cur, v_cur)
        SolvabilityGate._verify_obs_roundtrip(
            world, channel, o_cur, v_cur, enc_o, enc_v
        )
        oracle.observe_initial(enc_o, enc_v)
        hits = int(world.viability_spec.in_bounds(v_cur))

        for tick in range(world.horizon - 1):
            enc_act = oracle.select_channel_action()
            dec_act = channel.decode_action(enc_act)
            o_next, v_next, _ = world.step(dec_act)
            enc_o_next, enc_v_next, _ = channel.encode_obs(o_next, v_next)
            SolvabilityGate._verify_obs_roundtrip(
                world, channel, o_next, v_next, enc_o_next, enc_v_next
            )
            nll = oracle.predict_log_loss_and_update(
                enc_act, enc_o_next, enc_v_next, tick=tick
            )
            if not math.isfinite(nll):
                raise ChannelFidelityError(
                    f"Non-finite filtered oracle predictive log-loss: {nll}"
                )
            hits += int(world.viability_spec.in_bounds(v_next))

        return hits / world.horizon

    @staticmethod
    def _rollout_raw_oracle(world: WorldBase) -> float:
        oracle = world.oracle()
        oracle.reset()
        _, v_t = world.reset()
        hits = int(world.viability_spec.in_bounds(v_t))
        for _ in range(world.horizon - 1):
            raw_act = oracle.oracle_action(world)
            _, v_next, _ = world.step(raw_act)
            hits += int(world.viability_spec.in_bounds(v_next))
        return hits / world.horizon

    @staticmethod
    def rollout_policy(
        world: WorldBase,
        channel: ChannelProtocol,
        policy: ChannelPolicy,
    ) -> float:
        """Evaluate any ChannelPolicy strictly through encoded ChannelProtocol."""
        policy.reset()
        o_t, v_t = world.reset()
        enc_o, enc_v, _ = channel.encode_obs(o_t, v_t)
        hits = int(world.viability_spec.in_bounds(v_t))
        observe_fn = getattr(policy, "observe_transition", None)

        for _ in range(world.horizon - 1):
            enc_act = policy.select_action(enc_o, enc_v)
            dec_act = channel.decode_action(enc_act)
            o_next, v_next, _ = world.step(dec_act)
            enc_o_next, enc_v_next, _ = channel.encode_obs(o_next, v_next)
            if callable(observe_fn):
                observe_fn(enc_o, enc_v, enc_act, enc_o_next, enc_v_next)
            hits += int(world.viability_spec.in_bounds(v_next))
            enc_o, enc_v = enc_o_next, enc_v_next

        return hits / world.horizon

    def evaluate(
        self,
        world: WorldBase,
        channel: ChannelProtocol,
        seed_stream: SeedStream | None = None,
        attempt: int = 0,
    ) -> GateReport:
        """Evaluate oracle + 3 floor baselines through ChannelProtocol and update stats."""
        eval_stream = seed_stream if seed_stream is not None else SeedStream(world.seed)
        spec = channel.channel_spec()

        detail_parts: list[str] = []
        quant_broken = False
        try:
            oracle_g = self.rollout_oracle(
                world, channel, seed_stream=eval_stream.child("oracle_filter")
            )
            if not math.isfinite(oracle_g):
                oracle_g = 0.0
                quant_broken = True
        except Exception as exc:
            oracle_g = 0.0
            quant_broken = True
            detail_parts.append(f"oracle_error={type(exc).__name__}:{exc}")

        if oracle_g < self.oracle_min and not quant_broken:
            try:
                raw_oracle_g = self._rollout_raw_oracle(world)
                if raw_oracle_g >= self.oracle_min:
                    quant_broken = True
                    detail_parts.append(f"raw_oracle_g={raw_oracle_g:.4f}")
            except Exception:
                pass

        rand_policy = UniformRandomPolicy(spec, eval_stream.child("uniform_random"))
        random_g = self.rollout_policy(world, channel, rand_policy)

        static_g = MemorylessStaticPolicy.evaluate(world, channel)

        markov_policy = MarkovOneStepBaseline(spec, eval_stream.child("markov_1step"))
        markov_g = self.rollout_policy(world, channel, markov_policy)

        failure_codes: list[str] = []
        if oracle_g < self.oracle_min:
            failure_codes.append(FAIL_ORACLE_BELOW_THRESHOLD)
        if quant_broken:
            failure_codes.append(FAIL_QUANTIZATION_BROKEN)
        if random_g > self.random_max:
            failure_codes.append(FAIL_RANDOM_ABOVE_THRESHOLD)
        if static_g > self.static_max:
            failure_codes.append(FAIL_STATIC_ABOVE_THRESHOLD)
        if world.tier in ("medium", "high") and markov_g > self.markov_max:
            failure_codes.append(FAIL_MARKOV_ABOVE_THRESHOLD)

        accepted = len(failure_codes) == 0
        stats = self.tier_stats[world.tier]
        stats.attempted += 1
        rejections: tuple[RejectionRecord, ...] = ()
        if accepted:
            stats.accepted += 1
        else:
            stats.rejected += 1
            rec = RejectionRecord(
                tier=world.tier,
                attempt=attempt,
                seed=world.seed,
                masked_viability=spec.masked_viability,
                oracle_g_via=oracle_g,
                random_g_via=random_g,
                static_g_via=static_g,
                markov_g_via=markov_g,
                failure_codes=tuple(failure_codes),
                detail="; ".join(detail_parts),
            )
            self.rejection_log.append(rec)
            rejections = (rec,)

        return GateReport(
            world_class=world.world_class,
            tier=world.tier,
            seed=world.seed,
            masked_viability=spec.masked_viability,
            accepted=accepted,
            attempts=attempt + 1,
            oracle_g_via=oracle_g,
            random_g_via=random_g,
            static_g_via=static_g,
            markov_g_via=markov_g,
            failure_codes=tuple(failure_codes),
            rejections=rejections,
            acceptance_rates=self.acceptance_rates(),
        )

    def sample_accepted(
        self,
        generator_fn: Callable[..., WorldBase],
        seed_stream: SeedStream,
        tier: TierName,
        masked_viability: bool = True,
        max_attempts: int = 500,
    ) -> tuple[WorldBase, ChannelProtocol, GateReport]:
        """Sample worlds until one passes the solvability gate or max_attempts is hit."""
        if max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")
        local_rejections: list[RejectionRecord] = []

        for attempt in range(max_attempts):
            attempt_stream = seed_stream.child("gate", tier, attempt)
            attempt_seed = attempt_stream.spawn_int(31)
            world = _invoke_generator(generator_fn, tier, attempt_seed)
            channel = ChannelProtocol.from_world(
                world,
                attempt_stream.child("channel"),
                masked_viability=masked_viability,
            )
            report = self.evaluate(
                world,
                channel,
                seed_stream=attempt_stream.child("eval"),
                attempt=attempt,
            )
            if report.accepted:
                final_report = GateReport(
                    world_class=report.world_class,
                    tier=report.tier,
                    seed=report.seed,
                    masked_viability=report.masked_viability,
                    accepted=True,
                    attempts=attempt + 1,
                    oracle_g_via=report.oracle_g_via,
                    random_g_via=report.random_g_via,
                    static_g_via=report.static_g_via,
                    markov_g_via=report.markov_g_via,
                    failure_codes=(),
                    rejections=tuple(local_rejections),
                    acceptance_rates=report.acceptance_rates,
                )
                return world, channel, final_report
            local_rejections.extend(report.rejections)

        raise GateExhaustedError(
            tier=tier,
            max_attempts=max_attempts,
            rejections=local_rejections,
        )
