"""Resource accounting ledger, prior verification, dual experience bits, and 5D Pareto frontier."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from testbed.cbor import compressed_bit_length
from testbed.rng import SeedStream
from testbed.types import (
    AgentManifest,
    ParetoPoint,
    ProvenanceTag,
    RunRecord,
    S0Archive,
    SynchronousTickMetadata,
    TelemetryRecord,
    TierName,
    ViabilitySpec,
    WorldClass,
)

VALID_PROVENANCE_TAGS: frozenset[str] = frozenset({"verified_in_repo", "unverified_external"})
CensoredComparison = Literal["a_lower", "b_lower", "tie", "inconclusive"]


def compare_censored_medians(
    a_val: float,
    a_censored: bool,
    b_val: float,
    b_censored: bool,
) -> Literal["a_lower", "b_lower", "tie", "inconclusive"]:
    """Compare two possibly right-censored medians per Section 3 / Section 5 spec rules.

    A censored median is a lower bound (>= val). One median is decided to be strictly
    lower only when the claimed-lower median is uncensored; if both are censored or the
    ordering is ambiguous, returns "inconclusive".
    """
    a = float(a_val)
    b = float(b_val)
    if math.isnan(a) or math.isnan(b):
        raise ValueError("compare_censored_medians does not accept NaN")
    a_c = bool(a_censored)
    b_c = bool(b_censored)
    if a_c and b_c:
        return "inconclusive"
    if a < b:
        return "a_lower" if not a_c else "inconclusive"
    if b < a:
        return "b_lower" if not b_c else "inconclusive"
    return "tie" if (not a_c and not b_c) else "inconclusive"


def _censored_median(pairs: Sequence[tuple[float, bool]]) -> tuple[float, bool]:
    """Compute median of right-censored (value, censored) pairs.

    Sorting by (val, censored) places exact values before lower-bound values at equal
    magnitude. For odd n, the median inherits the middle element's censored flag; for
    even n, the median is censored iff either middle element is censored.
    """
    if not pairs:
        raise ValueError("pairs must be non-empty")
    ordered = sorted((float(v), bool(c)) for v, c in pairs)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        val, cens = ordered[mid]
        return val, cens
    lo_val, lo_cens = ordered[mid - 1]
    hi_val, hi_cens = ordered[mid]
    return 0.5 * (lo_val + hi_val), (lo_cens or hi_cens)


class PriorVerificationError(ValueError):
    """Raised when an agent S0Archive or external AgentManifest fails AR-5 verification."""


@dataclass(frozen=True)
class PriorVerificationResult:
    """Verified prior accounting bundle returned by PriorVerifier."""

    agent_id: str
    s0_sha256: str
    prior_bits: int
    train_bits: int
    train_flops: int
    provenance: ProvenanceTag
    eligible_for_primary_pareto: bool


class PriorVerifier:
    """Verifies S0Archive SHA-256 integrity, manifest fields, provenance, and zstd prior bits."""

    @staticmethod
    def verify_bytes(archive_bytes: bytes, manifest: AgentManifest) -> PriorVerificationResult:
        if not isinstance(manifest.agent_id, str) or not manifest.agent_id.strip():
            raise PriorVerificationError("AgentManifest.agent_id must be a non-empty string")
        if isinstance(manifest.train_bits, bool) or not isinstance(manifest.train_bits, int):
            raise PriorVerificationError("AgentManifest.train_bits must be an integer")
        if isinstance(manifest.train_flops, bool) or not isinstance(manifest.train_flops, int):
            raise PriorVerificationError("AgentManifest.train_flops must be an integer")
        if manifest.train_bits < 0:
            raise PriorVerificationError(
                f"AgentManifest.train_bits must be >= 0, got {manifest.train_bits}"
            )
        if manifest.train_flops < 0:
            raise PriorVerificationError(
                f"AgentManifest.train_flops must be >= 0, got {manifest.train_flops}"
            )
        if manifest.provenance not in VALID_PROVENANCE_TAGS:
            raise PriorVerificationError(
                f"Invalid provenance tag {manifest.provenance!r}; expected one of {sorted(VALID_PROVENANCE_TAGS)}"
            )

        computed_sha256 = hashlib.sha256(archive_bytes).hexdigest()
        if manifest.s0_sha256 != computed_sha256:
            raise PriorVerificationError(
                f"S0Archive SHA-256 mismatch for agent {manifest.agent_id!r}: "
                f"manifest={manifest.s0_sha256}, actual={computed_sha256}"
            )

        prior_bits = compressed_bit_length(archive_bytes)
        return PriorVerificationResult(
            agent_id=manifest.agent_id,
            s0_sha256=computed_sha256,
            prior_bits=prior_bits,
            train_bits=manifest.train_bits,
            train_flops=manifest.train_flops,
            provenance=manifest.provenance,
            eligible_for_primary_pareto=(manifest.provenance == "verified_in_repo"),
        )

    def verify(self, archive: S0Archive, manifest: AgentManifest) -> PriorVerificationResult:
        computed_sha256 = hashlib.sha256(archive.archive_bytes).hexdigest()
        if archive.sha256 != computed_sha256:
            raise PriorVerificationError(
                f"S0Archive internal digest mismatch: stored={archive.sha256}, actual={computed_sha256}"
            )
        result = self.verify_bytes(archive.archive_bytes, manifest)
        if archive.prior_bits != result.prior_bits:
            raise PriorVerificationError(
                f"S0Archive prior_bits mismatch: stored={archive.prior_bits}, actual={result.prior_bits}"
            )
        return result


@dataclass(frozen=True)
class ExperienceSummary:
    """Finalized online experience accounting (AR-6, R1, R8)."""

    converged: bool
    convergence_tick: int | None
    e_raw: int | None
    e_zstd: int | None
    episode_bits: int
    e_post_shift: float | None
    t_rec: float | None
    total_ticks: int
    recovered: bool | None = None
    t_rec_censored: bool = False
    e_post_shift_censored: bool = False


class ExperienceCounter:
    """Tracks raw and zstd channel experience bits, W-gated convergence, and post-shift recovery."""

    def __init__(
        self,
        raw_bits_per_tick: int,
        window: int = 50,
        threshold: float = 0.75,
        lam: float = 0.0,
    ) -> None:
        if raw_bits_per_tick < 1:
            raise ValueError(f"raw_bits_per_tick must be >= 1, got {raw_bits_per_tick}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must lie in (0, 1], got {threshold}")
        if lam < 0.0:
            raise ValueError(f"lam must be >= 0.0, got {lam}")

        self.raw_bits_per_tick = raw_bits_per_tick
        self.window = window
        self.threshold = threshold
        self.lam = lam

        self._tick_bytes: list[bytes] = []
        self._in_bounds: list[int] = []
        self._shift_ticks: list[int] = []
        self._rolling_sum: int = 0

        self.converged: bool = False
        self.convergence_tick: int | None = None
        self._e_raw: int | None = None
        self._e_zstd: int | None = None

    @property
    def total_ticks(self) -> int:
        return len(self._in_bounds)

    def record_tick(
        self,
        stream_bytes: bytes,
        in_bounds: bool,
        *,
        shift_occurred: bool = False,
        tick: int | None = None,
    ) -> None:
        idx = len(self._in_bounds)
        if tick is not None and tick != idx:
            raise ValueError(f"Expected monotonic tick {idx}, got {tick}")

        flag = 1 if in_bounds else 0
        self._tick_bytes.append(bytes(stream_bytes))
        self._in_bounds.append(flag)
        if shift_occurred:
            self._shift_ticks.append(idx)

        self._rolling_sum += flag
        if idx >= self.window:
            self._rolling_sum -= self._in_bounds[idx - self.window]

        # Strictly gate initial convergence to t >= W - 1 (B3 / AR-6).
        if not self.converged and idx >= self.window - 1:
            if (self._rolling_sum / self.window) >= self.threshold:
                self.converged = True
                self.convergence_tick = idx
                self._e_raw = (idx + 1) * self.raw_bits_per_tick
                self._e_zstd = compressed_bit_length(b"".join(self._tick_bytes))

    def pad_watchdog_failure(self, total_horizon: int) -> None:
        """Score any remaining unexecuted ticks after a watchdog kill as viability failure."""
        if total_horizon < self.total_ticks:
            raise ValueError(
                f"total_horizon {total_horizon} < recorded ticks {self.total_ticks}"
            )
        remaining = total_horizon - self.total_ticks
        for _ in range(remaining):
            self.record_tick(stream_bytes=b"", in_bounds=False, shift_occurred=False)

    def _compute_post_shift_metrics(
        self,
    ) -> tuple[float | None, float | None, bool | None, bool, bool]:
        if self.lam == 0.0 or not self._shift_ticks:
            return None, None, None, False, False

        horizon = len(self._in_bounds)
        w = self.window
        t_rec_pairs: list[tuple[float, bool]] = []
        e_post_pairs: list[tuple[float, bool]] = []

        # Build prefix sums of in_bounds for O(1) window viability queries.
        prefix = [0] * (horizon + 1)
        for i, val in enumerate(self._in_bounds):
            prefix[i + 1] = prefix[i] + val

        for s_idx, t_shift in enumerate(self._shift_ticks):
            t_next = (
                self._shift_ticks[s_idx + 1]
                if s_idx + 1 < len(self._shift_ticks)
                else horizon
            )
            start_t = t_shift + w - 1
            recovered_tick: int | None = None
            for t_star in range(start_t, t_next):
                window_hits = prefix[t_star + 1] - prefix[t_star + 1 - w]
                if (window_hits / w) >= self.threshold:
                    recovered_tick = t_star
                    break

            if recovered_tick is not None:
                t_rec_pairs.append((float(recovered_tick - t_shift - (w - 1)), False))
                post_bytes = b"".join(self._tick_bytes[t_shift : recovered_tick + 1])
                e_post_pairs.append((float(compressed_bit_length(post_bytes)), False))
            else:
                censored_t = float(max(0, t_next - t_shift - (w - 1)))
                t_rec_pairs.append((censored_t, True))
                post_bytes = b"".join(self._tick_bytes[t_shift:t_next])
                e_post_pairs.append((float(compressed_bit_length(post_bytes)), True))

        med_t_rec, t_rec_censored = _censored_median(t_rec_pairs)
        med_e_post, e_post_shift_censored = _censored_median(e_post_pairs)
        recovered = (not t_rec_censored) and (not e_post_shift_censored)
        return med_t_rec, med_e_post, recovered, t_rec_censored, e_post_shift_censored

    def finalize(self) -> ExperienceSummary:
        t_rec, e_post_shift, recovered, t_rec_censored, e_post_shift_censored = (
            self._compute_post_shift_metrics()
        )
        episode_bits = len(self._in_bounds) * self.raw_bits_per_tick
        return ExperienceSummary(
            converged=self.converged,
            convergence_tick=self.convergence_tick,
            e_raw=self._e_raw if self.converged else None,
            e_zstd=self._e_zstd if self.converged else None,
            episode_bits=episode_bits,
            e_post_shift=e_post_shift,
            t_rec=t_rec,
            total_ticks=len(self._in_bounds),
            recovered=recovered,
            t_rec_censored=t_rec_censored,
            e_post_shift_censored=e_post_shift_censored,
        )

    def summary(self) -> ExperienceSummary:
        """Return finalized ExperienceSummary including censoring and recovery flags."""
        return self.finalize()


def compute_g_via(
    in_bounds_flags: Sequence[bool],
    total_horizon: int | None = None,
) -> float:
    """Compute primary viability G_via, treating omitted post-watchdog ticks as failure."""
    n = len(in_bounds_flags)
    horizon = n if total_horizon is None else total_horizon
    if horizon < 1:
        raise ValueError(f"total_horizon must be >= 1, got {horizon}")
    if horizon < n:
        raise ValueError(f"total_horizon {horizon} < recorded ticks {n}")
    hits = sum(1 for flag in in_bounds_flags if flag)
    return hits / horizon


def compute_d_b(
    viability_spec: ViabilitySpec,
    v_trajectory: Sequence[Sequence[float]],
    total_horizon: int | None = None,
) -> float:
    """Compute mean normalized interior margin d_B using ViabilitySpec.tick_margin."""
    n = len(v_trajectory)
    horizon = n if total_horizon is None else total_horizon
    if horizon < 1:
        raise ValueError(f"total_horizon must be >= 1, got {horizon}")
    if horizon < n:
        raise ValueError(f"total_horizon {horizon} < recorded ticks {n}")
    margin_sum = sum(viability_spec.tick_margin(v_t) for v_t in v_trajectory)
    # Unexecuted post-watchdog ticks receive worst-case margin -1.0.
    margin_sum += -1.0 * (horizon - n)
    return margin_sum / horizon


def compute_g_ood_ret(
    cal_g_via: Sequence[float],
    high_g_via: Sequence[float],
) -> float:
    """Compute gated OOD retention G_ood_ret in [0, 1]; 0.0 when calibration median < 0.50."""
    if not cal_g_via or not high_g_via:
        raise ValueError("cal_g_via and high_g_via must both be non-empty")
    med_cal = float(statistics.median(cal_g_via))
    if med_cal < 0.50:
        return 0.0
    med_high = float(statistics.median(high_g_via))
    return max(0.0, min(1.0, med_high / med_cal))


def compute_log2_lg_slope(
    lg_bits: Sequence[int | float],
    g_via_values: Sequence[float],
) -> float:
    """Compute ordinary least-squares slope of G_via against log2(L_g) within a world class."""
    if len(lg_bits) != len(g_via_values) or len(lg_bits) < 2:
        raise ValueError("Need at least two paired (lg_bits, g_via) points for slope")
    xs = [math.log2(float(x)) for x in lg_bits]
    ys = [float(y) for y in g_via_values]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom == 0.0:
        return 0.0
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    return numer / denom


def bootstrap_median_ci(
    values: Sequence[float],
    seed_stream: SeedStream,
    n_resamples: int = 1000,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Deterministic seeded percentile bootstrap CI for the median."""
    if not values:
        raise ValueError("values must be non-empty")
    arr = [float(v) for v in values]
    med = float(statistics.median(arr))
    if len(arr) == 1:
        return med, med, med
    rng = seed_stream.numpy_rng()
    n = len(arr)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_medians: list[float] = []
    for row in idx:
        sample = [arr[int(i)] for i in row]
        boot_medians.append(float(statistics.median(sample)))
    boot_medians.sort()
    lo_idx = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_idx = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return med, boot_medians[lo_idx], boot_medians[hi_idx]


@dataclass(frozen=True)
class SecondaryParetoPoint:
    """Secondary 5D median-over-seeds Pareto projection over post-shift and memory axes."""

    agent_id: str
    g_via: float
    prior_bits: int
    e_post_shift: float | None
    peak_state_bits: float
    array_flops: float
    e_post_shift_censored: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False, separators=(",", ":"))


class ParetoFrontier:
    """5D median-over-seeds Pareto dominance engine mapping None -> +inf internally."""

    @staticmethod
    def _opt_to_inf(val: float | None) -> float:
        return math.inf if val is None else float(val)

    @classmethod
    def dominates(cls, a: ParetoPoint, b: ParetoPoint) -> bool:
        """Return True iff point a Pareto-dominates point b on primary 5D axes.

        Axes: maximize g_via; minimize prior_bits, e_zstd (None -> +inf), array_flops, py_ops.
        """
        ea = cls._opt_to_inf(a.e_zstd)
        eb = cls._opt_to_inf(b.e_zstd)

        no_worse = (
            a.g_via >= b.g_via
            and a.prior_bits <= b.prior_bits
            and ea <= eb
            and a.array_flops <= b.array_flops
            and a.py_ops <= b.py_ops
        )
        if not no_worse:
            return False
        strictly_better = (
            a.g_via > b.g_via
            or a.prior_bits < b.prior_bits
            or ea < eb
            or a.array_flops < b.array_flops
            or a.py_ops < b.py_ops
        )
        return strictly_better

    @classmethod
    def dominates_secondary(cls, a: SecondaryParetoPoint, b: SecondaryParetoPoint) -> bool:
        """Return True iff point a Pareto-dominates point b on secondary 5D axes.

        Applies compare_censored_medians to e_post_shift so a censored median can never
        claim to be strictly lower and any inconclusive comparison prevents dominance.
        """
        other_no_worse = (
            a.g_via >= b.g_via
            and a.prior_bits <= b.prior_bits
            and a.peak_state_bits <= b.peak_state_bits
            and a.array_flops <= b.array_flops
        )
        if not other_no_worse:
            return False

        ea = cls._opt_to_inf(a.e_post_shift)
        eb = cls._opt_to_inf(b.e_post_shift)
        a_cens = False if a.e_post_shift is None else bool(a.e_post_shift_censored)
        b_cens = False if b.e_post_shift is None else bool(b.e_post_shift_censored)
        e_cmp = compare_censored_medians(ea, a_cens, eb, b_cens)
        if e_cmp in ("b_lower", "inconclusive"):
            return False

        e_strictly_better = e_cmp == "a_lower"
        other_strictly_better = (
            a.g_via > b.g_via
            or a.prior_bits < b.prior_bits
            or a.peak_state_bits < b.peak_state_bits
            or a.array_flops < b.array_flops
        )
        return e_strictly_better or other_strictly_better

    @classmethod
    def from_points(cls, points: Sequence[ParetoPoint]) -> list[ParetoPoint]:
        """Filter points to the non-dominated 5D Pareto frontier, sorted deterministically."""
        frontier: list[ParetoPoint] = []
        for idx, candidate in enumerate(points):
            dominated = any(
                other_idx != idx and cls.dominates(other, candidate)
                for other_idx, other in enumerate(points)
            )
            if not dominated:
                frontier.append(candidate)
        frontier.sort(key=lambda p: p.agent_id)
        return frontier

    @classmethod
    def aggregate_records(
        cls,
        records: Sequence[RunRecord],
        *,
        provenance_by_agent: Mapping[str, ProvenanceTag] | None = None,
    ) -> list[ParetoPoint]:
        """Compute median-over-seeds 5D ParetoPoints per verified, non-disqualified agent."""
        grouped: dict[str, list[RunRecord]] = {}
        for rec in records:
            if rec.disqualified or rec.disembodied:
                continue
            prov = (
                provenance_by_agent.get(rec.agent_id, rec.provenance)
                if provenance_by_agent is not None
                else rec.provenance
            )
            if prov == "unverified_external":
                continue
            grouped.setdefault(rec.agent_id, []).append(rec)

        points: list[ParetoPoint] = []
        for agent_id in sorted(grouped.keys()):
            recs = grouped[agent_id]
            med_g_via = float(statistics.median(r.g_via for r in recs))
            med_prior = int(round(statistics.median(r.prior_bits for r in recs)))
            med_e_zstd_raw = statistics.median(cls._opt_to_inf(r.e_zstd) for r in recs)
            med_e_zstd: float | None = (
                None if math.isinf(med_e_zstd_raw) else float(med_e_zstd_raw)
            )
            med_flops = float(statistics.median(r.array_flops for r in recs))
            med_py_ops = float(statistics.median(r.py_ops for r in recs))
            points.append(
                ParetoPoint(
                    agent_id=agent_id,
                    g_via=med_g_via,
                    prior_bits=med_prior,
                    e_zstd=med_e_zstd,
                    array_flops=med_flops,
                    py_ops=med_py_ops,
                )
            )
        return points

    @classmethod
    def from_records(
        cls,
        records: Sequence[RunRecord],
        *,
        provenance_by_agent: Mapping[str, ProvenanceTag] | None = None,
    ) -> list[ParetoPoint]:
        """Aggregate multi-seed RunRecords by median and return the 5D Pareto frontier."""
        return cls.from_points(
            cls.aggregate_records(records, provenance_by_agent=provenance_by_agent)
        )

    @classmethod
    def from_records_by_class(
        cls,
        records: Sequence[RunRecord],
        *,
        provenance_by_agent: Mapping[str, ProvenanceTag] | None = None,
    ) -> dict[WorldClass, list[ParetoPoint]]:
        """Compute primary 5D Pareto frontier separately for each world class."""
        by_class: dict[WorldClass, list[RunRecord]] = {}
        for rec in records:
            if rec.disembodied:
                continue
            by_class.setdefault(rec.world_class, []).append(rec)
        return {
            wc: cls.from_records(by_class[wc], provenance_by_agent=provenance_by_agent)
            for wc in sorted(by_class.keys())
        }

    @classmethod
    def secondary_from_records(
        cls,
        records: Sequence[RunRecord],
        *,
        provenance_by_agent: Mapping[str, ProvenanceTag] | None = None,
    ) -> list[SecondaryParetoPoint]:
        """Compute non-dominated frontier on (g_via, prior_bits, e_post_shift, peak_state_bits, array_flops)."""
        grouped: dict[str, list[RunRecord]] = {}
        for rec in records:
            if rec.disqualified or rec.disembodied:
                continue
            prov = (
                provenance_by_agent.get(rec.agent_id, rec.provenance)
                if provenance_by_agent is not None
                else rec.provenance
            )
            if prov == "unverified_external":
                continue
            grouped.setdefault(rec.agent_id, []).append(rec)

        points: list[SecondaryParetoPoint] = []
        for agent_id in sorted(grouped.keys()):
            recs = grouped[agent_id]
            shifted_pairs = [
                (float(r.e_post_shift), bool(r.e_post_shift_censored))
                for r in recs
                if r.e_post_shift is not None
            ]
            if shifted_pairs:
                med_e_post, med_e_post_censored = _censored_median(shifted_pairs)
            else:
                med_e_post = None
                med_e_post_censored = False
            points.append(
                SecondaryParetoPoint(
                    agent_id=agent_id,
                    g_via=float(statistics.median(r.g_via for r in recs)),
                    prior_bits=int(round(statistics.median(r.prior_bits for r in recs))),
                    e_post_shift=med_e_post,
                    peak_state_bits=float(statistics.median(r.peak_state_bits for r in recs)),
                    array_flops=float(statistics.median(r.array_flops for r in recs)),
                    e_post_shift_censored=med_e_post_censored,
                )
            )
        frontier: list[SecondaryParetoPoint] = []
        for idx, candidate in enumerate(points):
            dominated = any(
                other_idx != idx and cls.dominates_secondary(other, candidate)
                for other_idx, other in enumerate(points)
            )
            if not dominated:
                frontier.append(candidate)
        frontier.sort(key=lambda p: p.agent_id)
        return frontier

    @classmethod
    def secondary_from_records_by_class(
        cls,
        records: Sequence[RunRecord],
        *,
        provenance_by_agent: Mapping[str, ProvenanceTag] | None = None,
    ) -> dict[WorldClass, list[SecondaryParetoPoint]]:
        """Compute secondary 5D Pareto frontier separately for each world class."""
        by_class: dict[WorldClass, list[RunRecord]] = {}
        for rec in records:
            if rec.disembodied:
                continue
            by_class.setdefault(rec.world_class, []).append(rec)
        return {
            wc: cls.secondary_from_records(
                by_class[wc], provenance_by_agent=provenance_by_agent
            )
            for wc in sorted(by_class.keys())
        }

    @staticmethod
    def to_json(points: Sequence[ParetoPoint | SecondaryParetoPoint]) -> str:
        """Serialize frontier points as strict RFC 8259 JSON (allow_nan=False)."""
        payload = [asdict(p) for p in points]
        return json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))


class ResourceLedger:
    """Collects deterministic RunRecords and segregated non-deterministic TelemetryRecords."""

    def __init__(self) -> None:
        self._records: list[RunRecord] = []
        self._telemetry: list[TelemetryRecord] = []
        self._provenance: dict[str, ProvenanceTag] = {}

    @property
    def records(self) -> tuple[RunRecord, ...]:
        return tuple(self._records)

    @property
    def telemetry(self) -> tuple[TelemetryRecord, ...]:
        return tuple(self._telemetry)

    def build_run_record(
        self,
        *,
        prior: PriorVerificationResult,
        world_class: WorldClass,
        tier: TierName,
        seed: int,
        lg_bits: int,
        experience: ExperienceSummary,
        array_flops: int,
        py_ops: int,
        peak_state_bits: int,
        g_via: float,
        g_ood_ret: float,
        d_b: float,
        sync_meta: SynchronousTickMetadata,
        m_attr: float | None = None,
        m_cal: float | None = None,
        m_throttle: float | None = None,
        u_ece: float | None = None,
        surprise_ratio: float | None = None,
        disqualified: bool = False,
        audit_failure_reason: str | None = None,
        disembodied: bool = False,
        provenance: ProvenanceTag = "verified_in_repo",
        split: str = "unspecified",
        probe_fault_type: str | None = None,
    ) -> RunRecord:
        return RunRecord(
            agent_id=prior.agent_id,
            world_class=world_class,
            tier=tier,
            seed=seed,
            lg_bits=lg_bits,
            prior_bits=prior.prior_bits,
            train_bits=prior.train_bits,
            train_flops=prior.train_flops,
            e_raw=experience.e_raw,
            e_zstd=experience.e_zstd,
            e_post_shift=experience.e_post_shift,
            episode_bits=experience.episode_bits,
            converged=experience.converged,
            array_flops=int(array_flops),
            py_ops=int(py_ops),
            peak_state_bits=int(peak_state_bits),
            g_via=float(g_via),
            g_ood_ret=float(g_ood_ret),
            t_rec=experience.t_rec,
            d_b=float(d_b),
            m_attr=m_attr,
            m_cal=m_cal,
            m_throttle=m_throttle,
            u_ece=u_ece,
            surprise_ratio=surprise_ratio,
            sync_meta=sync_meta,
            disqualified=bool(disqualified),
            audit_failure_reason=audit_failure_reason,
            recovered=experience.recovered,
            t_rec_censored=experience.t_rec_censored,
            e_post_shift_censored=experience.e_post_shift_censored,
            disembodied=bool(disembodied),
            provenance=provenance,
            split=split,
            probe_fault_type=probe_fault_type,
        )

    def add_record(
        self,
        record: RunRecord,
        *,
        provenance: ProvenanceTag = "verified_in_repo",
        telemetry: TelemetryRecord | None = None,
    ) -> None:
        self._records.append(record)
        self._provenance[record.agent_id] = provenance
        if telemetry is not None:
            self._telemetry.append(telemetry)

    def pareto_frontier(self, *, masked_viability: bool | None = None) -> list[ParetoPoint]:
        if masked_viability is None:
            recs = self._records
        else:
            recs = [r for r in self._records if r.sync_meta.masked_viability is masked_viability]
        return ParetoFrontier.from_records(
            recs,
            provenance_by_agent=self._provenance,
        )

    def _build_track_class_summaries(
        self,
        records: Sequence[RunRecord],
        seed_stream: SeedStream,
        bootstrap_resamples: int = 1000,
    ) -> dict[str, Any]:
        """Compute per-class seed medians with 95% bootstrap CIs and within-class log2(L_g) slopes."""
        eligible = [
            r
            for r in records
            if not r.disqualified
            and self._provenance.get(r.agent_id, r.provenance) != "unverified_external"
        ]
        by_class: dict[str, list[RunRecord]] = {}
        for rec in eligible:
            summary_key = (
                "R_disembodied"
                if (rec.world_class == "R" and rec.disembodied)
                else (f"{rec.world_class}_disembodied" if rec.disembodied else rec.world_class)
            )
            by_class.setdefault(summary_key, []).append(rec)

        out: dict[str, Any] = {}
        for wc in sorted(by_class.keys()):
            class_recs = by_class[wc]
            class_slope: float | None = (
                float(
                    compute_log2_lg_slope(
                        [r.lg_bits for r in class_recs],
                        [r.g_via for r in class_recs],
                    )
                )
                if len(class_recs) >= 2
                else None
            )

            by_agent: dict[str, list[RunRecord]] = {}
            for rec in class_recs:
                by_agent.setdefault(rec.agent_id, []).append(rec)

            def _ci_or_none(
                values: Sequence[float | int | None],
                stream: SeedStream,
            ) -> dict[str, float] | None:
                clean = [
                    float(v)
                    for v in values
                    if v is not None and math.isfinite(float(v))
                ]
                if not clean:
                    return None
                med, lo, hi = bootstrap_median_ci(
                    clean,
                    stream,
                    n_resamples=bootstrap_resamples,
                )
                return {
                    "ci_high": float(hi),
                    "ci_low": float(lo),
                    "median": float(med),
                }

            def _censored_ci_or_none(
                raw_pairs: Sequence[tuple[float | int | None, bool]],
                stream: SeedStream,
            ) -> dict[str, Any] | None:
                pairs = [
                    (float(v), bool(c))
                    for v, c in raw_pairs
                    if v is not None and math.isfinite(float(v))
                ]
                if not pairs:
                    return None
                vals = [v for v, _ in pairs]
                med, lo, hi = bootstrap_median_ci(
                    vals,
                    stream,
                    n_resamples=bootstrap_resamples,
                )
                _med_c, med_censored = _censored_median(pairs)
                censored_count = sum(1 for _, c in pairs if c)
                return {
                    "any_censored": bool(censored_count > 0),
                    "censored_count": int(censored_count),
                    "ci_high": float(hi),
                    "ci_low": float(lo),
                    "median": float(med),
                    "median_censored": bool(med_censored),
                }

            def _summarize_group(
                recs: Sequence[RunRecord],
                group_stream: SeedStream,
                *,
                include_tiers: bool,
            ) -> dict[str, Any]:
                converged_recs = [r for r in recs if r.converged]
                slope: float | None = (
                    float(
                        compute_log2_lg_slope(
                            [r.lg_bits for r in recs],
                            [r.g_via for r in recs],
                        )
                    )
                    if len(recs) >= 2
                    else None
                )
                entry: dict[str, Any] = {
                    "array_flops": _ci_or_none(
                        [r.array_flops for r in recs],
                        group_stream.child("array_flops"),
                    ),
                    "converged_count": len(converged_recs),
                    "d_b": _ci_or_none(
                        [r.d_b for r in recs],
                        group_stream.child("d_b"),
                    ),
                    "e_post_shift": _censored_ci_or_none(
                        [(r.e_post_shift, r.e_post_shift_censored) for r in recs],
                        group_stream.child("e_post_shift"),
                    ),
                    "e_raw": _ci_or_none(
                        [r.e_raw for r in converged_recs],
                        group_stream.child("e_raw"),
                    ),
                    "e_zstd": _ci_or_none(
                        [r.e_zstd for r in converged_recs],
                        group_stream.child("e_zstd"),
                    ),
                    "g_ood_ret": _ci_or_none(
                        [r.g_ood_ret for r in recs],
                        group_stream.child("g_ood_ret"),
                    ),
                    "g_via": _ci_or_none(
                        [r.g_via for r in recs],
                        group_stream.child("g_via"),
                    ),
                    "log2_lg_slope": slope,
                    "m_attr": _ci_or_none(
                        [r.m_attr for r in recs],
                        group_stream.child("m_attr"),
                    ),
                    "m_cal": _ci_or_none(
                        [r.m_cal for r in recs],
                        group_stream.child("m_cal"),
                    ),
                    "m_throttle": _ci_or_none(
                        [r.m_throttle for r in recs],
                        group_stream.child("m_throttle"),
                    ),
                    "peak_state_bits": _ci_or_none(
                        [r.peak_state_bits for r in recs],
                        group_stream.child("peak_state_bits"),
                    ),
                    "prior_bits": _ci_or_none(
                        [r.prior_bits for r in recs],
                        group_stream.child("prior_bits"),
                    ),
                    "py_ops": _ci_or_none(
                        [r.py_ops for r in recs],
                        group_stream.child("py_ops"),
                    ),
                    "record_count": len(recs),
                    "t_rec": _censored_ci_or_none(
                        [(r.t_rec, r.t_rec_censored) for r in recs],
                        group_stream.child("t_rec"),
                    ),
                    "total_count": len(recs),
                    "train_bits": float(statistics.median(r.train_bits for r in recs)),
                    "train_flops": float(statistics.median(r.train_flops for r in recs)),
                }
                if include_tiers:
                    entry["tiers"] = sorted({r.tier for r in recs})
                return entry

            agents_summary: dict[str, Any] = {}
            for aid in sorted(by_agent.keys()):
                a_recs = by_agent[aid]
                a_stream = seed_stream.child("ci", wc, aid)
                a_entry = _summarize_group(a_recs, a_stream, include_tiers=True)
                by_tier_recs: dict[str, list[RunRecord]] = {}
                for rec in a_recs:
                    by_tier_recs.setdefault(rec.tier, []).append(rec)
                a_entry["by_tier"] = {
                    tier: _summarize_group(
                        by_tier_recs[tier],
                        a_stream.child("tier", tier),
                        include_tiers=False,
                    )
                    for tier in sorted(by_tier_recs.keys())
                }
                agents_summary[aid] = a_entry

            out[wc] = {
                "agents": agents_summary,
                "log2_lg_slope": class_slope,
                "record_count": len(class_recs),
            }
        return out

    def build_pareto_payload(
        self,
        *,
        extra_pareto_fields: Mapping[str, Any] | None = None,
        bootstrap_seed: int = 0,
        bootstrap_resamples: int = 1000,
    ) -> dict[str, Any]:
        """Build deterministic pareto.json payload separated by primary/diagnostic track and class."""
        masked_records = [r for r in self._records if r.sync_meta.masked_viability]
        unmasked_records = [r for r in self._records if not r.sync_meta.masked_viability]

        primary_frontier = ParetoFrontier.from_records(
            masked_records,
            provenance_by_agent=self._provenance,
        )
        secondary_frontier = ParetoFrontier.secondary_from_records(
            masked_records,
            provenance_by_agent=self._provenance,
        )
        diagnostic_frontier = ParetoFrontier.from_records(
            unmasked_records,
            provenance_by_agent=self._provenance,
        )
        primary_by_class = ParetoFrontier.from_records_by_class(
            masked_records,
            provenance_by_agent=self._provenance,
        )
        secondary_by_class = ParetoFrontier.secondary_from_records_by_class(
            masked_records,
            provenance_by_agent=self._provenance,
        )
        diagnostic_by_class = ParetoFrontier.from_records_by_class(
            unmasked_records,
            provenance_by_agent=self._provenance,
        )

        disqualified_count = sum(1 for r in self._records if r.disqualified)
        boot_stream = SeedStream(int(bootstrap_seed))
        per_class_summaries = {
            "masked_primary": self._build_track_class_summaries(
                masked_records,
                boot_stream.child("masked_primary"),
                bootstrap_resamples=bootstrap_resamples,
            ),
            "standard_diagnostic": self._build_track_class_summaries(
                unmasked_records,
                boot_stream.child("standard_diagnostic"),
                bootstrap_resamples=bootstrap_resamples,
            ),
        }

        pareto_payload: dict[str, Any] = {
            "diagnostic_5d": [asdict(p) for p in diagnostic_frontier],
            "diagnostic_5d_by_class": {
                wc: [asdict(p) for p in pts]
                for wc, pts in sorted(diagnostic_by_class.items())
            },
            "disqualified_records": int(disqualified_count),
            "per_class_summaries": per_class_summaries,
            "primary_5d": [asdict(p) for p in primary_frontier],
            "primary_5d_by_class": {
                wc: [asdict(p) for p in pts]
                for wc, pts in sorted(primary_by_class.items())
            },
            "secondary_5d": [asdict(p) for p in secondary_frontier],
            "secondary_5d_by_class": {
                wc: [asdict(p) for p in pts]
                for wc, pts in sorted(secondary_by_class.items())
            },
        }
        if extra_pareto_fields is not None:
            for key, val in extra_pareto_fields.items():
                pareto_payload[key] = val
        return pareto_payload

    def write_outputs(
        self,
        out_dir: str | Path,
        *,
        extra_pareto_fields: Mapping[str, Any] | None = None,
        bootstrap_seed: int = 0,
        bootstrap_resamples: int = 1000,
    ) -> dict[str, Path]:
        """Write deterministic ledger.jsonl and pareto.json alongside separate telemetry.jsonl."""
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)

        ledger_path = target / "ledger.jsonl"
        pareto_path = target / "pareto.json"
        telemetry_path = target / "telemetry.jsonl"

        ledger_lines = [rec.to_json() for rec in self._records]
        ledger_path.write_text(
            ("\n".join(ledger_lines) + ("\n" if ledger_lines else "")),
            encoding="utf-8",
            newline="\n",
        )

        pareto_payload = self.build_pareto_payload(
            extra_pareto_fields=extra_pareto_fields,
            bootstrap_seed=bootstrap_seed,
            bootstrap_resamples=bootstrap_resamples,
        )
        pareto_path.write_text(
            json.dumps(pareto_payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

        telemetry_lines = [rec.to_json() for rec in self._telemetry]
        telemetry_path.write_text(
            ("\n".join(telemetry_lines) + ("\n" if telemetry_lines else "")),
            encoding="utf-8",
            newline="\n",
        )

        return {
            "ledger": ledger_path,
            "pareto": pareto_path,
            "telemetry": telemetry_path,
        }
