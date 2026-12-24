"""Core immutable schemas, canonical S0 archive packing, and strict JSON codecs."""

from __future__ import annotations

import ast
import hashlib
import json
import tarfile
from dataclasses import asdict, dataclass
from io import BytesIO
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from testbed.cbor import canonical_cbor_dumps, compressed_bit_length

WorldClass = Literal["D", "C", "R"]
TierName = Literal["low", "medium", "high"]
BoundType = Literal["interval", "lower_floor"]
ProvenanceTag = Literal["verified_in_repo", "unverified_external"]


def _strict_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))


class _DocstringStripper(ast.NodeTransformer):
    """Remove module, class, and function docstrings prior to ast.unparse."""

    @staticmethod
    def _strip_body(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            rest = body[1:]
            return rest if rest else [ast.Pass()]
        return body

    def visit_Module(self, node: ast.Module) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = self._strip_body(node.body)
        return node


def canonicalize_python_source(source: str) -> str:
    """Strip comments and docstrings and emit canonical Python 3.14 source."""
    tree = ast.parse(source)
    stripped = _DocstringStripper().visit(tree)
    ast.fix_missing_locations(stripped)
    return ast.unparse(stripped) + "\n"


@dataclass(frozen=True)
class ViabilitySpec:
    """Homeostatic survival envelope B with interval or lower_floor scoring and internal v_range."""

    bounds: tuple[tuple[float, float], ...]
    bound_type: BoundType = "interval"
    v_range: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if not self.bounds:
            raise ValueError("ViabilitySpec requires at least one dimension")
        if self.bound_type not in ("interval", "lower_floor"):
            raise ValueError(f"Invalid bound_type: {self.bound_type}")
        for idx, (low, high) in enumerate(self.bounds):
            if not (high > low):
                raise ValueError(f"Bound {idx} requires high > low, got ({low}, {high})")
        if self.v_range is not None:
            if len(self.v_range) != len(self.bounds):
                raise ValueError(
                    f"v_range dim {len(self.v_range)} must match bounds dim {len(self.bounds)}"
                )
            for idx, ((vr_low, vr_high), (low, high)) in enumerate(zip(self.v_range, self.bounds)):
                if not (vr_high > vr_low):
                    raise ValueError(
                        f"v_range[{idx}] requires high > low, got ({vr_low}, {vr_high})"
                    )
                if vr_low > low or vr_high < high:
                    raise ValueError(
                        f"v_range[{idx}] ({vr_low}, {vr_high}) must contain bounds ({low}, {high})"
                    )

    @property
    def effective_v_range(self) -> tuple[tuple[float, float], ...]:
        """Return internal clipping range containing B and initial states (never exposed to agents)."""
        if self.v_range is not None:
            return self.v_range
        out: list[tuple[float, float]] = []
        for low, high in self.bounds:
            span = high - low
            if self.bound_type == "lower_floor":
                out.append((0.0 if low > 0.0 else low - span, high))
            else:
                out.append((low - 2.0 * span, high + 2.0 * span))
        return tuple(out)

    @property
    def dim(self) -> int:
        return len(self.bounds)

    def in_bounds(self, v: Sequence[float]) -> bool:
        if len(v) != len(self.bounds):
            raise ValueError(f"Expected viability dim {len(self.bounds)}, got {len(v)}")
        return all(low <= float(val) <= high for val, (low, high) in zip(v, self.bounds))

    def tick_margin(self, v: Sequence[float]) -> float:
        if len(v) != len(self.bounds):
            raise ValueError(f"Expected viability dim {len(self.bounds)}, got {len(v)}")
        margins: list[float] = []
        for val, (low, high) in zip(v, self.bounds):
            x = float(val)
            if self.bound_type == "interval":
                mid = 0.5 * (low + high)
                half = 0.5 * (high - low)
                mu = 1.0 - abs(x - mid) / half
            else:
                mu = (x - low) / (high - low)
            margins.append(mu)
        return max(-1.0, min(1.0, min(margins)))


@dataclass(frozen=True)
class CanonicalWorldAST:
    """Shared canonical generator AST used to compute L_g within each class."""

    world_class: WorldClass
    tier: TierName
    params: dict[str, Any]

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "world_class": self.world_class,
            "tier": self.tier,
            "params": self.params,
        }

    def to_cbor(self) -> bytes:
        return canonical_cbor_dumps(self.to_canonical_dict())

    def description_length_bits(self) -> int:
        return compressed_bit_length(self.to_cbor())


@dataclass(frozen=True)
class ChannelSpec:
    """Unlabelled channel descriptor passed to agent init(S_0, channel_spec)."""

    world_class: WorldClass
    obs_dim: int
    act_dim: int
    obs_alphabet_size: int | None
    act_alphabet_size: int | None
    precision_bits: int
    masked_viability: bool
    viability_bounds: tuple[tuple[float, float], ...] | None = None
    viability_dim: int | None = None


@dataclass(frozen=True)
class StepBudget:
    """Remaining per-step compute, memory, and horizon budget delivered in r_t."""

    max_array_flops: int
    max_py_ops: int
    max_state_bits: int
    ticks_remaining: int


@dataclass(frozen=True)
class TickInput:
    """Single-tick unlabelled input tuple (o_t, v_t, r_t)."""

    tick: int
    obs: tuple[float | int, ...]
    viability: tuple[float, ...]
    budget: StepBudget


@dataclass(frozen=True)
class WorldInstance:
    """Metadata descriptor for a generated and gated world instance."""

    world_class: WorldClass
    tier: TierName
    seed: int
    lg_bits: int
    horizon: int
    lam: float
    lag_ticks: int
    viability_spec: ViabilitySpec


@dataclass(frozen=True)
class S0Archive:
    """Canonical sorted zero-mtime tar bundle for agent prior S_0."""

    archive_bytes: bytes
    sha256: str
    prior_bits: int

    @classmethod
    def pack(cls, files: Mapping[str, bytes]) -> S0Archive:
        buf = BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.USTAR_FORMAT) as tf:
            for name in sorted(files.keys()):
                if name.startswith("/") or ".." in name.split("/"):
                    raise ValueError(f"Unsafe archive member name: {name}")
                raw = files[name]
                if name.endswith(".py"):
                    raw = canonicalize_python_source(raw.decode("utf-8")).encode("utf-8")
                info = tarfile.TarInfo(name=name)
                info.size = len(raw)
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mode = 0o644
                tf.addfile(info, BytesIO(raw))
        archive_bytes = buf.getvalue()
        digest = hashlib.sha256(archive_bytes).hexdigest()
        return cls(
            archive_bytes=archive_bytes,
            sha256=digest,
            prior_bits=compressed_bit_length(archive_bytes),
        )

    @staticmethod
    def unpack(archive_bytes: bytes) -> MappingProxyType[str, bytes]:
        out: dict[str, bytes] = {}
        with tarfile.open(fileobj=BytesIO(archive_bytes), mode="r:") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                extracted = tf.extractfile(member)
                if extracted is None:
                    continue
                out[member.name] = extracted.read()
        return MappingProxyType(out)


@dataclass(frozen=True)
class AgentManifest:
    """External manifest.json binding offline training provenance to S0Archive."""

    agent_id: str
    s0_sha256: str
    train_bits: int
    train_flops: int
    provenance: ProvenanceTag = "verified_in_repo"

    def to_json(self) -> str:
        return _strict_dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> AgentManifest:
        return cls(**json.loads(raw))


@dataclass(frozen=True)
class SynchronousTickMetadata:
    """Explicit AR-1 declaration of synchronous v1 tick simulation boundaries."""

    discrete_ticks: bool
    world_lag_ticks: int
    masked_viability: bool


@dataclass(frozen=True)
class RunRecord:
    """Deterministic ledger record serialized strictly to ledger.jsonl."""

    agent_id: str
    world_class: WorldClass
    tier: TierName
    seed: int
    lg_bits: int
    prior_bits: int
    train_bits: int
    train_flops: int
    e_raw: int | None
    e_zstd: int | None
    e_post_shift: float | None
    episode_bits: int
    converged: bool
    array_flops: int
    py_ops: int
    peak_state_bits: int
    g_via: float
    g_ood_ret: float
    t_rec: float | None
    d_b: float
    m_attr: float | None
    m_cal: float | None
    m_throttle: float | None
    u_ece: float | None
    surprise_ratio: float | None
    sync_meta: SynchronousTickMetadata
    disqualified: bool = False
    audit_failure_reason: str | None = None
    recovered: bool | None = None
    t_rec_censored: bool = False
    e_post_shift_censored: bool = False
    disembodied: bool = False
    provenance: ProvenanceTag = "verified_in_repo"
    split: str = "unspecified"
    probe_fault_type: str | None = None

    def to_json(self) -> str:
        return _strict_dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> RunRecord:
        data = json.loads(raw)
        data["sync_meta"] = SynchronousTickMetadata(**data["sync_meta"])
        return cls(**data)


@dataclass(frozen=True)
class TelemetryRecord:
    """Non-deterministic hardware timing and RSS telemetry written to telemetry.jsonl."""

    agent_id: str
    world_class: WorldClass
    tier: TierName
    seed: int
    wall_ms: float
    os_rss_bytes: int
    hardware_bound_flag: bool = True

    def to_json(self) -> str:
        return _strict_dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> TelemetryRecord:
        return cls(**json.loads(raw))


@dataclass(frozen=True)
class ParetoPoint:
    """5D median-over-seeds Pareto projection keeping array_flops and py_ops separate."""

    agent_id: str
    g_via: float
    prior_bits: int
    e_zstd: float | None
    array_flops: float
    py_ops: float

    def to_json(self) -> str:
        return _strict_dumps(asdict(self))
