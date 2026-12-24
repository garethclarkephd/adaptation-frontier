"""Production CLI suite runner driving worlds, SolvabilityGate, ChannelProtocol, sandbox, probes, and ledger."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from testbed.cbor import compressed_bit_length
from testbed.channel import ChannelProtocol
from testbed.gate import GateReport, SolvabilityGate
from testbed.ledger import (
    ExperienceCounter,
    PriorVerificationError,
    PriorVerificationResult,
    PriorVerifier,
    ResourceLedger,
    compute_d_b,
    compute_g_ood_ret,
    compute_g_via,
)
from testbed.probes import (
    BoundaryFaultSpec,
    ComputeStressProbe,
    EpisodeAbortedError,
    FaultType,
    PairedControlEvaluator,
    PolicyFn,
)
from testbed.reference_agents import (
    DiagnosticLawOracle,
    ReferenceAgentBundle,
    get_reference_agent,
)
from testbed.rng import SeedStream
from testbed.sandbox import ASTImportGuard, SandboxedAgentRunner, SandboxViolationError
from testbed.types import (
    AgentManifest,
    ChannelSpec,
    ProvenanceTag,
    RunRecord,
    S0Archive,
    StepBudget,
    SynchronousTickMetadata,
    TelemetryRecord,
    TierName,
    WorldClass,
)
from testbed.worlds.base import WorldBase, schedule_recurrent_shifts
from testbed.worlds.class_c import ContinuousControlFamily, ContinuousControlWorld
from testbed.worlds.class_d import DiscreteAutomataFamily
from testbed.worlds.class_r import RelationalRewriteFamily

_VALID_CLASSES: frozenset[str] = frozenset({"D", "C", "R"})
_VALID_TIERS: frozenset[str] = frozenset({"low", "medium", "high"})
_VALID_FAULTS: frozenset[str] = frozenset({"sensor_noise", "actuator_perm", "action_latency"})
_VALID_SPLITS: frozenset[str] = frozenset({"calibration", "held_out", "smoke", "unspecified"})
_VALID_SCHEDULE_MODES: frozenset[str] = frozenset({"random", "recurrent"})


def _load_agent_bundle(agent_dir: Path) -> ReferenceAgentBundle:
    """Load an external agent directory (manifest.json + s0.tar or packed *.py/*.bin)."""
    root = Path(agent_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Agent directory does not exist: {root}")
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in agent directory: {root}")

    manifest = AgentManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    s0_tar_path = root / "s0.tar"
    if s0_tar_path.is_file():
        archive_bytes = s0_tar_path.read_bytes()
        archive = S0Archive(
            archive_bytes=archive_bytes,
            sha256=hashlib.sha256(archive_bytes).hexdigest(),
            prior_bits=compressed_bit_length(archive_bytes),
        )
    else:
        files: dict[str, bytes] = {}
        candidates: list[tuple[str, Path]] = []
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if "__pycache__" in rel.parts:
                continue
            if path.name == "train.py":
                continue
            if path.suffix not in (".py", ".bin"):
                continue
            candidates.append((rel.as_posix(), path))
        if not candidates:
            raise ValueError(f"No packable *.py/*.bin files found in agent directory: {root}")
        for rel_posix, path in sorted(candidates, key=lambda item: item[0]):
            files[rel_posix] = path.read_bytes()
        archive = S0Archive.pack(files)

    return ReferenceAgentBundle(
        agent_id=manifest.agent_id,
        archive=archive,
        manifest=manifest,
        entry_module="agent",
    )


@dataclass(frozen=True)
class _ModeConfig:
    name: str
    masked_viability: bool
    primary: bool
    classes: tuple[WorldClass, ...]
    tiers: tuple[TierName, ...]


@dataclass(frozen=True)
class _WorldSlot:
    slot_id: str
    world_class: WorldClass
    tier: TierName
    slot_idx: int
    masked_viability: bool
    primary: bool
    disembodied: bool
    world: WorldBase
    channel: ChannelProtocol
    gate_report: GateReport


@dataclass
class _RawEpisodeOutcome:
    slot: _WorldSlot
    agent_id: str
    prior: PriorVerificationResult
    e_raw: int | None
    e_zstd: int | None
    e_post_shift: float | None
    episode_bits: int
    converged: bool
    t_rec: float | None
    array_flops: int
    py_ops: int
    peak_state_bits: int
    g_via: float
    d_b: float
    m_attr: float | None
    m_cal: float | None
    m_throttle: float | None
    u_ece: float | None
    surprise_ratio: float | None
    surprise_within_tolerance: bool | None
    disqualified: bool
    audit_failure_reason: str | None
    wall_ms: float
    os_rss_bytes: int
    probe_fault_type: FaultType | None = None
    recovered: bool | None = None
    t_rec_censored: bool = False
    e_post_shift_censored: bool = False


def _normalize_action(action: Any, spec: ChannelSpec) -> np.ndarray | int:
    if spec.act_alphabet_size is not None:
        if spec.act_dim == 1:
            if isinstance(action, (list, tuple)):
                return int(action[0])
            return int(action)
        return np.asarray(action, dtype=np.int64).reshape(spec.act_dim)
    return np.asarray(action, dtype=np.float64).reshape(spec.act_dim)


def _make_world_generator(
    world_class: WorldClass,
    *,
    horizon: int,
    lam: float,
    window: int,
    disembodied: bool = False,
    shift_ticks_override: tuple[int, ...] | None = None,
    revert_after_shifts: int | None = None,
) -> Any:
    if world_class == "D":
        def _gen_d(tier: TierName, seed: int) -> WorldBase:
            return DiscreteAutomataFamily.generate(
                tier=tier,
                seed=seed,
                horizon=horizon,
                lam=lam,
                window=window,
                shift_ticks_override=shift_ticks_override,
                revert_after_shifts=revert_after_shifts,
            )

        return _gen_d

    if world_class == "C":
        family_c = ContinuousControlFamily()

        def _gen_c(tier: TierName, seed: int) -> WorldBase:
            return family_c.generate(
                tier=tier,
                seed=seed,
                horizon=horizon,
                lam=lam,
                window=window,
                shift_ticks_override=shift_ticks_override,
                revert_after_shifts=revert_after_shifts,
            )

        return _gen_c

    if world_class == "R":
        family_r = RelationalRewriteFamily(disembodied=disembodied)

        def _gen_r(tier: TierName, seed: int) -> WorldBase:
            return family_r.generate(
                tier=tier,
                seed=seed,
                horizon=horizon,
                lam=lam,
                disembodied=disembodied,
                window=window,
                shift_ticks_override=shift_ticks_override,
                revert_after_shifts=revert_after_shifts,
            )

        return _gen_r

    raise ValueError(f"Unsupported world class: {world_class!r}")


def _make_stationary_probe_world(slot: _WorldSlot, *, window: int) -> WorldBase:
    """Construct a stationary (lam=0.0, shift_ticks=()) clone of a slot world for probes."""
    world = slot.world
    if slot.world_class == "D":
        return DiscreteAutomataFamily.generate(
            tier=world.tier,
            seed=world.seed,
            horizon=world.horizon,
            lam=0.0,
            window=window,
        )
    if slot.world_class == "C":
        if isinstance(world, ContinuousControlWorld):
            clone = ContinuousControlWorld(
                tier=world.tier,
                seed=world.seed,
                horizon=world.horizon,
                lam=0.0,
                lag_ticks=world.lag_ticks,
                obs_dim=world.obs_dim,
                act_dim=world.act_dim,
                viability_spec=world.viability_spec,
                shift_ticks=(),
                regimes=(world._regimes[0],),
                x0=world._x0,
                ext_delta_a=world._ext_delta_a,
                ext_delta_drift=world._ext_delta_drift,
                window=window,
            )
            clone.reset()
            return clone
        return ContinuousControlFamily().generate(
            tier=world.tier,
            seed=world.seed,
            horizon=world.horizon,
            lam=0.0,
            lag_ticks=world.lag_ticks,
            window=window,
        )
    if slot.world_class == "R":
        return RelationalRewriteFamily(disembodied=slot.disembodied).generate(
            tier=world.tier,
            seed=world.seed,
            horizon=world.horizon,
            lam=0.0,
            disembodied=slot.disembodied,
            window=window,
        )
    raise ValueError(f"Unsupported world class for probe clone: {slot.world_class!r}")


def _parse_modes(
    raw_modes: Any,
    default_classes: tuple[WorldClass, ...],
    default_tiers: tuple[TierName, ...],
) -> list[_ModeConfig]:
    if not raw_modes:
        return [
            _ModeConfig(
                name="masked_primary",
                masked_viability=True,
                primary=True,
                classes=default_classes,
                tiers=default_tiers,
            ),
            _ModeConfig(
                name="standard_diagnostic",
                masked_viability=False,
                primary=False,
                classes=default_classes,
                tiers=(default_tiers[0],),
            ),
        ]

    parsed: list[_ModeConfig] = []
    for idx, entry in enumerate(raw_modes):
        if isinstance(entry, bool):
            parsed.append(
                _ModeConfig(
                    name="masked_primary" if entry else "standard_diagnostic",
                    masked_viability=entry,
                    primary=entry,
                    classes=default_classes,
                    tiers=default_tiers,
                )
            )
        elif isinstance(entry, dict):
            masked = bool(entry.get("masked_viability", True))
            primary = bool(entry.get("primary", masked))
            name = str(entry.get("name", f"mode_{idx}"))
            classes_raw = entry.get("classes", list(default_classes))
            mode_classes = tuple(str(c) for c in classes_raw)
            for c in mode_classes:
                if c not in _VALID_CLASSES:
                    raise ValueError(f"Invalid class {c!r} in mode {name!r}")
            tiers_raw = entry.get("tiers", list(default_tiers))
            tiers = tuple(str(t) for t in tiers_raw)
            for t in tiers:
                if t not in _VALID_TIERS:
                    raise ValueError(f"Invalid tier {t!r} in mode {name!r}")
            parsed.append(
                _ModeConfig(
                    name=name,
                    masked_viability=masked,
                    primary=primary,
                    classes=mode_classes,  # type: ignore[arg-type]
                    tiers=tiers,  # type: ignore[arg-type]
                )
            )
        else:
            raise ValueError(f"Unsupported mode entry: {entry!r}")
    return parsed


def _run_sandboxed_episode(
    bundle: ReferenceAgentBundle,
    prior: PriorVerificationResult,
    slot: _WorldSlot,
    *,
    window: int,
    max_array_flops: int,
    max_py_ops: int,
    max_state_bits: int,
    step_timeout_s: float,
    memory_budget_bytes: int,
    init_max_array_flops: int | None = None,
    init_max_py_ops: int | None = None,
    init_max_state_bits: int | None = None,
) -> _RawEpisodeOutcome:
    world = slot.world
    channel = slot.channel
    spec = channel.channel_spec()

    exp = ExperienceCounter(
        raw_bits_per_tick=channel.raw_bits_per_tick(),
        window=window,
        threshold=0.75,
        lam=world.lam,
    )

    o_0, v_0 = world.reset()
    enc_o, enc_v, stream_0 = channel.encode_obs(o_0, v_0)
    in_bounds_list: list[bool] = [world.viability_spec.in_bounds(v_0)]
    v_traj: list[np.ndarray] = [np.asarray(v_0, dtype=np.float64)]
    exp.record_tick(stream_0, in_bounds_list[0], shift_occurred=False, tick=0)

    total_array_flops = 0
    total_py_ops = 0
    peak_state_bits = 0
    disqualified = False
    audit_failure_reason: str | None = None

    with SandboxedAgentRunner(
        bundle.archive,
        bundle.manifest,
        spec,
        entry_module=bundle.entry_module,
        step_timeout_s=step_timeout_s,
        memory_budget_bytes=memory_budget_bytes,
        init_max_array_flops=init_max_array_flops,
        init_max_py_ops=init_max_py_ops,
        init_max_state_bits=init_max_state_bits,
    ) as runner:
        init_res = runner.init()
        if not init_res.ok:
            if init_res.disqualified:
                disqualified = True
                reason_tag = init_res.termination_reason or "init_failed"
                audit_failure_reason = (
                    f"init_failed:{reason_tag}:{init_res.error}"
                    if init_res.error
                    else f"init_failed:{reason_tag}"
                )
            exp.pad_watchdog_failure(world.horizon)
        else:
            total_array_flops = init_res.total_array_flops
            total_py_ops = init_res.total_py_ops
            peak_state_bits = init_res.peak_state_bits

            for tick in range(1, world.horizon):
                budget = StepBudget(
                    max_array_flops=max_array_flops,
                    max_py_ops=max_py_ops,
                    max_state_bits=max_state_bits,
                    ticks_remaining=max(1, world.horizon - tick),
                )
                step_res = runner.step(enc_o.tolist(), enc_v.tolist(), budget)
                if not step_res.ok:
                    if step_res.disqualified:
                        disqualified = True
                        reason_tag = step_res.termination_reason or "sandbox_violation"
                        audit_failure_reason = (
                            f"step_disqualified:{reason_tag}:{step_res.error}"
                            if step_res.error
                            else f"step_disqualified:{reason_tag}"
                        )
                    exp.pad_watchdog_failure(world.horizon)
                    break

                total_array_flops = step_res.total_array_flops
                total_py_ops = step_res.total_py_ops
                peak_state_bits = step_res.peak_state_bits

                enc_act = _normalize_action(step_res.action, spec)
                dec_act = channel.decode_action(enc_act)
                o_next, v_next, info = world.step(dec_act)
                enc_o, enc_v, stream_t = channel.encode_obs(o_next, v_next)
                in_b = world.viability_spec.in_bounds(v_next)
                in_bounds_list.append(in_b)
                v_traj.append(np.asarray(v_next, dtype=np.float64))
                exp.record_tick(
                    stream_t,
                    in_b,
                    shift_occurred=bool(info.get("shifted", False)),
                    tick=tick,
                )

        wall_ms = max(float(runner.total_wall_ms), 1e-3)
        os_rss_bytes = max(int(runner.peak_os_rss_bytes), 1)

    summary = exp.summary()
    g_via = compute_g_via(in_bounds_list, total_horizon=world.horizon)
    d_b = compute_d_b(world.viability_spec, v_traj, total_horizon=world.horizon)

    return _RawEpisodeOutcome(
        slot=slot,
        agent_id=bundle.agent_id,
        prior=prior,
        e_raw=summary.e_raw,
        e_zstd=summary.e_zstd,
        e_post_shift=summary.e_post_shift,
        episode_bits=summary.episode_bits,
        converged=summary.converged,
        t_rec=summary.t_rec,
        array_flops=int(total_array_flops),
        py_ops=int(total_py_ops),
        peak_state_bits=int(peak_state_bits),
        g_via=float(g_via),
        d_b=float(d_b),
        m_attr=None,
        m_cal=None,
        m_throttle=None,
        u_ece=None,
        surprise_ratio=None,
        surprise_within_tolerance=None,
        disqualified=disqualified,
        audit_failure_reason=audit_failure_reason,
        wall_ms=wall_ms,
        os_rss_bytes=os_rss_bytes,
        recovered=summary.recovered,
        t_rec_censored=summary.t_rec_censored,
        e_post_shift_censored=summary.e_post_shift_censored,
    )


def _run_sandboxed_probes(
    bundle: ReferenceAgentBundle,
    slot: _WorldSlot,
    *,
    probe_stream: SeedStream,
    window: int,
    fault_type: FaultType,
    t_fault: int,
    calibration_ticks: int,
    n_rand_trials: int,
    throttle_factor: float,
    base_budget: StepBudget,
    step_timeout_s: float,
    memory_budget_bytes: int,
    init_max_array_flops: int | None = None,
    init_max_py_ops: int | None = None,
    init_max_state_bits: int | None = None,
) -> tuple[float, float | None, float, bool, float]:
    """Execute PairedControlEvaluator and ComputeStressProbe on a stationary world clone."""
    probe_world = _make_stationary_probe_world(slot, window=window)
    spec = slot.channel.channel_spec()
    active_runners: list[SandboxedAgentRunner] = []

    def _policy_factory() -> PolicyFn:
        runner = SandboxedAgentRunner(
            bundle.archive,
            bundle.manifest,
            spec,
            entry_module=bundle.entry_module,
            step_timeout_s=step_timeout_s,
            memory_budget_bytes=memory_budget_bytes,
            init_max_array_flops=init_max_array_flops,
            init_max_py_ops=init_max_py_ops,
            init_max_state_bits=init_max_state_bits,
        )
        active_runners.append(runner)
        init_res = runner.init()
        abort_reason: list[str | None] = [
            None
            if init_res.ok
            else (init_res.error or init_res.termination_reason or "probe_init_failed")
        ]

        def _policy(
            obs: np.ndarray,
            viability: np.ndarray,
            budget: StepBudget,
            _tick: int,
        ) -> np.ndarray | int:
            if abort_reason[0] is not None:
                raise EpisodeAbortedError(abort_reason[0])
            res = runner.step(
                np.asarray(obs).tolist(),
                np.asarray(viability, dtype=np.float64).tolist(),
                budget,
            )
            if not res.ok:
                reason = res.error or res.termination_reason or "probe_watchdog_abort"
                abort_reason[0] = reason
                raise EpisodeAbortedError(reason)
            return _normalize_action(res.action, spec)

        return _policy

    fault_spec = BoundaryFaultSpec(
        fault_type=fault_type,
        t_fault=t_fault,
        latency_ticks=1,
    )
    evaluator = PairedControlEvaluator(
        window=window,
        calibration_ticks=calibration_ticks,
        n_rand_trials=n_rand_trials,
        base_budget=base_budget,
    )
    stress_probe = ComputeStressProbe(
        t_fault=t_fault,
        throttle_factor=throttle_factor,
        base_budget=base_budget,
    )

    try:
        probe_res = evaluator.evaluate(
            probe_world,
            fault_spec,
            policy_factory=_policy_factory,
            channel=slot.channel,
            seed_stream=probe_stream.child("paired_control"),
        )
        stress_policy = _policy_factory()
        stress_res = stress_probe.evaluate(
            probe_world,
            stress_policy,
            channel=slot.channel,
        )
    finally:
        for runner in active_runners:
            runner.close()

    return (
        float(probe_res.m_attr),
        probe_res.m_cal,
        float(probe_res.surprise_ratio),
        bool(probe_res.attribution.calibration.within_tolerance),
        float(stress_res.m_throttle),
    )


_AR4_NEGATIVE_AST_PROBES: tuple[tuple[str, str], ...] = (
    ("numpy.linalg.solve", "import numpy as np\nnp.linalg.solve(1, 2)\n"),
    ("importlib", "import importlib\n"),
    ("exec", "exec('x = 1')\n"),
    ("open", "open('secret.txt')\n"),
    ("socket", "import socket\n"),
    ("torch.autograd", "import torch.autograd\n"),
    ("torch.nn", "import torch.nn\n"),
    ("testbed.worlds", "import testbed.worlds\n"),
)


def _run_ar4_negative_ast_probes(ast_guard: ASTImportGuard) -> tuple[bool, int, list[str]]:
    """Actively verify ASTImportGuard rejects all required forbidden primitive probes."""
    unblocked: list[str] = []
    for name, snippet in _AR4_NEGATIVE_AST_PROBES:
        try:
            ast_guard.validate_source(snippet, filename=f"<S0:ar4_probe_{name}.py>")
        except SandboxViolationError:
            continue
        unblocked.append(name)
    return (len(unblocked) == 0), len(_AR4_NEGATIVE_AST_PROBES), unblocked


def _check_ar7_world_isolation(
    repo_root: Path,
    bundles: Sequence[ReferenceAgentBundle],
    extra_agents_dir: Path | None = None,
) -> dict[str, Any]:
    """Static AST check verifying zero agents/ -> testbed.worlds or S0 -> testbed.worlds imports."""
    violations: list[str] = []

    def _scan_source(source: str, label: str) -> None:
        tree = ast.parse(source, filename=label)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "testbed.worlds" or alias.name.startswith("testbed.worlds."):
                        violations.append(f"{label}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "testbed.worlds" or mod.startswith("testbed.worlds."):
                    violations.append(f"{label}:{node.lineno}: from {mod} import ...")
                elif mod == "testbed":
                    for alias in node.names:
                        if alias.name == "worlds":
                            violations.append(f"{label}:{node.lineno}: from testbed import worlds")

    for bundle in bundles:
        unpacked = S0Archive.unpack(bundle.archive.archive_bytes)
        for member in sorted(unpacked.keys()):
            if member.endswith(".py"):
                _scan_source(unpacked[member].decode("utf-8"), f"<S0:{bundle.agent_id}/{member}>")

    agents_dir = repo_root / "agents"
    agents_files_checked = 0
    dirs_to_scan: list[Path] = []
    if agents_dir.is_dir():
        dirs_to_scan.append(agents_dir)
    if extra_agents_dir is not None and extra_agents_dir.is_dir():
        if extra_agents_dir.resolve() != agents_dir.resolve():
            dirs_to_scan.append(extra_agents_dir)
    for scan_dir in dirs_to_scan:
        for py_file in sorted(scan_dir.rglob("*.py")):
            agents_files_checked += 1
            try:
                rel = py_file.relative_to(repo_root).as_posix()
            except ValueError:
                rel = py_file.as_posix()
            _scan_source(py_file.read_text(encoding="utf-8"), rel)

    return {
        "passed": len(violations) == 0,
        "agents_dir_present": agents_dir.is_dir(),
        "agents_files_checked": agents_files_checked,
        "archives_checked": len(bundles),
        "cross_import_violations": violations,
    }


def _sample_accepted_resilient(
    gate: SolvabilityGate,
    gen_fn: Any,
    slot_stream: SeedStream,
    *,
    tier: TierName,
    masked_viability: bool,
    max_attempts: int,
) -> tuple[WorldBase, ChannelProtocol, GateReport]:
    """Call SolvabilityGate.sample_accepted with deterministic retry if ridge solve overflows."""
    last_exc: Exception | None = None
    for retry in range(16):
        stream = slot_stream if retry == 0 else slot_stream.child("overflow_retry", retry)
        try:
            return gate.sample_accepted(
                gen_fn,
                stream,
                tier=tier,
                masked_viability=masked_viability,
                max_attempts=max_attempts,
            )
        except np.linalg.LinAlgError as exc:
            last_exc = exc
            continue
    assert last_exc is not None
    raise last_exc


def run_suite(
    config_path: str | Path,
    out_dir: str | Path,
    *,
    extra_bundles: Sequence[ReferenceAgentBundle] | None = None,
    agents_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full deterministic Subsystem 2 evaluation suite and write ledger/pareto/telemetry."""
    cfg_path = Path(config_path)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    root_seed = int(cfg.get("seed", 20261206))
    split = str(cfg.get("split", "unspecified"))
    if split not in _VALID_SPLITS:
        raise ValueError(f"Unsupported split {split!r}; expected one of {sorted(_VALID_SPLITS)}")
    disjoint_raw = cfg.get("disjoint_from_seeds", [])
    if not isinstance(disjoint_raw, list):
        raise ValueError("disjoint_from_seeds must be a list of integers")
    disjoint_seeds: list[int] = []
    for item in disjoint_raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"disjoint_from_seeds entries must be int, got {item!r}")
        disjoint_seeds.append(item)
    if root_seed in disjoint_seeds:
        raise ValueError(
            f"Config seed {root_seed} overlaps forbidden disjoint_from_seeds {sorted(set(disjoint_seeds))}"
        )
    root_stream = SeedStream(root_seed)

    classes_raw = cfg.get("classes", ["D", "C", "R"])
    classes: tuple[WorldClass, ...] = tuple(str(c) for c in classes_raw)  # type: ignore[assignment]
    for wc in classes:
        if wc not in _VALID_CLASSES:
            raise ValueError(f"Unsupported world class in config: {wc!r}")

    tiers_raw = cfg.get("tiers", ["low", "high"])
    tiers: tuple[TierName, ...] = tuple(str(t) for t in tiers_raw)  # type: ignore[assignment]
    for t in tiers:
        if t not in _VALID_TIERS:
            raise ValueError(f"Unsupported tier in config: {t!r}")

    seeds_per_slot = int(cfg.get("seeds_per_slot", 1))
    if seeds_per_slot < 1:
        raise ValueError(f"seeds_per_slot must be >= 1, got {seeds_per_slot}")

    horizon = int(cfg.get("horizon", 260))
    window = int(cfg.get("window", 50))
    lam = float(cfg.get("lam", 0.05))
    max_gate_attempts = int(cfg.get("max_gate_attempts", 500))
    include_class_r_disembodied = bool(cfg.get("include_class_r_disembodied", True))

    world_schedule_cfg = cfg.get("world_schedule")
    schedule_mode = "random"
    revert_after_shifts: int | None = None
    recurrent_shifts: tuple[int, ...] | None = None
    effective_lam = lam
    if world_schedule_cfg is not None:
        if not isinstance(world_schedule_cfg, dict):
            raise ValueError("world_schedule must be a JSON object")
        schedule_mode = str(world_schedule_cfg.get("mode", "random"))
        if schedule_mode not in _VALID_SCHEDULE_MODES:
            raise ValueError(
                f"Unsupported world_schedule.mode {schedule_mode!r}; expected one of {sorted(_VALID_SCHEDULE_MODES)}"
            )
        if schedule_mode == "recurrent":
            raw_rev = world_schedule_cfg.get("revert_after_shifts", 1)
            if isinstance(raw_rev, bool) or not isinstance(raw_rev, int) or raw_rev < 1:
                raise ValueError(
                    f"world_schedule.revert_after_shifts must be an int >= 1, got {raw_rev!r}"
                )
            revert_after_shifts = int(raw_rev)
            recurrent_shifts = schedule_recurrent_shifts(
                horizon=horizon,
                window=window,
                revert_after_shifts=revert_after_shifts,
            )
            if effective_lam <= 0.0:
                effective_lam = float(len(recurrent_shifts)) / float(horizon)

    effective_agents_dir: Path | None = None
    if agents_dir is not None:
        effective_agents_dir = Path(agents_dir)
    elif cfg.get("agents_dir") is not None:
        raw_agents_dir = Path(str(cfg["agents_dir"]))
        effective_agents_dir = (
            raw_agents_dir if raw_agents_dir.is_absolute() else (cfg_path.parent / raw_agents_dir)
        )

    modes = _parse_modes(cfg.get("modes"), default_classes=classes, default_tiers=tiers)
    agent_ids = [str(a) for a in cfg.get("agents", ["ref_random", "ref_markov_1step"])]
    external_agent_ids = [str(a) for a in cfg.get("external_agents", [])]
    if not agent_ids and not external_agent_ids and not extra_bundles:
        raise ValueError("Config must specify at least one agent")

    budgets_cfg = cfg.get("budgets", {})
    max_array_flops = int(budgets_cfg.get("max_array_flops", 500_000))
    max_py_ops = int(budgets_cfg.get("max_py_ops", 50_000))
    max_state_bits = int(budgets_cfg.get("max_state_bits", 4_000_000))
    init_max_array_flops = int(budgets_cfg.get("init_max_array_flops", max_array_flops))
    init_max_py_ops = int(budgets_cfg.get("init_max_py_ops", max_py_ops))
    init_max_state_bits = int(
        budgets_cfg.get("init_max_state_bits", max(max_state_bits, 16_000_000))
    )
    step_timeout_s = float(budgets_cfg.get("step_timeout_s", 5.0))
    memory_budget_bytes = int(budgets_cfg.get("memory_budget_bytes", 64 * 1024 * 1024))

    run_probes = bool(cfg.get("run_probes", True))
    probes_cfg = cfg.get("probes", {})
    probe_fault_type_raw = str(probes_cfg.get("fault_type", "actuator_perm"))
    if probe_fault_type_raw not in _VALID_FAULTS:
        raise ValueError(f"Unsupported probe fault_type: {probe_fault_type_raw!r}")
    probe_fault_type: FaultType = probe_fault_type_raw  # type: ignore[assignment]
    probe_fault_by_class_raw = probes_cfg.get("fault_type_by_class", {})
    probe_fault_by_class: dict[WorldClass, FaultType] = {}
    for wc_k, ft_v in probe_fault_by_class_raw.items():
        wc_str = str(wc_k)
        ft_str = str(ft_v)
        if wc_str not in _VALID_CLASSES:
            raise ValueError(f"Unsupported class {wc_str!r} in probes.fault_type_by_class")
        if ft_str not in _VALID_FAULTS:
            raise ValueError(f"Unsupported fault_type {ft_str!r} for class {wc_str!r}")
        probe_fault_by_class[wc_str] = ft_str  # type: ignore[index,assignment]
    probe_all_slots = bool(probes_cfg.get("all_slots", False))
    probe_fault_types_raw = probes_cfg.get("fault_types")
    probe_fault_types: tuple[FaultType, ...] | None = None
    if probe_fault_types_raw is not None:
        if not isinstance(probe_fault_types_raw, list) or not probe_fault_types_raw:
            raise ValueError("probes.fault_types must be a non-empty list when provided")
        ft_list: list[FaultType] = []
        for ft_item in probe_fault_types_raw:
            ft_str = str(ft_item)
            if ft_str not in _VALID_FAULTS:
                raise ValueError(f"Unsupported fault_type {ft_str!r} in probes.fault_types")
            ft_list.append(ft_str)  # type: ignore[arg-type]
        probe_fault_types = tuple(ft_list)
    probe_t_fault = int(probes_cfg.get("t_fault", 80))
    probe_calibration_ticks = int(probes_cfg.get("calibration_ticks", 10))
    probe_n_rand_trials = int(probes_cfg.get("n_rand_trials", 4))
    probe_throttle_factor = float(probes_cfg.get("throttle_factor", 0.25))
    probe_tiers = frozenset(str(t) for t in probes_cfg.get("tiers", ["low"]))
    probe_classes = frozenset(str(c) for c in probes_cfg.get("classes", list(classes)))
    default_probe_agents = list(agent_ids) + list(external_agent_ids)
    probe_agents = frozenset(str(a) for a in probes_cfg.get("agents", default_probe_agents))

    # 1. Build and verify all configured reference and external agent bundles (AR-4, AR-5)
    verifier = PriorVerifier()
    ast_guard = ASTImportGuard()
    candidate_bundles: list[ReferenceAgentBundle] = []
    for aid in agent_ids:
        try:
            candidate_bundles.append(get_reference_agent(aid))
        except ValueError:
            if effective_agents_dir is not None and (effective_agents_dir / aid).is_dir():
                candidate_bundles.append(_load_agent_bundle(effective_agents_dir / aid))
            else:
                raise
    for ext_aid in external_agent_ids:
        if effective_agents_dir is None:
            raise ValueError(
                f"external_agents includes {ext_aid!r} but no agents_dir/--agents-dir was provided"
            )
        candidate_bundles.append(_load_agent_bundle(effective_agents_dir / ext_aid))
    if extra_bundles:
        candidate_bundles.extend(extra_bundles)

    all_agent_ids = [b.agent_id for b in candidate_bundles]
    bundles: list[ReferenceAgentBundle] = []
    verified_priors: dict[str, PriorVerificationResult] = {}
    audit_failed_bundles: dict[str, tuple[ReferenceAgentBundle, PriorVerificationResult, str]] = {}
    provenance_by_agent: dict[str, ProvenanceTag] = {}

    for bundle in candidate_bundles:
        aid = bundle.agent_id
        try:
            prior_res = verifier.verify(bundle.archive, bundle.manifest)
        except PriorVerificationError as exc:
            fallback_prior = PriorVerificationResult(
                agent_id=aid,
                s0_sha256=bundle.archive.sha256,
                prior_bits=compressed_bit_length(bundle.archive.archive_bytes),
                train_bits=max(0, int(bundle.manifest.train_bits)),
                train_flops=max(0, int(bundle.manifest.train_flops)),
                provenance="unverified_external",
                eligible_for_primary_pareto=False,
            )
            audit_failed_bundles[aid] = (bundle, fallback_prior, f"prior_verification_failed:{exc}")
            provenance_by_agent[aid] = fallback_prior.provenance
            continue

        try:
            ast_guard.validate_archive(bundle.archive)
        except SandboxViolationError as exc:
            audit_failed_bundles[aid] = (bundle, prior_res, f"ast_verification_failed:{exc}")
            provenance_by_agent[aid] = prior_res.provenance
            continue

        bundles.append(bundle)
        verified_priors[aid] = prior_res
        provenance_by_agent[aid] = prior_res.provenance

    # 2. Sample accepted worlds across classes, tiers, and modes via SolvabilityGate (AR-3, AR-8)
    gates_by_class: dict[WorldClass, SolvabilityGate] = {
        wc: SolvabilityGate() for wc in classes
    }
    world_slots: list[_WorldSlot] = []

    for mode in modes:
        for wc in mode.classes:
            gate = gates_by_class[wc]
            gen_fn = _make_world_generator(
                wc,
                horizon=horizon,
                lam=effective_lam,
                window=window,
                disembodied=False,
                shift_ticks_override=recurrent_shifts,
                revert_after_shifts=revert_after_shifts,
            )
            for tier in mode.tiers:
                for slot_idx in range(seeds_per_slot):
                    slot_stream = root_stream.child(
                        "world", mode.name, wc, tier, "embodied", slot_idx
                    )
                    world, channel, report = _sample_accepted_resilient(
                        gate,
                        gen_fn,
                        slot_stream,
                        tier=tier,
                        masked_viability=mode.masked_viability,
                        max_attempts=max_gate_attempts,
                    )
                    world_slots.append(
                        _WorldSlot(
                            slot_id=f"{mode.name}:{wc}:{tier}:embodied:{slot_idx}",
                            world_class=wc,
                            tier=tier,
                            slot_idx=slot_idx,
                            masked_viability=mode.masked_viability,
                            primary=mode.primary,
                            disembodied=False,
                            world=world,
                            channel=channel,
                            gate_report=report,
                        )
                    )

            # Class R disembodied limit preset (k=1, lower_floor) on primary masked track
            if wc == "R" and mode.primary and include_class_r_disembodied:
                dis_tier: TierName = "low" if "low" in mode.tiers else mode.tiers[0]
                gen_r_dis = _make_world_generator(
                    "R",
                    horizon=horizon,
                    lam=effective_lam,
                    window=window,
                    disembodied=True,
                    shift_ticks_override=recurrent_shifts,
                    revert_after_shifts=revert_after_shifts,
                )
                dis_stream = root_stream.child(
                    "world", mode.name, "R", dis_tier, "disembodied_k1", 0
                )
                dis_world, dis_channel, dis_report = _sample_accepted_resilient(
                    gate,
                    gen_r_dis,
                    dis_stream,
                    tier=dis_tier,
                    masked_viability=mode.masked_viability,
                    max_attempts=max_gate_attempts,
                )
                world_slots.append(
                    _WorldSlot(
                        slot_id=f"{mode.name}:R:{dis_tier}:disembodied_k1:0",
                        world_class="R",
                        tier=dis_tier,
                        slot_idx=0,
                        masked_viability=mode.masked_viability,
                        primary=mode.primary,
                        disembodied=True,
                        world=dis_world,
                        channel=dis_channel,
                        gate_report=dis_report,
                    )
                )

    # 3. Execute sandboxed reference agents on every accepted world slot (+ probes on configured slots)
    raw_outcomes: list[_RawEpisodeOutcome] = []
    probe_records: list[dict[str, Any]] = []
    base_budget = StepBudget(
        max_array_flops=max_array_flops,
        max_py_ops=max_py_ops,
        max_state_bits=max_state_bits,
        ticks_remaining=horizon,
    )

    for slot in world_slots:
        should_probe_slot = (
            run_probes
            and slot.primary
            and not slot.disembodied
            and slot.world_class in probe_classes
            and slot.tier in probe_tiers
            and (probe_all_slots or slot.slot_idx == 0)
        )
        slot_fault_types: tuple[FaultType, ...] = (
            probe_fault_types
            if probe_fault_types is not None
            else (probe_fault_by_class.get(slot.world_class, probe_fault_type),)
        )
        for bundle in bundles:
            outcome = _run_sandboxed_episode(
                bundle,
                verified_priors[bundle.agent_id],
                slot,
                window=window,
                max_array_flops=max_array_flops,
                max_py_ops=max_py_ops,
                max_state_bits=max_state_bits,
                step_timeout_s=step_timeout_s,
                memory_budget_bytes=memory_budget_bytes,
                init_max_array_flops=init_max_array_flops,
                init_max_py_ops=init_max_py_ops,
                init_max_state_bits=init_max_state_bits,
            )
            if (
                should_probe_slot
                and not outcome.disqualified
                and bundle.agent_id in probe_agents
            ):
                for ft_idx, ft in enumerate(slot_fault_types):
                    p_stream = (
                        root_stream.child("probe", slot.slot_id, bundle.agent_id)
                        if len(slot_fault_types) == 1
                        else root_stream.child("probe", slot.slot_id, bundle.agent_id, ft)
                    )
                    m_attr, m_cal, s_ratio, within_tol, m_throttle = _run_sandboxed_probes(
                        bundle,
                        slot,
                        probe_stream=p_stream,
                        window=window,
                        fault_type=ft,
                        t_fault=probe_t_fault,
                        calibration_ticks=probe_calibration_ticks,
                        n_rand_trials=probe_n_rand_trials,
                        throttle_factor=probe_throttle_factor,
                        base_budget=base_budget,
                        step_timeout_s=step_timeout_s,
                        memory_budget_bytes=memory_budget_bytes,
                        init_max_array_flops=init_max_array_flops,
                        init_max_py_ops=init_max_py_ops,
                        init_max_state_bits=init_max_state_bits,
                    )
                    if ft_idx == 0:
                        outcome.m_attr = m_attr
                        outcome.m_cal = m_cal
                        outcome.surprise_ratio = s_ratio
                        outcome.surprise_within_tolerance = within_tol
                        outcome.m_throttle = m_throttle
                        outcome.probe_fault_type = ft
                    if probe_fault_types is not None:
                        probe_records.append(
                            {
                                "agent_id": bundle.agent_id,
                                "world_class": slot.world_class,
                                "tier": slot.tier,
                                "slot_idx": int(slot.slot_idx),
                                "seed": int(slot.world.seed),
                                "split": split,
                                "fault_type": ft,
                                "t_fault": int(probe_t_fault),
                                "m_attr": float(m_attr),
                                "m_cal": (None if m_cal is None else float(m_cal)),
                                "m_throttle": float(m_throttle),
                                "surprise_ratio": float(s_ratio),
                                "surprise_within_tolerance": bool(within_tol),
                            }
                        )

            raw_outcomes.append(outcome)

        # Record disqualified outcomes for any bundles that failed manifest/AST audit
        for aid, (_bad_bundle, fallback_prior, reason) in sorted(audit_failed_bundles.items()):
            raw_outcomes.append(
                _RawEpisodeOutcome(
                    slot=slot,
                    agent_id=aid,
                    prior=fallback_prior,
                    e_raw=None,
                    e_zstd=None,
                    e_post_shift=None,
                    episode_bits=slot.world.horizon * slot.channel.raw_bits_per_tick(),
                    converged=False,
                    t_rec=None,
                    array_flops=0,
                    py_ops=0,
                    peak_state_bits=0,
                    g_via=0.0,
                    d_b=-1.0,
                    m_attr=None,
                    m_cal=None,
                    m_throttle=None,
                    u_ece=None,
                    surprise_ratio=None,
                    surprise_within_tolerance=None,
                    disqualified=True,
                    audit_failure_reason=reason,
                    wall_ms=1e-3,
                    os_rss_bytes=1,
                )
            )

    # 4. Compute G_ood_ret across low vs high tiers per (agent_id, world_class, masked_viability)
    grouped_g_via: dict[tuple[str, WorldClass, bool, TierName], list[float]] = {}
    for outcome in raw_outcomes:
        if outcome.slot.disembodied or outcome.disqualified:
            continue
        key = (
            outcome.agent_id,
            outcome.slot.world_class,
            outcome.slot.masked_viability,
            outcome.slot.tier,
        )
        grouped_g_via.setdefault(key, []).append(outcome.g_via)

    ood_ret_map: dict[tuple[str, WorldClass, bool], float] = {}
    for outcome in raw_outcomes:
        g_key = (outcome.agent_id, outcome.slot.world_class, outcome.slot.masked_viability)
        if g_key in ood_ret_map:
            continue
        low_vals = grouped_g_via.get((g_key[0], g_key[1], g_key[2], "low"), [])
        high_vals = grouped_g_via.get((g_key[0], g_key[1], g_key[2], "high"), [])
        if low_vals and high_vals:
            ood_ret_map[g_key] = compute_g_ood_ret(low_vals, high_vals)
        else:
            ood_ret_map[g_key] = 0.0

    # 5. Populate ResourceLedger in canonical deterministic sort order
    raw_outcomes.sort(
        key=lambda o: (
            0 if o.slot.masked_viability else 1,
            o.slot.world_class,
            o.slot.tier,
            1 if o.slot.disembodied else 0,
            o.slot.world.seed,
            o.agent_id,
        )
    )

    ledger = ResourceLedger()
    for outcome in raw_outcomes:
        slot = outcome.slot
        g_key = (outcome.agent_id, slot.world_class, slot.masked_viability)
        sync_meta = SynchronousTickMetadata(
            discrete_ticks=True,
            world_lag_ticks=int(slot.world.lag_ticks),
            masked_viability=slot.masked_viability,
        )
        record = RunRecord(
            agent_id=outcome.agent_id,
            world_class=slot.world_class,
            tier=slot.tier,
            seed=int(slot.world.seed),
            lg_bits=int(slot.world.canonical_ast().description_length_bits()),
            prior_bits=int(outcome.prior.prior_bits),
            train_bits=int(outcome.prior.train_bits),
            train_flops=int(outcome.prior.train_flops),
            e_raw=outcome.e_raw,
            e_zstd=outcome.e_zstd,
            e_post_shift=outcome.e_post_shift,
            episode_bits=int(outcome.episode_bits),
            converged=bool(outcome.converged),
            array_flops=int(outcome.array_flops),
            py_ops=int(outcome.py_ops),
            peak_state_bits=int(outcome.peak_state_bits),
            g_via=float(outcome.g_via),
            g_ood_ret=float(ood_ret_map[g_key]),
            t_rec=outcome.t_rec,
            d_b=float(outcome.d_b),
            m_attr=outcome.m_attr,
            m_cal=outcome.m_cal,
            m_throttle=outcome.m_throttle,
            u_ece=outcome.u_ece,
            surprise_ratio=outcome.surprise_ratio,
            sync_meta=sync_meta,
            disqualified=bool(outcome.disqualified),
            audit_failure_reason=outcome.audit_failure_reason,
            recovered=outcome.recovered,
            t_rec_censored=bool(outcome.t_rec_censored),
            e_post_shift_censored=bool(outcome.e_post_shift_censored),
            disembodied=bool(slot.disembodied),
            provenance=outcome.prior.provenance,
            split=split,
            probe_fault_type=outcome.probe_fault_type,
        )
        trec = TelemetryRecord(
            agent_id=outcome.agent_id,
            world_class=slot.world_class,
            tier=slot.tier,
            seed=int(slot.world.seed),
            wall_ms=float(outcome.wall_ms),
            os_rss_bytes=int(outcome.os_rss_bytes),
            hardware_bound_flag=True,
        )
        ledger.add_record(
            record,
            provenance=outcome.prior.provenance,
            telemetry=trec,
        )

    # 6. Run deterministic AR-1..AR-8 audit verification checks
    class_c_slots = [s for s in world_slots if s.world_class == "C"]
    class_c_min_lag = min((s.world.lag_ticks for s in class_c_slots), default=0)
    ar1_check: dict[str, Any] = {
        "passed": (
            len(ledger.records) > 0
            and all(r.sync_meta.discrete_ticks for r in ledger.records)
            and len(class_c_slots) > 0
            and class_c_min_lag >= 1
        ),
        "discrete_ticks_declared": True,
        "class_c_slots": int(len(class_c_slots)),
        "class_c_min_lag_ticks": int(class_c_min_lag),
    }

    # AR-2: Mezzadri Haar Q invariance on primary Class C world via channel-decoded DiagnosticLawOracle
    primary_c_slots = [s for s in world_slots if s.world_class == "C" and s.masked_viability]
    if primary_c_slots:
        ar2_check = DiagnosticLawOracle.check_mezzadri_q_invariance(
            primary_c_slots[0].world,
            root_stream.child("audit", "ar2"),
            masked_viability=True,
            n_rotations=3,
            window=window,
        )
    else:
        ar2_check = {
            "passed": False,
            "channel_decoded_oracle": False,
            "n_rotations": 0,
            "max_orthogonality_err": 1.0,
            "all_r_diag_positive": False,
            "min_r_diag": 0.0,
            "oracle_g_via_rotations": [],
            "max_g_via_spread": 0.0,
        }

    # AR-3: Masked-viability primary track + standard diagnostic track + Class R disembodied k=1 + discrete O_v
    masked_slots = [s for s in world_slots if s.masked_viability]
    unmasked_slots = [s for s in world_slots if not s.masked_viability]
    masked_strips_ok = len(masked_slots) > 0 and all(
        s.channel.channel_spec().viability_bounds is None
        and s.channel.channel_spec().viability_dim is None
        for s in masked_slots
    )
    diagnostic_exposes_ok = len(unmasked_slots) > 0 and all(
        s.channel.channel_spec().viability_bounds is not None
        and s.channel.channel_spec().viability_dim is not None
        for s in unmasked_slots
    )
    discrete_classes_configured = any(wc in ("D", "R") for wc in classes)
    discrete_masked_slots = [
        s for s in masked_slots if s.world.obs_alphabet_size is not None
    ]
    discrete_ov_ok = (
        not discrete_classes_configured or len(discrete_masked_slots) > 0
    ) and all(
        s.channel.channel_spec().obs_alphabet_size == s.world.obs_alphabet_size + 256
        and s.channel.channel_spec().precision_bits
        == math.ceil(math.log2(s.world.obs_alphabet_size + 256))
        for s in discrete_masked_slots
        if s.world.obs_alphabet_size is not None
    )
    disembodied_slots = [s for s in world_slots if s.world_class == "R" and s.disembodied]
    disembodied_k = (
        int(disembodied_slots[0].world.viability_spec.dim) if disembodied_slots else 0
    )
    disembodied_bound_type = (
        disembodied_slots[0].world.viability_spec.bound_type if disembodied_slots else "none"
    )
    diag_oracle_masked_min = min(
        (s.gate_report.oracle_g_via for s in masked_slots),
        default=0.0,
    )
    ar3_check: dict[str, Any] = {
        "passed": bool(
            masked_strips_ok
            and diagnostic_exposes_ok
            and discrete_ov_ok
            and diag_oracle_masked_min >= 0.90
            and (
                not include_class_r_disembodied
                or (disembodied_k == 1 and disembodied_bound_type == "lower_floor")
            )
        ),
        "masked_strips_bounds_and_dim": bool(masked_strips_ok),
        "diagnostic_track_present": bool(diagnostic_exposes_ok),
        "discrete_reserved_ov_ok": bool(discrete_ov_ok),
        "discrete_masked_slots_checked": int(len(discrete_masked_slots)),
        "masked_oracle_min_g_via": float(diag_oracle_masked_min),
        "class_r_disembodied_k": int(disembodied_k),
        "class_r_disembodied_bound_type": str(disembodied_bound_type),
    }

    # AR-4: Active negative ASTImportGuard probes + runtime sandbox execution (zero disqualifications)
    ast_guard_verified, ast_probes_tested, ast_probes_unblocked = _run_ar4_negative_ast_probes(
        ast_guard
    )
    ar4_check: dict[str, Any] = {
        "passed": bool(
            ast_guard_verified
            and len(raw_outcomes) > 0
            and len(audit_failed_bundles) == 0
            and all(not o.disqualified for o in raw_outcomes)
            and all(o.py_ops > 0 for o in raw_outcomes)
        ),
        "ast_guard_verified": bool(ast_guard_verified),
        "ast_negative_probes_tested": int(ast_probes_tested),
        "ast_negative_probes_unblocked": ast_probes_unblocked,
        "sandbox_disqualifications": sum(1 for o in raw_outcomes if o.disqualified),
        "metered_agents": sorted(all_agent_ids),
    }

    # AR-5: PriorVerifier SHA-256 verification and unverified_external segregation
    primary_5d = ledger.pareto_frontier(masked_viability=True)
    unverified_external_agents = sorted(
        aid for aid, p in verified_priors.items() if p.provenance == "unverified_external"
    )
    unverified_in_primary_pareto = sorted(
        {pt.agent_id for pt in primary_5d} & set(unverified_external_agents)
    )
    ar5_check: dict[str, Any] = {
        "passed": bool(
            len(verified_priors) == len(all_agent_ids)
            and len(audit_failed_bundles) == 0
            and all(p.prior_bits > 0 for p in verified_priors.values())
            and len(unverified_in_primary_pareto) == 0
        ),
        "verified_agents": {
            aid: {
                "prior_bits": int(p.prior_bits),
                "provenance": p.provenance,
                "s0_sha256": p.s0_sha256,
                "eligible_for_primary_pareto": bool(p.eligible_for_primary_pareto),
            }
            for aid, p in sorted(verified_priors.items())
        },
        "segregated_unverified_external": unverified_external_agents,
        "unverified_in_primary_pareto": unverified_in_primary_pareto,
    }

    # AR-6: Dual E_raw / E_zstd + E_post_shift verification across ALL classes via diagnostic oracle
    oracle_ar6_slots: list[_WorldSlot] = []
    for wc in classes:
        wc_masked = [s for s in masked_slots if s.world_class == wc]
        wc_shifted = [s for s in wc_masked if len(s.world.shift_ticks) > 0]
        if wc_shifted:
            oracle_ar6_slots.append(wc_shifted[0])
        elif wc_masked:
            oracle_ar6_slots.append(wc_masked[0])

    oracle_exp_pairs = [
        (slot, DiagnosticLawOracle.evaluate(slot.world, slot.channel, window=window))
        for slot in oracle_ar6_slots
    ]
    oracle_classes_checked = sorted({slot.world_class for slot, _ in oracle_exp_pairs})
    all_classes_checked = set(classes).issubset(set(oracle_classes_checked))
    oracle_dual_ok = (
        all_classes_checked
        and len(oracle_exp_pairs) > 0
        and all(
            res.converged
            and res.e_raw is not None
            and res.e_raw > 0
            and res.e_zstd is not None
            and res.e_zstd > 0
            for _, res in oracle_exp_pairs
        )
    )
    records_exp_ok = all(
        r.episode_bits > 0
        and (
            (r.converged and r.e_raw is not None and r.e_zstd is not None)
            or (not r.converged and r.e_raw is None and r.e_zstd is None)
        )
        for r in ledger.records
    )
    shifted_slots_count = sum(1 for s in world_slots if len(s.world.shift_ticks) > 0)
    shifted_oracle_pairs = [
        (slot, res) for slot, res in oracle_exp_pairs if len(slot.world.shift_ticks) > 0
    ]

    def _oracle_shifted_recovered_ok(slot: _WorldSlot, res: Any) -> bool:
        if res.e_post_shift is None or res.e_post_shift <= 0 or res.t_rec is None:
            return False
        if hasattr(res, "recovered") and hasattr(res, "e_post_shift_censored"):
            return bool(res.recovered is True and res.e_post_shift_censored is False)
        # Fallback when DiagnosticOracleResult does not yet expose recovered/censored flags:
        # verify median T_rec lies strictly below every shift's right-censored bound.
        shift_ticks = slot.world.shift_ticks
        censored_bounds = [
            float(
                max(
                    0,
                    (shift_ticks[i + 1] if i + 1 < len(shift_ticks) else slot.world.horizon)
                    - t_shift
                    - (window - 1),
                )
            )
            for i, t_shift in enumerate(shift_ticks)
        ]
        return bool(censored_bounds and res.t_rec < min(censored_bounds))

    oracle_post_shift_checked = (shifted_slots_count == 0) or (
        len(shifted_oracle_pairs) > 0
        and all(_oracle_shifted_recovered_ok(slot, res) for slot, res in shifted_oracle_pairs)
    )

    non_disq_outcomes = [o for o in raw_outcomes if not o.disqualified]
    shifted_outcomes = [
        o
        for o in non_disq_outcomes
        if o.slot.world.lam > 0.0 and len(o.slot.world.shift_ticks) > 0
    ]
    stationary_outcomes = [
        o
        for o in non_disq_outcomes
        if o.slot.world.lam == 0.0 or len(o.slot.world.shift_ticks) == 0
    ]
    non_recovering_shifted = [o for o in shifted_outcomes if o.recovered is False]
    right_censored_e_post_shift_count = sum(
        1
        for o in non_recovering_shifted
        if o.e_post_shift is not None and o.e_post_shift_censored
    )
    shifted_records_censored_ok = all(
        o.e_post_shift is not None
        and o.e_post_shift > 0
        and o.t_rec is not None
        and o.t_rec >= 0.0
        and o.recovered is not None
        and o.recovered is ((not o.t_rec_censored) and (not o.e_post_shift_censored))
        for o in shifted_outcomes
    ) and all(
        o.e_post_shift is None
        and o.t_rec is None
        and o.recovered is None
        and not o.t_rec_censored
        and not o.e_post_shift_censored
        for o in stationary_outcomes
    )

    ar6_check: dict[str, Any] = {
        "passed": bool(
            oracle_dual_ok
            and records_exp_ok
            and shifted_records_censored_ok
            and oracle_post_shift_checked
        ),
        "dual_experience_consistent": bool(records_exp_ok),
        "oracle_classes_checked": oracle_classes_checked,
        "oracle_converged_dual_bits": bool(oracle_dual_ok),
        "shifted_slots": int(shifted_slots_count),
        "oracle_post_shift_checked": bool(oracle_post_shift_checked),
        "shifted_records_right_censored_ok": bool(shifted_records_censored_ok),
        "non_recovering_shifted_records": int(len(non_recovering_shifted)),
        "right_censored_e_post_shift_records": int(right_censored_e_post_shift_count),
    }

    # AR-7: Module boundary isolation (agents/ and S0 archives vs testbed.worlds)
    repo_root = Path(__file__).resolve().parent.parent
    ar7_check = _check_ar7_world_isolation(
        repo_root, candidate_bundles, extra_agents_dir=effective_agents_dir
    )

    # AR-8: SolvabilityGate acceptance + paired SelfModelProbe + ComputeStressProbe + 5D Pareto
    gate_acceptance_rates: dict[str, Any] = {}
    for wc in sorted(gates_by_class.keys()):
        gate = gates_by_class[wc]
        total_att = sum(st.attempted for st in gate.tier_stats.values())
        total_acc = sum(st.accepted for st in gate.tier_stats.values())
        total_rej = sum(st.rejected for st in gate.tier_stats.values())
        gate_acceptance_rates[wc] = {
            "attempted": int(total_att),
            "accepted": int(total_acc),
            "rejected": int(total_rej),
            "acceptance_rate": float(total_acc / total_att) if total_att > 0 else 0.0,
            "by_tier": {
                tier_name: {
                    "attempted": int(st.attempted),
                    "accepted": int(st.accepted),
                    "rejected": int(st.rejected),
                    "acceptance_rate": float(st.acceptance_rate),
                }
                for tier_name, st in sorted(gate.tier_stats.items())
            },
        }

    probed_outcomes = [o for o in raw_outcomes if o.m_attr is not None]
    probe_records.sort(
        key=lambda pr: (
            pr["world_class"],
            pr["tier"],
            pr["seed"],
            pr["agent_id"],
            pr["fault_type"],
        )
    )
    probes_ok = (not run_probes) or (
        len(probed_outcomes) > 0
        and all(
            o.m_attr is not None
            and 0.0 <= o.m_attr <= 1.0
            and o.m_throttle is not None
            and 0.0 <= o.m_throttle <= 1.0
            and o.surprise_ratio is not None
            and math.isfinite(o.surprise_ratio)
            and o.surprise_within_tolerance is True
            for o in probed_outcomes
        )
        and all(
            0.0 <= pr["m_attr"] <= 1.0
            and 0.0 <= pr["m_throttle"] <= 1.0
            and math.isfinite(pr["surprise_ratio"])
            and pr["surprise_within_tolerance"] is True
            for pr in probe_records
        )
    )
    pareto_5d_ok = len(primary_5d) >= 1 and all(
        hasattr(pt, "array_flops") and hasattr(pt, "py_ops") for pt in primary_5d
    )
    gates_all_accepted = all(s.gate_report.accepted for s in world_slots) and len(world_slots) > 0
    probed_fault_types_all = sorted(
        {o.probe_fault_type for o in probed_outcomes if o.probe_fault_type is not None}
        | {str(pr["fault_type"]) for pr in probe_records}
    )
    ar8_check: dict[str, Any] = {
        "passed": bool(gates_all_accepted and probes_ok and pareto_5d_ok),
        "all_slots_gate_accepted": bool(gates_all_accepted),
        "probed_classes": sorted({o.slot.world_class for o in probed_outcomes}),
        "probed_episodes": int(len(probed_outcomes)),
        "probed_fault_types": probed_fault_types_all,
        "probes_within_surprise_tolerance": bool(probes_ok),
        "pareto_keeps_flops_and_py_ops_separate": bool(pareto_5d_ok),
    }
    if probe_fault_types is not None:
        ar8_check["probed_fault_runs"] = int(len(probe_records))

    audit_checks: dict[str, dict[str, Any]] = {
        "AR-1": ar1_check,
        "AR-2": ar2_check,
        "AR-3": ar3_check,
        "AR-4": ar4_check,
        "AR-5": ar5_check,
        "AR-6": ar6_check,
        "AR-7": ar7_check,
        "AR-8": ar8_check,
    }

    primary_modes = [m for m in modes if m.primary]
    primary_masked_viability = bool(
        primary_modes and all(m.masked_viability for m in primary_modes)
    )
    extra_pareto_fields: dict[str, Any] = {
        "audit_checks": audit_checks,
        "gate_acceptance_rates": gate_acceptance_rates,
        "split": split,
        "synchronous_tick_metadata": {
            "class_c_min_lag_ticks": int(class_c_min_lag),
            "discrete_ticks": True,
            "primary_masked_viability": primary_masked_viability,
        },
    }
    if world_schedule_cfg is not None:
        ws_summary: dict[str, Any] = {"mode": schedule_mode}
        if revert_after_shifts is not None:
            ws_summary["revert_after_shifts"] = int(revert_after_shifts)
        extra_pareto_fields["world_schedule"] = ws_summary

    # 7. Write ledger.jsonl, telemetry.jsonl, deterministic pareto.json (and optional probes.jsonl)
    output_paths = ledger.write_outputs(
        out_path,
        extra_pareto_fields=extra_pareto_fields,
        bootstrap_seed=root_seed,
    )
    pareto_payload = ledger.build_pareto_payload(
        extra_pareto_fields=extra_pareto_fields,
        bootstrap_seed=root_seed,
    )

    result_summary: dict[str, Any] = {
        "out_dir": str(out_path),
        "ledger_path": str(output_paths["ledger"]),
        "pareto_path": str(output_paths["pareto"]),
        "telemetry_path": str(output_paths["telemetry"]),
        "record_count": len(ledger.records),
        "telemetry_count": len(ledger.telemetry),
        "all_audit_gates_passed": all(v["passed"] for v in audit_checks.values()),
        "pareto": pareto_payload,
    }
    if probe_fault_types is not None:
        probes_path = out_path / "probes.jsonl"
        probe_lines = [
            json.dumps(pr, sort_keys=True, allow_nan=False, separators=(",", ":"))
            for pr in probe_records
        ]
        probes_path.write_text(
            ("\n".join(probe_lines) + ("\n" if probe_lines else "")),
            encoding="utf-8",
            newline="\n",
        )
        result_summary["probes_path"] = str(probes_path)
        result_summary["probe_record_count"] = len(probe_records)
    return result_summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `py -m testbed.cli --config <path> --out <dir>`."""
    parser = argparse.ArgumentParser(
        prog="testbed.cli",
        description="Run Subsystem 2 deterministic intelligence testbed suite.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to JSON suite configuration file (e.g. configs/smoke.json).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for ledger.jsonl, pareto.json, and telemetry.jsonl.",
    )
    parser.add_argument(
        "--agents-dir",
        type=Path,
        default=None,
        help="Optional root directory containing external <agent_id>/ bundles.",
    )
    args = parser.parse_args(argv)
    summary = run_suite(args.config, args.out, agents_dir=args.agents_dir)
    cli_report = {
        "all_audit_gates_passed": summary["all_audit_gates_passed"],
        "audit_status": {
            k: bool(v["passed"]) for k, v in sorted(summary["pareto"]["audit_checks"].items())
        },
        "primary_5d_count": len(summary["pareto"]["primary_5d"]),
        "record_count": summary["record_count"],
        "telemetry_count": summary["telemetry_count"],
    }
    print(json.dumps(cli_report, sort_keys=True, allow_nan=False))
    return 0 if summary["all_audit_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
