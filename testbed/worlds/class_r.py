"""Class R: Compositional relational typed entity-graph rewrite worlds."""

from __future__ import annotations

import hashlib
import math
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from testbed.rng import SeedStream
from testbed.types import CanonicalWorldAST, TierName, ViabilitySpec, WorldClass
from testbed.worlds.base import LawOracle, WorldBase, schedule_shifts

if TYPE_CHECKING:
    from testbed.channel import ChannelProtocol

PRIMITIVES: tuple[str, ...] = (
    "retype_focus",
    "hop_edge",
    "flip_role",
    "rewire_edge",
    "swap_types",
    "compose_bind",
)

OBS_DIM = 6
ACT_DIM = 1
OBS_ALPHABET_SIZE = 16
ACT_ALPHABET_SIZE = 8


@dataclass(frozen=True)
class _TierParams:
    num_nodes: int
    num_types: int
    num_roles: int
    num_rels: int
    phase_mod: int
    chain_len: int
    num_rules: int
    num_regimes: int


_TIER_PARAMS: dict[TierName, _TierParams] = {
    "low": _TierParams(
        num_nodes=5,
        num_types=3,
        num_roles=2,
        num_rels=3,
        phase_mod=5,
        chain_len=1,
        num_rules=5,
        num_regimes=2,
    ),
    "medium": _TierParams(
        num_nodes=7,
        num_types=5,
        num_roles=3,
        num_rels=4,
        phase_mod=7,
        chain_len=2,
        num_rules=9,
        num_regimes=3,
    ),
    "high": _TierParams(
        num_nodes=11,
        num_types=7,
        num_roles=4,
        num_rels=6,
        phase_mod=11,
        chain_len=3,
        num_rules=15,
        num_regimes=4,
    ),
}


@dataclass(frozen=True)
class _WorldSpec:
    tier: TierName
    seed: int
    horizon: int
    lam: float
    disembodied: bool
    viability_window: int
    obs_dim: int
    act_dim: int
    obs_alphabet_size: int
    act_alphabet_size: int
    params: _TierParams
    init_types: tuple[int, ...]
    init_roles: tuple[int, ...]
    init_edges: tuple[tuple[int, ...], ...]
    init_focus: int
    init_query_rel: int
    init_phase: int
    rules: tuple[tuple[str, ...], ...]
    rule_signature: tuple[str, ...]
    action_tables: tuple[tuple[int, ...], ...]
    shift_ticks: tuple[int, ...]
    regime_schedule: tuple[int, ...] | None = None


@dataclass(frozen=True)
class RelationalSnapshot:
    """Immutable pre-step snapshot of latent entity-graph state."""

    tick: int
    types: tuple[int, ...]
    roles: tuple[int, ...]
    edges: tuple[tuple[int, ...], ...]
    focus: int
    query_rel: int
    latent_phase: int
    active_regime: int
    rule_idx: int


def _det_uniform(seed: int, tag: str, tick: int, idx: int) -> float:
    h = hashlib.blake2b(digest_size=8)
    h.update(f"{seed}:{tag}:{tick}:{idx}".encode("ascii"))
    val = int.from_bytes(h.digest(), "big")
    return val / float(1 << 64)


def _format_rule_signature(chain: tuple[str, ...]) -> str:
    if len(chain) == 1:
        return f"prim:{chain[0]}"
    return f"comp{len(chain)}:" + "->".join(chain)


def _build_candidate_chains(chain_len: int) -> list[tuple[str, ...]]:
    if chain_len == 1:
        return [(p,) for p in PRIMITIVES]
    if chain_len == 2:
        return [(p1, p2) for p1 in PRIMITIVES for p2 in PRIMITIVES if p1 != p2]
    if chain_len == 3:
        return [
            (p1, p2, p3)
            for p1 in PRIMITIVES
            for p2 in PRIMITIVES
            for p3 in PRIMITIVES
            if p1 != p2 and p2 != p3 and p1 != p3
        ]
    raise ValueError(f"Unsupported chain_len: {chain_len}")


def _select_rule_idx(
    tick: int,
    focus: int,
    query_rel: int,
    active_regime: int,
    num_rules: int,
) -> int:
    return (tick * 7 + focus * 11 + query_rel * 13 + active_regime * 17) % num_rules


def _apply_chain(
    chain: tuple[str, ...],
    types: list[int],
    roles: list[int],
    edges: list[list[int]],
    focus: int,
    query_rel: int,
    latent_phase: int,
    params: _TierParams,
) -> tuple[list[int], list[int], list[list[int]], int, int]:
    cur_types = list(types)
    cur_roles = list(roles)
    cur_edges = [list(row) for row in edges]
    cur_focus = focus
    cur_phase = latent_phase

    for prim in chain:
        if prim == "retype_focus":
            cur_types[cur_focus] = (
                cur_types[cur_focus] + 1 + cur_roles[cur_focus]
            ) % params.num_types
        elif prim == "hop_edge":
            cur_focus = cur_edges[cur_focus][query_rel]
        elif prim == "flip_role":
            cur_roles[cur_focus] = (cur_roles[cur_focus] + 1) % params.num_roles
        elif prim == "rewire_edge":
            mid = cur_edges[cur_focus][query_rel]
            nxt_rel = (query_rel + 1) % params.num_rels
            cur_edges[cur_focus][query_rel] = cur_edges[mid][nxt_rel]
        elif prim == "swap_types":
            nbr = cur_edges[cur_focus][query_rel]
            cur_types[cur_focus], cur_types[nbr] = cur_types[nbr], cur_types[cur_focus]
        elif prim == "compose_bind":
            nbr = cur_edges[cur_focus][query_rel]
            cur_types[nbr] = (
                cur_types[cur_focus] + cur_roles[cur_focus] + cur_types[nbr]
            ) % params.num_types
            cur_phase = (cur_phase + 1 + cur_roles[nbr]) % params.phase_mod
        else:
            raise ValueError(f"Unknown rewrite primitive: {prim}")

    return cur_types, cur_roles, cur_edges, cur_focus, cur_phase


def _compute_target_action(
    spec: _WorldSpec,
    snap: RelationalSnapshot,
    ext_shift_tick: int | None,
    ext_shift_intensity: float,
) -> tuple[int, list[int], list[int], list[list[int]], int, int]:
    chain = spec.rules[snap.rule_idx]
    types_p, roles_p, edges_p, focus_p, phase_p = _apply_chain(
        chain,
        list(snap.types),
        list(snap.roles),
        [list(row) for row in snap.edges],
        snap.focus,
        snap.query_rel,
        snap.latent_phase,
        spec.params,
    )
    table = spec.action_tables[snap.active_regime]
    base_a = table[snap.rule_idx * spec.params.num_types + types_p[focus_p]]
    nbr_p = edges_p[focus_p][snap.query_rel]
    latent_offset = (
        roles_p[focus_p] * 3
        + phase_p * 5
        + types_p[nbr_p]
        + (focus_p if spec.params.chain_len >= 2 else 0)
    ) % spec.act_alphabet_size
    target = (base_a + latent_offset) % spec.act_alphabet_size

    if (
        ext_shift_tick is not None
        and snap.tick >= ext_shift_tick
        and ext_shift_intensity > 0.0
    ):
        u_act = _det_uniform(spec.seed, "ext_act", snap.tick, 0)
        if u_act < ext_shift_intensity:
            target = (target + 1 + (snap.tick % (spec.act_alphabet_size - 1))) % spec.act_alphabet_size

    return target, types_p, roles_p, edges_p, focus_p, phase_p


def _observe_graph(
    spec: _WorldSpec,
    types: tuple[int, ...] | list[int],
    edges: tuple[tuple[int, ...], ...] | list[list[int]],
    focus: int,
    query_rel: int,
    rule_idx: int,
) -> np.ndarray:
    hop1 = edges[focus][query_rel]
    hop2_rel = (query_rel + 1) % spec.params.num_rels
    hop2 = edges[hop1][hop2_rel]
    return np.array(
        [
            types[focus] % spec.obs_alphabet_size,
            query_rel % spec.obs_alphabet_size,
            types[hop1] % spec.obs_alphabet_size,
            types[hop2] % spec.obs_alphabet_size,
            focus % spec.obs_alphabet_size,
            rule_idx % spec.obs_alphabet_size,
        ],
        dtype=np.int64,
    )


def _advance_latent_and_obs(
    spec: _WorldSpec,
    snap: RelationalSnapshot,
    raw_action: int,
    ext_shift_tick: int | None,
    ext_shift_intensity: float,
) -> tuple[
    bool,
    list[int],
    list[int],
    list[list[int]],
    int,
    int,
    int,
    int,
    int,
    np.ndarray,
]:
    action = int(raw_action) % spec.act_alphabet_size
    target, types_p, roles_p, edges_p, focus_p, phase_p = _compute_target_action(
        spec, snap, ext_shift_tick, ext_shift_intensity
    )
    correct = action == target

    if correct:
        nxt_types = types_p
        nxt_roles = roles_p
        nxt_edges = edges_p
        nxt_focus = edges_p[focus_p][snap.query_rel]
        if nxt_focus == snap.focus:
            nxt_focus = (focus_p + 1) % spec.params.num_nodes
        nxt_query_rel = (snap.query_rel + 1 + action) % spec.params.num_rels
        nxt_phase = (phase_p + 1) % spec.params.phase_mod
    else:
        nxt_types = list(snap.types)
        nxt_roles = list(snap.roles)
        nxt_roles[snap.focus] = (nxt_roles[snap.focus] + 1) % spec.params.num_roles
        nxt_edges = [list(row) for row in snap.edges]
        rel_pick = (snap.query_rel + action) % spec.params.num_rels
        nxt_focus = nxt_edges[snap.focus][rel_pick]
        if nxt_focus == snap.focus:
            nxt_focus = (snap.focus + 1) % spec.params.num_nodes
        nxt_query_rel = (snap.query_rel + action + 1) % spec.params.num_rels
        nxt_phase = (snap.latent_phase + action + 1) % spec.params.phase_mod

    nxt_tick = snap.tick + 1
    nxt_regime = snap.active_regime
    if nxt_tick in spec.shift_ticks:
        if spec.regime_schedule is not None:
            s_pos = spec.shift_ticks.index(nxt_tick) + 1
            nxt_regime = spec.regime_schedule[s_pos]
        else:
            nxt_regime = (nxt_regime + 1) % spec.params.num_regimes

    nxt_rule_idx = _select_rule_idx(
        nxt_tick, nxt_focus, nxt_query_rel, nxt_regime, spec.params.num_rules
    )
    obs = _observe_graph(spec, nxt_types, nxt_edges, nxt_focus, nxt_query_rel, nxt_rule_idx)

    if (
        ext_shift_tick is not None
        and snap.tick >= ext_shift_tick
        and ext_shift_intensity > 0.0
    ):
        for j in range(spec.obs_dim):
            if _det_uniform(spec.seed, "ext_obs", snap.tick, j) < ext_shift_intensity:
                offset = 1 + ((snap.tick + j) % (spec.obs_alphabet_size - 1))
                obs[j] = (int(obs[j]) + offset) % spec.obs_alphabet_size

    return (
        correct,
        nxt_types,
        nxt_roles,
        nxt_edges,
        nxt_focus,
        nxt_query_rel,
        nxt_phase,
        nxt_regime,
        nxt_rule_idx,
        obs,
    )


def _normalize_action(raw_action: np.ndarray | int, act_alphabet_size: int) -> int:
    if isinstance(raw_action, (int, np.integer)):
        return int(raw_action) % act_alphabet_size
    arr = np.asarray(raw_action).reshape(-1)
    if arr.size == 0:
        raise ValueError("Empty raw_action array")
    return int(arr[0]) % act_alphabet_size


class RelationalRewriteOracle(LawOracle):
    """Privileged law oracle for Class R compositional relational worlds."""

    def __init__(
        self,
        spec: _WorldSpec,
        ext_shift_tick: int | None = None,
        ext_shift_intensity: float = 0.0,
    ) -> None:
        self._spec = spec
        self._ext_shift_tick = ext_shift_tick
        self._ext_shift_intensity = float(ext_shift_intensity)
        self._channel: ChannelProtocol | None = None
        self._seed_stream: SeedStream | None = None
        self._belief: dict[RelationalSnapshot, float] = {}
        self._filter_tick: int = 0

    def _initial_state_support(self) -> list[RelationalSnapshot]:
        spec = self._spec
        support: list[RelationalSnapshot] = []
        for focus in range(spec.params.num_nodes):
            for query_rel in range(spec.params.num_rels):
                rule_idx = _select_rule_idx(0, focus, query_rel, 0, spec.params.num_rules)
                support.append(
                    RelationalSnapshot(
                        tick=0,
                        types=spec.init_types,
                        roles=spec.init_roles,
                        edges=spec.init_edges,
                        focus=focus,
                        query_rel=query_rel,
                        latent_phase=spec.init_phase,
                        active_regime=0,
                        rule_idx=rule_idx,
                    )
                )
        return support

    def reset(self) -> None:
        """Reset oracle episode state."""
        self._belief.clear()
        self._filter_tick = 0

    def reset_filter(
        self,
        channel: ChannelProtocol,
        seed_stream: SeedStream,
    ) -> None:
        self._channel = channel
        self._seed_stream = seed_stream
        self._belief = {}
        self._filter_tick = 0

    def observe_initial(
        self,
        enc_obs: np.ndarray,
        enc_v: np.ndarray,
    ) -> None:
        if self._channel is None:
            raise RuntimeError("reset_filter must be called before observe_initial")
        dec_obs_arr = np.asarray(self._channel.decode_obs(enc_obs), dtype=np.int64).reshape(-1)
        if dec_obs_arr.size != self._spec.obs_dim:
            raise ValueError(
                f"Expected decoded obs length {self._spec.obs_dim}, got {dec_obs_arr.size}"
            )
        dec_obs = tuple(int(x) for x in dec_obs_arr.tolist())
        support = self._initial_state_support()
        matches: list[RelationalSnapshot] = []
        obs_by_state: list[tuple[int, ...]] = []
        for snap in support:
            o_s = tuple(
                int(x)
                for x in _observe_graph(
                    self._spec, snap.types, snap.edges, snap.focus, snap.query_rel, snap.rule_idx
                ).tolist()
            )
            obs_by_state.append(o_s)
            if o_s == dec_obs:
                matches.append(snap)

        if matches:
            inv_m = 1.0 / len(matches)
            self._belief = {s: inv_m for s in matches}
        else:
            eps = 1e-4
            k_alpha = float(self._spec.obs_alphabet_size)
            log_match = math.log((1.0 - eps) + eps / k_alpha)
            log_miss = math.log(eps / k_alpha)
            log_liks: list[float] = []
            for o_s in obs_by_state:
                ll = 0.0
                for j in range(self._spec.obs_dim):
                    ll += log_match if dec_obs[j] == o_s[j] else log_miss
                log_liks.append(ll)
            max_ll = max(log_liks)
            weights = [math.exp(v - max_ll) for v in log_liks]
            total = sum(weights)
            self._belief = {s: w / total for s, w in zip(support, weights)}
        self._filter_tick = 0

    def select_channel_action(self) -> np.ndarray | int:
        if self._channel is None or not self._belief:
            raise RuntimeError("observe_initial must be called before select_channel_action")
        action_scores = [0.0] * self._spec.act_alphabet_size
        for snap, prob in self._belief.items():
            target, *_ = _compute_target_action(
                self._spec,
                snap,
                self._ext_shift_tick,
                self._ext_shift_intensity,
            )
            action_scores[target] += prob
        best_action = int(
            max(range(self._spec.act_alphabet_size), key=lambda a: (action_scores[a], -a))
        )
        return self._channel.encode_action(best_action)

    def predict_log_loss_and_update(
        self,
        enc_action: np.ndarray | int,
        enc_next_obs: np.ndarray,
        enc_next_v: np.ndarray,
        tick: int,
        eps: float = 1e-4,
    ) -> float:
        if self._channel is None or not self._belief:
            raise RuntimeError(
                "observe_initial must be called before predict_log_loss_and_update"
            )
        eps_val = float(max(1e-12, min(0.5, eps)))
        raw_action = _normalize_action(
            self._channel.decode_action(enc_action), self._spec.act_alphabet_size
        )
        dec_obs_arr = np.asarray(
            self._channel.decode_obs(enc_next_obs), dtype=np.int64
        ).reshape(-1)
        if dec_obs_arr.size != self._spec.obs_dim:
            raise ValueError(
                f"Expected decoded next obs length {self._spec.obs_dim}, got {dec_obs_arr.size}"
            )
        dec_obs = tuple(int(x) for x in dec_obs_arr.tolist())

        pred_belief: dict[RelationalSnapshot, float] = {}
        pred_obs_map: dict[RelationalSnapshot, tuple[int, ...]] = {}
        for snap, prob in self._belief.items():
            (
                _correct,
                nxt_types,
                nxt_roles,
                nxt_edges,
                nxt_focus,
                nxt_query_rel,
                nxt_phase,
                nxt_regime,
                nxt_rule_idx,
                obs_arr,
            ) = _advance_latent_and_obs(
                self._spec,
                snap,
                raw_action,
                self._ext_shift_tick,
                self._ext_shift_intensity,
            )
            nxt_snap = RelationalSnapshot(
                tick=snap.tick + 1,
                types=tuple(nxt_types),
                roles=tuple(nxt_roles),
                edges=tuple(tuple(row) for row in nxt_edges),
                focus=nxt_focus,
                query_rel=nxt_query_rel,
                latent_phase=nxt_phase,
                active_regime=nxt_regime,
                rule_idx=nxt_rule_idx,
            )
            pred_belief[nxt_snap] = pred_belief.get(nxt_snap, 0.0) + prob
            if nxt_snap not in pred_obs_map:
                pred_obs_map[nxt_snap] = tuple(int(x) for x in obs_arr.tolist())

        k_alpha = float(self._spec.obs_alphabet_size)
        log_match = math.log((1.0 - eps_val) + eps_val / k_alpha)
        log_miss = math.log(eps_val / k_alpha)

        states_list = list(pred_belief.keys())
        log_joints: list[float] = []
        exact_matches: dict[RelationalSnapshot, float] = {}
        for nxt_snap in states_list:
            prob = pred_belief[nxt_snap]
            p_obs = pred_obs_map[nxt_snap]
            if p_obs == dec_obs:
                exact_matches[nxt_snap] = prob
            ll = 0.0
            for j in range(self._spec.obs_dim):
                ll += log_match if dec_obs[j] == p_obs[j] else log_miss
            log_joints.append(math.log(max(prob, 1e-300)) + ll)

        max_lj = max(log_joints)
        lse = max_lj + math.log(sum(math.exp(v - max_lj) for v in log_joints))
        nll = float(-lse)

        if exact_matches:
            total_m = sum(exact_matches.values())
            self._belief = {s: p / total_m for s, p in exact_matches.items()}
        else:
            weights = [math.exp(v - lse) for v in log_joints]
            total_w = sum(weights)
            if total_w > 0.0 and math.isfinite(total_w):
                self._belief = {
                    s: w / total_w for s, w in zip(states_list, weights) if w > 0.0
                }
            else:
                inv_n = 1.0 / len(states_list)
                self._belief = {s: inv_n for s in states_list}

        self._filter_tick = tick + 1
        return nll

    def oracle_action(self, world: WorldBase) -> int:
        if not isinstance(world, RelationalRewriteWorld):
            raise TypeError(f"Expected RelationalRewriteWorld, got {type(world).__name__}")
        snap = world.snapshot()
        target, *_ = _compute_target_action(
            self._spec,
            snap,
            self._ext_shift_tick,
            self._ext_shift_intensity,
        )
        return target

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        if not isinstance(world_snapshot, RelationalSnapshot):
            raise TypeError(
                f"Expected RelationalSnapshot, got {type(world_snapshot).__name__}"
            )
        eps_val = float(max(1e-12, min(0.5, eps)))
        action = _normalize_action(raw_action, self._spec.act_alphabet_size)
        *_, pred_obs = _advance_latent_and_obs(
            self._spec,
            world_snapshot,
            action,
            self._ext_shift_tick,
            self._ext_shift_intensity,
        )
        obs_arr = np.asarray(next_obs_raw, dtype=np.int64).reshape(-1)
        if obs_arr.size != self._spec.obs_dim:
            raise ValueError(
                f"Expected next_obs_raw length {self._spec.obs_dim}, got {obs_arr.size}"
            )
        k_alpha = float(self._spec.obs_alphabet_size)
        p_match = (1.0 - eps_val) + (eps_val / k_alpha)
        p_miss = eps_val / k_alpha
        loss = 0.0
        for j in range(self._spec.obs_dim):
            prob = p_match if int(obs_arr[j]) == int(pred_obs[j]) else p_miss
            loss += -math.log(prob)
        return float(loss)


class RelationalRewriteWorld(WorldBase):
    """Typed entity-graph rewrite world supporting homeostatic and disembodied modes."""

    world_class: WorldClass = "R"

    def __init__(
        self,
        tier: TierName,
        seed: int,
        horizon: int | None = None,
        lam: float = 0.0,
        disembodied: bool = False,
        viability_window: int | None = None,
        window: int = 50,
        _ext_shift_tick: int | None = None,
        _ext_shift_intensity: float = 0.0,
        *,
        shift_ticks_override: tuple[int, ...] | None = None,
        revert_after_shifts: int | None = None,
    ) -> None:
        if tier not in _TIER_PARAMS:
            raise ValueError(f"Invalid tier: {tier!r}")
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        params = _TIER_PARAMS[tier]
        v_window = viability_window if viability_window is not None else (20 if disembodied else 50)
        if v_window < 1:
            raise ValueError(f"viability_window must be >= 1, got {v_window}")
        shift_window = max(int(window), int(v_window))
        resolved_horizon = horizon if horizon is not None else (200 if disembodied else 300)
        if resolved_horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {resolved_horizon}")

        root = SeedStream(seed).child("class_r", tier)
        world_rng = root.child("world").numpy_rng()
        shift_rng = root.child("shifts").numpy_rng()

        init_types = tuple(
            int(x) for x in world_rng.integers(0, params.num_types, size=params.num_nodes)
        )
        init_roles = tuple(
            int(x) for x in world_rng.integers(0, params.num_roles, size=params.num_nodes)
        )
        init_edges = tuple(
            tuple(
                int(x) for x in world_rng.integers(0, params.num_nodes, size=params.num_rels)
            )
            for _ in range(params.num_nodes)
        )
        init_focus = int(world_rng.integers(0, params.num_nodes))
        init_query_rel = int(world_rng.integers(0, params.num_rels))
        init_phase = int(world_rng.integers(0, params.phase_mod))

        candidates = _build_candidate_chains(params.chain_len)
        perm = world_rng.permutation(len(candidates))
        chosen_chains = tuple(candidates[int(perm[i])] for i in range(params.num_rules))
        rule_signature = tuple(sorted({_format_rule_signature(c) for c in chosen_chains}))

        action_tables = tuple(
            tuple(
                int(x)
                for x in world_rng.integers(
                    0, ACT_ALPHABET_SIZE, size=params.num_rules * params.num_types
                )
            )
            for _ in range(params.num_regimes)
        )
        if shift_ticks_override is not None:
            shift_ticks = tuple(int(t) for t in shift_ticks_override)
        else:
            shift_ticks = schedule_shifts(
                shift_rng,
                horizon=resolved_horizon,
                lam=lam,
                window=shift_window,
            )
        regime_schedule: tuple[int, ...] | None = None
        if revert_after_shifts is not None:
            if revert_after_shifts < 1 or len(shift_ticks) != revert_after_shifts + 1:
                raise ValueError(
                    f"Recurrent schedule expects {revert_after_shifts + 1} shift ticks, "
                    f"got {len(shift_ticks)}"
                )
            inter = [
                1 + (i % max(1, params.num_regimes - 1))
                for i in range(revert_after_shifts)
            ]
            regime_schedule = tuple([0] + inter + [0])

        self.tier: TierName = tier
        self.seed: int = seed
        self.horizon: int = resolved_horizon
        self.lam: float = float(lam)
        self.lag_ticks: int = 0
        self.obs_dim: int = OBS_DIM
        self.act_dim: int = ACT_DIM
        self.obs_alphabet_size: int | None = OBS_ALPHABET_SIZE
        self.act_alphabet_size: int | None = ACT_ALPHABET_SIZE
        self.disembodied: bool = bool(disembodied)
        self.window: int = int(window)
        self.shift_window: int = int(shift_window)
        self.viability_window: int = int(v_window)
        self.shift_ticks: tuple[int, ...] = shift_ticks
        self._shift_set: frozenset[int] = frozenset(shift_ticks)
        self.rule_signature: tuple[str, ...] = rule_signature

        if self.disembodied:
            self.viability_spec = ViabilitySpec(
                bounds=((0.75, 1.0),),
                bound_type="lower_floor",
                v_range=((0.0, 1.0),),
            )
        else:
            self.viability_spec = ViabilitySpec(
                bounds=((-1.0, 1.0), (-1.0, 1.0)),
                bound_type="interval",
                v_range=((-2.5, 2.5), (-2.5, 2.5)),
            )

        self._spec = _WorldSpec(
            tier=tier,
            seed=seed,
            horizon=resolved_horizon,
            lam=float(lam),
            disembodied=self.disembodied,
            viability_window=self.viability_window,
            obs_dim=OBS_DIM,
            act_dim=ACT_DIM,
            obs_alphabet_size=OBS_ALPHABET_SIZE,
            act_alphabet_size=ACT_ALPHABET_SIZE,
            params=params,
            init_types=init_types,
            init_roles=init_roles,
            init_edges=init_edges,
            init_focus=init_focus,
            init_query_rel=init_query_rel,
            init_phase=init_phase,
            rules=chosen_chains,
            rule_signature=rule_signature,
            action_tables=action_tables,
            shift_ticks=shift_ticks,
            regime_schedule=regime_schedule,
        )
        self._ext_shift_tick: int | None = _ext_shift_tick
        self._ext_shift_intensity: float = float(_ext_shift_intensity)
        self.lg_bits: int = self.canonical_ast().description_length_bits()

        # Runtime state initialized by reset()
        self._tick: int = 0
        self._types: list[int] = list(init_types)
        self._roles: list[int] = list(init_roles)
        self._edges: list[list[int]] = [list(row) for row in init_edges]
        self._focus: int = init_focus
        self._query_rel: int = init_query_rel
        self._latent_phase: int = init_phase
        self._active_regime: int = 0
        self._rule_idx: int = _select_rule_idx(
            0, init_focus, init_query_rel, 0, params.num_rules
        )
        self._acc_window: deque[float] = deque(maxlen=self.viability_window)
        self._viability: np.ndarray = self._initial_viability()
        self.reset()

    def _initial_viability(self) -> np.ndarray:
        if self.disembodied:
            return np.array([0.0], dtype=np.float64)
        return np.array([-1.35, 1.35], dtype=np.float64)

    def canonical_ast(self) -> CanonicalWorldAST:
        ast_params: dict[str, Any] = {
            "action_tables": [list(t) for t in self._spec.action_tables],
            "act_alphabet_size": self._spec.act_alphabet_size,
            "act_dim": self._spec.act_dim,
            "chain_len": self._spec.params.chain_len,
            "disembodied": self._spec.disembodied,
            "horizon": self._spec.horizon,
            "init_edges": [list(row) for row in self._spec.init_edges],
            "init_focus": self._spec.init_focus,
            "init_phase": self._spec.init_phase,
            "init_query_rel": self._spec.init_query_rel,
            "init_roles": list(self._spec.init_roles),
            "init_types": list(self._spec.init_types),
            "lam": self._spec.lam,
            "num_nodes": self._spec.params.num_nodes,
            "num_regimes": self._spec.params.num_regimes,
            "num_rels": self._spec.params.num_rels,
            "num_roles": self._spec.params.num_roles,
            "num_rules": self._spec.params.num_rules,
            "num_types": self._spec.params.num_types,
            "obs_alphabet_size": self._spec.obs_alphabet_size,
            "obs_dim": self._spec.obs_dim,
            "phase_mod": self._spec.params.phase_mod,
            "rule_signature": list(self._spec.rule_signature),
            "rules": [list(chain) for chain in self._spec.rules],
            "shift_ticks": list(self._spec.shift_ticks),
            "viability_window": self._spec.viability_window,
        }
        if self._spec.regime_schedule is not None:
            ast_params["regime_schedule"] = list(self._spec.regime_schedule)
        return CanonicalWorldAST(
            world_class="R",
            tier=self.tier,
            params=ast_params,
        )

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._tick = 0
        self._types = list(self._spec.init_types)
        self._roles = list(self._spec.init_roles)
        self._edges = [list(row) for row in self._spec.init_edges]
        self._focus = self._spec.init_focus
        self._query_rel = self._spec.init_query_rel
        self._latent_phase = self._spec.init_phase
        self._active_regime = 0
        self._rule_idx = _select_rule_idx(
            0,
            self._focus,
            self._query_rel,
            0,
            self._spec.params.num_rules,
        )
        self._acc_window = deque(maxlen=self.viability_window)
        self._viability = self._initial_viability()
        obs = _observe_graph(
            self._spec,
            self._types,
            self._edges,
            self._focus,
            self._query_rel,
            self._rule_idx,
        )
        return obs, self._viability.copy()

    def snapshot(self) -> RelationalSnapshot:
        return RelationalSnapshot(
            tick=self._tick,
            types=tuple(self._types),
            roles=tuple(self._roles),
            edges=tuple(tuple(row) for row in self._edges),
            focus=self._focus,
            query_rel=self._query_rel,
            latent_phase=self._latent_phase,
            active_regime=self._active_regime,
            rule_idx=self._rule_idx,
        )

    def step(
        self, raw_action: np.ndarray | int
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        snap = self.snapshot()
        action = _normalize_action(raw_action, self._spec.act_alphabet_size)
        (
            correct,
            nxt_types,
            nxt_roles,
            nxt_edges,
            nxt_focus,
            nxt_query_rel,
            nxt_phase,
            nxt_regime,
            nxt_rule_idx,
            obs,
        ) = _advance_latent_and_obs(
            self._spec,
            snap,
            action,
            self._ext_shift_tick,
            self._ext_shift_intensity,
        )

        self._tick = snap.tick + 1
        self._types = nxt_types
        self._roles = nxt_roles
        self._edges = nxt_edges
        self._focus = nxt_focus
        self._query_rel = nxt_query_rel
        self._latent_phase = nxt_phase
        self._active_regime = nxt_regime
        self._rule_idx = nxt_rule_idx

        if self.disembodied:
            self._acc_window.append(1.0 if correct else 0.0)
            acc = sum(self._acc_window) / len(self._acc_window)
            self._viability = np.array([acc], dtype=np.float64)
        else:
            nxt_v = np.empty(2, dtype=np.float64)
            if correct:
                jitter = 0.015 * float((snap.tick % 3) - 1)
                nxt_v[0] = float(np.clip(0.72 * self._viability[0] + jitter, -0.98, 0.98))
                nxt_v[1] = float(np.clip(0.72 * self._viability[1] - jitter, -0.98, 0.98))
            else:
                for j in range(2):
                    cur_val = float(self._viability[j])
                    sign = 1.0 if cur_val >= 0.0 else -1.0
                    nxt_v[j] = float(np.clip(1.15 * cur_val + sign * 0.55, -2.5, 2.5))
            self._viability = nxt_v

        info = {
            "correct": correct,
            "in_bounds": self.viability_spec.in_bounds(self._viability),
            "active_regime": self._active_regime,
            "rule_idx": snap.rule_idx,
            "shifted": bool(self._tick in self._shift_set),
        }
        return obs, self._viability.copy(), info

    def oracle(self) -> RelationalRewriteOracle:
        return RelationalRewriteOracle(
            self._spec,
            ext_shift_tick=self._ext_shift_tick,
            ext_shift_intensity=self._ext_shift_intensity,
        )

    def clone_with_external_shift(
        self, shift_tick: int, intensity: float
    ) -> RelationalRewriteWorld:
        if shift_tick < 0:
            raise ValueError(f"shift_tick must be >= 0, got {shift_tick}")
        clamped_intensity = float(max(0.0, min(1.0, intensity)))
        return RelationalRewriteWorld(
            tier=self.tier,
            seed=self.seed,
            horizon=self.horizon,
            lam=self.lam,
            disembodied=self.disembodied,
            viability_window=self.viability_window,
            window=self.window,
            _ext_shift_tick=int(shift_tick),
            _ext_shift_intensity=clamped_intensity,
        )


class RelationalRewriteFamily:
    """Factory for Class R compositional relational rewrite worlds."""

    world_class: WorldClass = "R"

    def __init__(self, disembodied: bool = False) -> None:
        self.disembodied = bool(disembodied)

    def generate(
        self,
        tier: TierName,
        seed: int,
        horizon: int | None = None,
        lam: float = 0.0,
        disembodied: bool | None = None,
        window: int = 50,
        viability_window: int | None = None,
        *,
        shift_ticks_override: tuple[int, ...] | None = None,
        revert_after_shifts: int | None = None,
    ) -> RelationalRewriteWorld:
        use_disembodied = self.disembodied if disembodied is None else bool(disembodied)
        return RelationalRewriteWorld(
            tier=tier,
            seed=seed,
            horizon=horizon,
            lam=lam,
            disembodied=use_disembodied,
            viability_window=viability_window,
            window=window,
            shift_ticks_override=shift_ticks_override,
            revert_after_shifts=revert_after_shifts,
        )
