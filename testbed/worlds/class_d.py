"""Class D: Discrete Causal Automata world generator and privileged oracle."""

from __future__ import annotations

import hashlib
import math
from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from testbed.rng import SeedStream
from testbed.types import CanonicalWorldAST, TierName, ViabilitySpec, WorldClass
from testbed.worlds.base import LawOracle, WorldBase, schedule_shifts

if TYPE_CHECKING:
    from testbed.channel import ChannelProtocol


@dataclass(frozen=True)
class _TierConfig:
    obs_dim: int
    act_dim: int
    obs_alphabet_size: int
    act_alphabet_size: int
    num_fst_states: int
    num_circuit_bits: int
    fan_in: int
    num_vis_circuit_bits: int
    alias_target: bool


_TIER_CONFIGS: dict[TierName, _TierConfig] = {
    "low": _TierConfig(
        obs_dim=3,
        act_dim=1,
        obs_alphabet_size=8,
        act_alphabet_size=5,
        num_fst_states=5,
        num_circuit_bits=4,
        fan_in=2,
        num_vis_circuit_bits=2,
        alias_target=False,
    ),
    "medium": _TierConfig(
        obs_dim=4,
        act_dim=1,
        obs_alphabet_size=12,
        act_alphabet_size=6,
        num_fst_states=6,
        num_circuit_bits=6,
        fan_in=3,
        num_vis_circuit_bits=4,
        alias_target=True,
    ),
    "high": _TierConfig(
        obs_dim=5,
        act_dim=1,
        obs_alphabet_size=16,
        act_alphabet_size=8,
        num_fst_states=8,
        num_circuit_bits=8,
        fan_in=4,
        num_vis_circuit_bits=4,
        alias_target=True,
    ),
}

_HOMEO_MAX = 5
_HOMEO_INIT_MAG = 4
_HOMEO_SCALE = 0.5


@dataclass(frozen=True)
class _DiscreteSnapshot:
    tick: int
    q: int
    circuit_bits: tuple[int, ...]
    homeo: tuple[int, ...]


@dataclass(frozen=True)
class _RegimeTables:
    fst_next: tuple[tuple[int, ...], ...]
    fst_out: tuple[tuple[int, ...], ...]
    circuit_wires: tuple[tuple[int, ...], ...]
    circuit_luts: tuple[tuple[int, ...], ...]
    emit_table: tuple[tuple[int, ...], ...]
    base_act: tuple[int, ...]
    hid_offset: tuple[int, ...]

    def to_ast_dict(self) -> dict[str, Any]:
        return {
            "fst_next": [list(row) for row in self.fst_next],
            "fst_out": [list(row) for row in self.fst_out],
            "circuit_wires": [list(row) for row in self.circuit_wires],
            "circuit_luts": [list(row) for row in self.circuit_luts],
            "emit_table": [list(row) for row in self.emit_table],
            "base_act": list(self.base_act),
            "hid_offset": list(self.hid_offset),
        }


@dataclass(frozen=True)
class _WorldLaws:
    tier: TierName
    cfg: _TierConfig
    regimes: tuple[_RegimeTables, ...]
    shift_ticks: tuple[int, ...]
    external_shift_tick: int | None
    external_shift_intensity: float
    external_regimes: tuple[_RegimeTables, ...] | None
    seed: int = 0

    def regime_at(self, tick: int) -> _RegimeTables:
        idx = bisect_right(self.shift_ticks, tick)
        if (
            self.external_shift_tick is not None
            and self.external_regimes is not None
            and tick >= self.external_shift_tick
        ):
            return self.external_regimes[idx]
        return self.regimes[idx]


def _det_ext_uniform(seed: int, shift_tick: int, tick: int, channel: int) -> float:
    h = hashlib.blake2b(
        f"{seed}:ext_obs:{shift_tick}:{tick}:{channel}".encode("ascii"),
        digest_size=8,
    ).digest()
    return int.from_bytes(h, "big") / float(1 << 64)


def _apply_ext_obs_shift(
    obs: tuple[int, ...], laws: _WorldLaws, tick: int
) -> tuple[int, ...]:
    if (
        laws.external_shift_tick is None
        or laws.external_shift_intensity <= 0.0
        or tick < laws.external_shift_tick
    ):
        return obs
    alpha = laws.cfg.obs_alphabet_size
    out = list(obs)
    for j in range(laws.cfg.obs_dim):
        if _det_ext_uniform(laws.seed, laws.external_shift_tick, tick, j) < laws.external_shift_intensity:
            offset = 1 + ((tick + j) % (alpha - 1))
            out[j] = (out[j] + offset) % alpha
    return tuple(out)


def _parse_discrete_action(raw_action: np.ndarray | int, act_alphabet_size: int) -> int:
    if isinstance(raw_action, (int, np.integer)):
        act = int(raw_action)
    else:
        arr = np.asarray(raw_action)
        if arr.ndim == 0:
            act = int(arr.item())
        elif arr.shape == (1,):
            act = int(arr[0])
        else:
            raise ValueError(f"Expected scalar or shape (1,) action, got shape {arr.shape}")
    if not (0 <= act < act_alphabet_size):
        raise ValueError(f"Action {act} out of range [0, {act_alphabet_size})")
    return act


def _vis_and_hid_indices(
    cfg: _TierConfig, q: int, circuit_bits: tuple[int, ...]
) -> tuple[int, int]:
    if not cfg.alias_target:
        # On low tier, expose full FST state and visible circuit slice
        vis_idx = q
        for i in range(cfg.num_vis_circuit_bits):
            vis_idx = (vis_idx << 1) | circuit_bits[i]
        hid_idx = 0
        for i in range(cfg.num_vis_circuit_bits, cfg.num_circuit_bits):
            hid_idx = (hid_idx << 1) | circuit_bits[i]
        return vis_idx, hid_idx

    # On medium/high tiers, alias FST quotient (q >> 1) and hidden circuit bits
    vis_idx = q & 1
    for i in range(cfg.num_vis_circuit_bits):
        vis_idx = (vis_idx << 1) | circuit_bits[i]
    hid_idx = q >> 1
    for i in range(cfg.num_vis_circuit_bits, cfg.num_circuit_bits):
        hid_idx = (hid_idx << 1) | circuit_bits[i]
    return vis_idx, hid_idx


def _target_action(
    cfg: _TierConfig, reg: _RegimeTables, q: int, circuit_bits: tuple[int, ...]
) -> int:
    vis_idx, hid_idx = _vis_and_hid_indices(cfg, q, circuit_bits)
    return (reg.base_act[vis_idx] + reg.hid_offset[hid_idx]) % cfg.act_alphabet_size


def _next_latent(
    cfg: _TierConfig,
    reg: _RegimeTables,
    q: int,
    circuit_bits: tuple[int, ...],
    action: int,
) -> tuple[int, tuple[int, ...]]:
    q_next = reg.fst_next[q][action]
    out_mask = reg.fst_out[q][action]
    next_bits: list[int] = []
    for i in range(cfg.num_circuit_bits):
        nb_idx = 0
        for w in reg.circuit_wires[i]:
            nb_idx = (nb_idx << 1) | circuit_bits[w]
        drive = (out_mask >> i) & 1
        next_bits.append(reg.circuit_luts[i][nb_idx] ^ drive)
    return q_next, tuple(next_bits)


def _emit_observation(
    cfg: _TierConfig, reg: _RegimeTables, q: int, circuit_bits: tuple[int, ...]
) -> tuple[int, ...]:
    vis_idx, _ = _vis_and_hid_indices(cfg, q, circuit_bits)
    return reg.emit_table[vis_idx]


def _build_regime(stream: SeedStream, cfg: _TierConfig) -> _RegimeTables:
    rng = stream.numpy_rng()
    q_size = cfg.num_fst_states
    a_size = cfg.act_alphabet_size
    n_bits = cfg.num_circuit_bits

    # FST next-state table: each action induces a full cyclic permutation (no fixed points)
    fst_cols: list[list[int]] = []
    for _a in range(a_size):
        order = rng.permutation(q_size).tolist()
        col = [0] * q_size
        for pos in range(q_size):
            col[order[pos]] = int(order[(pos + 1) % q_size])
        fst_cols.append(col)
    fst_next = tuple(
        tuple(fst_cols[a][q] for a in range(a_size)) for q in range(q_size)
    )

    # FST output drive masks: ensure every bit varies across q for each action
    mask_limit = 1 << n_bits
    fst_out_mut = [
        [int(rng.integers(0, mask_limit)) for _a in range(a_size)]
        for _q in range(q_size)
    ]
    for a in range(a_size):
        for bit_i in range(n_bits):
            col_bits = {(fst_out_mut[q][a] >> bit_i) & 1 for q in range(q_size)}
            if len(col_bits) == 1:
                fst_out_mut[0][a] ^= 1 << bit_i
    fst_out = tuple(tuple(row) for row in fst_out_mut)

    # Local graph-neighborhood boolean circuits with balanced LUTs
    wires_list: list[tuple[int, ...]] = []
    luts_list: list[tuple[int, ...]] = []
    lut_len = 1 << cfg.fan_in
    radius = max(1, (cfg.fan_in + 1) // 2)
    for i in range(n_bits):
        candidates = [(i + off) % n_bits for off in range(-radius, radius + 1)]
        # Deduplicate while preserving order if n_bits is small
        unique_candidates = list(dict.fromkeys(candidates))
        chosen_pos = rng.choice(len(unique_candidates), size=cfg.fan_in, replace=False)
        wires_list.append(tuple(int(unique_candidates[p]) for p in sorted(chosen_pos)))

        half = lut_len // 2
        lut_arr = np.array([0] * half + [1] * half, dtype=np.int64)
        rng.shuffle(lut_arr)
        luts_list.append(tuple(int(x) for x in lut_arr.tolist()))

    # Visible / hidden index counts
    if not cfg.alias_target:
        num_vis = q_size * (1 << cfg.num_vis_circuit_bits)
        num_hid = 1 << (n_bits - cfg.num_vis_circuit_bits)
    else:
        num_vis = 2 * (1 << cfg.num_vis_circuit_bits)
        num_hid = (q_size // 2) * (1 << (n_bits - cfg.num_vis_circuit_bits))

    # Injective aliased emission table mapping vis_idx -> obs_dim discrete symbols
    emit_rows: list[tuple[int, ...]] = []
    seen_obs: set[tuple[int, ...]] = set()
    while len(emit_rows) < num_vis:
        cand = tuple(int(x) for x in rng.integers(0, cfg.obs_alphabet_size, size=cfg.obs_dim).tolist())
        if cand not in seen_obs:
            seen_obs.add(cand)
            emit_rows.append(cand)

    # Balanced target action over visible and hidden components
    base_reps = (num_vis + a_size - 1) // a_size
    base_pool = np.tile(np.arange(a_size, dtype=np.int64), base_reps)[:num_vis]
    rng.shuffle(base_pool)
    base_act = tuple(int(x) for x in base_pool.tolist())

    if not cfg.alias_target:
        hid_offset = tuple(0 for _ in range(num_hid))
    else:
        hid_reps = (num_hid + a_size - 1) // a_size
        hid_pool = np.tile(np.arange(a_size, dtype=np.int64), hid_reps)[:num_hid]
        rng.shuffle(hid_pool)
        hid_offset = tuple(int(x) for x in hid_pool.tolist())

    return _RegimeTables(
        fst_next=fst_next,
        fst_out=fst_out,
        circuit_wires=tuple(wires_list),
        circuit_luts=tuple(luts_list),
        emit_table=tuple(emit_rows),
        base_act=base_act,
        hid_offset=hid_offset,
    )


def _remap_count(total: int, intensity: float) -> int:
    if intensity <= 0.0 or total <= 0:
        return 0
    return min(total, max(1, round(intensity * total)))


def _smooth_structural_count(total: int, intensity: float) -> int:
    """Gradually remap chaotic FST/circuit entries above 0.55 without low-intensity cliffs."""
    if intensity <= 0.55 or total <= 0:
        return 0
    scaled = (intensity - 0.55) / 0.45
    return min(total, int(round(scaled * total)))


def _apply_external_shift(
    reg: _RegimeTables,
    cfg: _TierConfig,
    shift_stream: SeedStream,
    intensity: float,
) -> _RegimeTables:
    """Remap a deterministic nested subset of transition/emission entries scaled by intensity."""
    if intensity <= 0.0:
        return reg

    rng = shift_stream.numpy_rng()
    q_size = cfg.num_fst_states
    a_size = cfg.act_alphabet_size

    # 1. FST next-state remapping (smoothly ramped above 0.55 to avoid 10-tick jump cliffs)
    flat_next = [val for row in reg.fst_next for val in row]
    next_perm = rng.permutation(len(flat_next))
    next_deltas = rng.integers(1, q_size, size=len(flat_next))
    for idx in next_perm[: _smooth_structural_count(len(flat_next), intensity)]:
        i = int(idx)
        flat_next[i] = (flat_next[i] + int(next_deltas[i])) % q_size
    fst_next = tuple(
        tuple(flat_next[q * a_size : (q + 1) * a_size]) for q in range(q_size)
    )

    # 2. FST output mask remapping
    flat_out = [val for row in reg.fst_out for val in row]
    out_perm = rng.permutation(len(flat_out))
    out_xor = rng.integers(1, 1 << cfg.num_circuit_bits, size=len(flat_out))
    for idx in out_perm[: _smooth_structural_count(len(flat_out), intensity)]:
        i = int(idx)
        flat_out[i] ^= int(out_xor[i])
    fst_out = tuple(
        tuple(flat_out[q * a_size : (q + 1) * a_size]) for q in range(q_size)
    )

    # 3. Boolean circuit LUT bit flips
    lut_len = 1 << cfg.fan_in
    flat_luts = [val for row in reg.circuit_luts for val in row]
    lut_perm = rng.permutation(len(flat_luts))
    for idx in lut_perm[: _smooth_structural_count(len(flat_luts), intensity)]:
        i = int(idx)
        flat_luts[i] ^= 1
    circuit_luts = tuple(
        tuple(flat_luts[g * lut_len : (g + 1) * lut_len]) for g in range(cfg.num_circuit_bits)
    )

    # 4. Observation emission symbol remapping (gradual without forced cliff)
    num_vis = len(reg.emit_table)
    flat_emit = [sym for row in reg.emit_table for sym in row]
    emit_perm = rng.permutation(len(flat_emit))
    emit_deltas = rng.integers(1, cfg.obs_alphabet_size, size=len(flat_emit))
    for idx in emit_perm[: _smooth_structural_count(len(flat_emit), intensity)]:
        i = int(idx)
        flat_emit[i] = (flat_emit[i] + int(emit_deltas[i])) % cfg.obs_alphabet_size
    emit_table = tuple(
        tuple(flat_emit[v * cfg.obs_dim : (v + 1) * cfg.obs_dim]) for v in range(num_vis)
    )

    # 5. Target action remapping
    base_act_list = list(reg.base_act)
    base_perm = rng.permutation(len(base_act_list))
    base_deltas = rng.integers(1, a_size, size=len(base_act_list))
    for idx in base_perm[: _remap_count(len(base_act_list), intensity)]:
        i = int(idx)
        base_act_list[i] = (base_act_list[i] + int(base_deltas[i])) % a_size

    hid_offset_list = list(reg.hid_offset)
    if cfg.alias_target:
        hid_perm = rng.permutation(len(hid_offset_list))
        hid_deltas = rng.integers(1, a_size, size=len(hid_offset_list))
        for idx in hid_perm[: _remap_count(len(hid_offset_list), intensity)]:
            i = int(idx)
            hid_offset_list[i] = (hid_offset_list[i] + int(hid_deltas[i])) % a_size

    return _RegimeTables(
        fst_next=fst_next,
        fst_out=fst_out,
        circuit_wires=reg.circuit_wires,
        circuit_luts=circuit_luts,
        emit_table=emit_table,
        base_act=tuple(base_act_list),
        hid_offset=tuple(hid_offset_list),
    )


class DiscreteAutomataOracle(LawOracle):
    """Privileged law oracle bound to a fixed Class D world's law tables."""

    def __init__(self, laws: _WorldLaws) -> None:
        self._laws = laws
        self._channel: ChannelProtocol | None = None
        self._seed_stream: SeedStream | None = None
        self._filter_tick: int = 0
        self._belief: dict[tuple[int, tuple[int, ...]], float] = {}
        self._all_states: tuple[tuple[int, tuple[int, ...]], ...] | None = None

    def _get_all_states(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        if self._all_states is None:
            cfg = self._laws.cfg
            n_bits = cfg.num_circuit_bits
            states: list[tuple[int, tuple[int, ...]]] = []
            for q in range(cfg.num_fst_states):
                for mask in range(1 << n_bits):
                    bits = tuple((mask >> (n_bits - 1 - i)) & 1 for i in range(n_bits))
                    states.append((q, bits))
            self._all_states = tuple(states)
        return self._all_states

    def reset(self) -> None:
        self._filter_tick = 0
        self._belief.clear()

    def reset_filter(
        self,
        channel: ChannelProtocol,
        seed_stream: SeedStream,
    ) -> None:
        self._channel = channel
        self._seed_stream = seed_stream
        self._filter_tick = 0
        self._belief = {}

    def observe_initial(
        self,
        enc_obs: np.ndarray,
        enc_v: np.ndarray,
    ) -> None:
        if self._channel is None:
            raise RuntimeError("reset_filter must be called before observe_initial")
        dec_obs_arr = np.asarray(self._channel.decode_obs(enc_obs), dtype=np.int64).reshape(-1)
        cfg = self._laws.cfg
        if dec_obs_arr.size != cfg.obs_dim:
            raise ValueError(
                f"Expected decoded obs length {cfg.obs_dim}, got {dec_obs_arr.size}"
            )
        dec_obs = tuple(int(x) for x in dec_obs_arr.tolist())
        reg0 = self._laws.regime_at(0)
        all_states = self._get_all_states()

        matches = [
            s for s in all_states if _emit_observation(cfg, reg0, s[0], s[1]) == dec_obs
        ]
        if matches:
            inv_m = 1.0 / len(matches)
            self._belief = {s: inv_m for s in matches}
        else:
            eps = 1e-4
            p_match = (1.0 - eps) + eps / cfg.obs_alphabet_size
            p_miss = eps / cfg.obs_alphabet_size
            log_match = math.log(p_match)
            log_miss = math.log(p_miss)
            log_liks: list[float] = []
            for s in all_states:
                emit_s = _emit_observation(cfg, reg0, s[0], s[1])
                ll = 0.0
                for j in range(cfg.obs_dim):
                    ll += log_match if dec_obs[j] == emit_s[j] else log_miss
                log_liks.append(ll)
            max_ll = max(log_liks)
            weights = [math.exp(v - max_ll) for v in log_liks]
            total = sum(weights)
            self._belief = {s: w / total for s, w in zip(all_states, weights)}
        self._filter_tick = 0

    def select_channel_action(self) -> np.ndarray | int:
        if self._channel is None or not self._belief:
            raise RuntimeError("observe_initial must be called before select_channel_action")
        cfg = self._laws.cfg
        reg = self._laws.regime_at(self._filter_tick)
        action_scores = [0.0] * cfg.act_alphabet_size
        for (q, bits), prob in self._belief.items():
            a_tgt = _target_action(cfg, reg, q, bits)
            action_scores[a_tgt] += prob
        best_action = int(
            max(range(cfg.act_alphabet_size), key=lambda a: (action_scores[a], -a))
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
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be in (0, 1), got {eps}")
        cfg = self._laws.cfg
        raw_action = _parse_discrete_action(
            self._channel.decode_action(enc_action), cfg.act_alphabet_size
        )
        dec_obs_arr = np.asarray(
            self._channel.decode_obs(enc_next_obs), dtype=np.int64
        ).reshape(-1)
        if dec_obs_arr.size != cfg.obs_dim:
            raise ValueError(
                f"Expected decoded next obs length {cfg.obs_dim}, got {dec_obs_arr.size}"
            )
        dec_obs = tuple(int(x) for x in dec_obs_arr.tolist())
        reg = self._laws.regime_at(tick)

        pred_belief: dict[tuple[int, tuple[int, ...]], float] = {}
        for (q, bits), prob in self._belief.items():
            nxt = _next_latent(cfg, reg, q, bits, raw_action)
            pred_belief[nxt] = pred_belief.get(nxt, 0.0) + prob

        p_match = (1.0 - eps) + eps / cfg.obs_alphabet_size
        p_miss = eps / cfg.obs_alphabet_size
        log_match = math.log(p_match)
        log_miss = math.log(p_miss)

        states_list = list(pred_belief.keys())
        log_joints: list[float] = []
        exact_matches: dict[tuple[int, tuple[int, ...]], float] = {}
        for state in states_list:
            prob = pred_belief[state]
            pred_obs = _apply_ext_obs_shift(
                _emit_observation(cfg, reg, state[0], state[1]),
                self._laws,
                tick,
            )
            if pred_obs == dec_obs:
                exact_matches[state] = prob
            ll = 0.0
            for j in range(cfg.obs_dim):
                ll += log_match if dec_obs[j] == pred_obs[j] else log_miss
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
                all_s = self._get_all_states()
                inv_n = 1.0 / len(all_s)
                self._belief = {s: inv_n for s in all_s}

        self._filter_tick = tick + 1
        return nll

    def oracle_action(self, world: WorldBase) -> int:
        if not isinstance(world, DiscreteAutomataWorld):
            raise TypeError(f"Expected DiscreteAutomataWorld, got {type(world).__name__}")
        snap = world.snapshot()
        reg = self._laws.regime_at(snap.tick)
        return _target_action(self._laws.cfg, reg, snap.q, snap.circuit_bits)

    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        if not isinstance(world_snapshot, _DiscreteSnapshot):
            raise TypeError(
                f"Expected _DiscreteSnapshot, got {type(world_snapshot).__name__}"
            )
        if not (0.0 < eps < 1.0):
            raise ValueError(f"eps must be in (0, 1), got {eps}")
        next_arr = np.asarray(next_obs_raw)
        if next_arr.shape != (self._laws.cfg.obs_dim,):
            raise ValueError(
                f"Expected next_obs_raw shape ({self._laws.cfg.obs_dim},), got {next_arr.shape}"
            )

        action = _parse_discrete_action(raw_action, self._laws.cfg.act_alphabet_size)
        reg = self._laws.regime_at(world_snapshot.tick)
        q_next, b_next = _next_latent(
            self._laws.cfg, reg, world_snapshot.q, world_snapshot.circuit_bits, action
        )
        pred_obs = _apply_ext_obs_shift(
            _emit_observation(self._laws.cfg, reg, q_next, b_next),
            self._laws,
            world_snapshot.tick,
        )

        p_match = (1.0 - eps) + eps / self._laws.cfg.obs_alphabet_size
        p_miss = eps / self._laws.cfg.obs_alphabet_size
        loss = 0.0
        for j in range(self._laws.cfg.obs_dim):
            sym = int(next_arr[j])
            loss -= math.log(p_match if sym == pred_obs[j] else p_miss)
        return float(loss)


class DiscreteAutomataWorld(WorldBase):
    """Class D world: finite-state transducer + boolean circuit + aliased discrete emissions."""

    world_class: WorldClass = "D"

    def __init__(
        self,
        tier: TierName = "low",
        seed: int = 0,
        horizon: int = 400,
        lam: float = 0.0,
        window: int = 50,
        _laws: _WorldLaws | None = None,
        *,
        shift_ticks_override: tuple[int, ...] | None = None,
        revert_after_shifts: int | None = None,
    ) -> None:
        if tier not in _TIER_CONFIGS:
            raise ValueError(f"Unknown tier: {tier!r}")
        if horizon <= 0:
            raise ValueError(f"horizon must be positive, got {horizon}")
        if lam < 0.0 or not math.isfinite(lam):
            raise ValueError(f"lam must be finite and >= 0, got {lam}")

        cfg = _TIER_CONFIGS[tier]
        self.tier: TierName = tier
        self.seed = int(seed)
        self.horizon = int(horizon)
        self.lam = float(lam)
        self.window = int(window)
        self.lag_ticks = 0
        self.obs_dim = cfg.obs_dim
        self.act_dim = cfg.act_dim
        self.obs_alphabet_size = cfg.obs_alphabet_size
        self.act_alphabet_size = cfg.act_alphabet_size
        v_max = _HOMEO_MAX * _HOMEO_SCALE
        self.viability_spec = ViabilitySpec(
            bounds=((-1.0, 1.0), (-1.0, 1.0)),
            bound_type="interval",
            v_range=((-v_max, v_max), (-v_max, v_max)),
        )

        self._root = SeedStream(self.seed)
        if _laws is None:
            if shift_ticks_override is not None:
                shift_ticks = tuple(int(t) for t in shift_ticks_override)
            else:
                shift_rng = self._root.child("shifts").numpy_rng()
                shift_ticks = schedule_shifts(
                    shift_rng, horizon=self.horizon, lam=self.lam, window=self.window
                )
            if revert_after_shifts is not None:
                if revert_after_shifts < 1 or len(shift_ticks) != revert_after_shifts + 1:
                    raise ValueError(
                        f"Recurrent schedule expects {revert_after_shifts + 1} shift ticks, "
                        f"got {len(shift_ticks)}"
                    )
                base_regimes = tuple(
                    _build_regime(self._root.child("regime", idx), cfg)
                    for idx in range(revert_after_shifts + 1)
                )
                regime_indices = [0] + list(range(1, revert_after_shifts + 1)) + [0]
                regimes = tuple(base_regimes[idx] for idx in regime_indices)
            else:
                regimes = tuple(
                    _build_regime(self._root.child("regime", idx), cfg)
                    for idx in range(len(shift_ticks) + 1)
                )
            self._laws = _WorldLaws(
                tier=tier,
                cfg=cfg,
                regimes=regimes,
                shift_ticks=shift_ticks,
                external_shift_tick=None,
                external_shift_intensity=0.0,
                external_regimes=None,
            )
        else:
            self._laws = _laws

        self.shift_ticks = self._laws.shift_ticks
        self._shift_set: frozenset[int] = frozenset(self.shift_ticks)

        init_rng = self._root.child("init").numpy_rng()
        self._init_q = int(init_rng.integers(0, cfg.num_fst_states))
        self._init_bits = tuple(
            int(x) for x in init_rng.integers(0, 2, size=cfg.num_circuit_bits).tolist()
        )
        signs = [1 if int(s) == 1 else -1 for s in init_rng.integers(0, 2, size=2).tolist()]
        self._init_homeo = (signs[0] * _HOMEO_INIT_MAG, signs[1] * _HOMEO_INIT_MAG)

        self._tick = 0
        self._q = self._init_q
        self._circuit_bits = self._init_bits
        self._homeo = self._init_homeo

    def canonical_ast(self) -> CanonicalWorldAST:
        params: dict[str, Any] = {
            "seed": self.seed,
            "horizon": self.horizon,
            "lam": self.lam,
            "lag_ticks": self.lag_ticks,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "obs_alphabet_size": self.obs_alphabet_size,
            "act_alphabet_size": self.act_alphabet_size,
            "num_fst_states": self._laws.cfg.num_fst_states,
            "num_circuit_bits": self._laws.cfg.num_circuit_bits,
            "fan_in": self._laws.cfg.fan_in,
            "shift_ticks": list(self.shift_ticks),
            "regimes": [reg.to_ast_dict() for reg in self._laws.regimes],
        }
        if self._laws.external_shift_tick is not None:
            params["external_shift"] = {
                "shift_tick": self._laws.external_shift_tick,
                "intensity": self._laws.external_shift_intensity,
            }
        return CanonicalWorldAST(world_class="D", tier=self.tier, params=params)

    def _current_obs_and_viability(self) -> tuple[np.ndarray, np.ndarray]:
        reg = self._laws.regime_at(self._tick)
        obs = _emit_observation(self._laws.cfg, reg, self._q, self._circuit_bits)
        o_arr = np.array(obs, dtype=np.int64)
        v_arr = np.array(
            [self._homeo[0] * _HOMEO_SCALE, self._homeo[1] * _HOMEO_SCALE],
            dtype=np.float64,
        )
        return o_arr, v_arr

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        self._tick = 0
        self._q = self._init_q
        self._circuit_bits = self._init_bits
        self._homeo = self._init_homeo
        return self._current_obs_and_viability()

    def snapshot(self) -> _DiscreteSnapshot:
        return _DiscreteSnapshot(
            tick=self._tick,
            q=self._q,
            circuit_bits=self._circuit_bits,
            homeo=self._homeo,
        )

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        cfg = self._laws.cfg
        action = _parse_discrete_action(raw_action, cfg.act_alphabet_size)
        reg = self._laws.regime_at(self._tick)
        expected = _target_action(cfg, reg, self._q, self._circuit_bits)
        correct = action == expected

        q_next, b_next = _next_latent(cfg, reg, self._q, self._circuit_bits, action)
        new_homeo: list[int] = []
        for j, h_val in enumerate(self._homeo):
            if correct:
                if h_val > 0:
                    new_homeo.append(h_val - 1)
                elif h_val < 0:
                    new_homeo.append(h_val + 1)
                else:
                    new_homeo.append(0)
            else:
                if h_val > 0:
                    new_homeo.append(min(_HOMEO_MAX, h_val + 1))
                elif h_val < 0:
                    new_homeo.append(max(-_HOMEO_MAX, h_val - 1))
                else:
                    direction = 1 if ((self._q ^ action ^ j) & 1) == 0 else -1
                    new_homeo.append(direction)

        # Emit next observation using active pre-step regime (matching oracle one_step_log_loss)
        o_next = np.array(
            _apply_ext_obs_shift(
                _emit_observation(cfg, reg, q_next, b_next),
                self._laws,
                self._tick,
            ),
            dtype=np.int64,
        )
        self._tick += 1
        self._q = q_next
        self._circuit_bits = b_next
        self._homeo = (new_homeo[0], new_homeo[1])
        v_next = np.array(
            [self._homeo[0] * _HOMEO_SCALE, self._homeo[1] * _HOMEO_SCALE],
            dtype=np.float64,
        )
        info: dict[str, Any] = {
            "tick": self._tick,
            "correct_action": correct,
            "regime_index": bisect_right(self.shift_ticks, self._tick - 1),
            "shifted": bool(self._tick in self._shift_set),
        }
        return o_next, v_next, info

    def oracle(self) -> DiscreteAutomataOracle:
        return DiscreteAutomataOracle(self._laws)

    def clone_with_external_shift(
        self, shift_tick: int, intensity: float
    ) -> DiscreteAutomataWorld:
        if shift_tick < 0 or shift_tick >= self.horizon:
            raise ValueError(f"shift_tick {shift_tick} out of [0, {self.horizon})")
        if not math.isfinite(intensity) or intensity <= 0.0 or intensity > 1.0:
            raise ValueError(f"intensity must be in (0.0, 1.0], got {intensity}")

        shift_stream = self._root.child("external_shift", shift_tick)
        ext_regimes = tuple(
            _apply_external_shift(
                reg, self._laws.cfg, shift_stream.child("regime", idx), intensity
            )
            for idx, reg in enumerate(self._laws.regimes)
        )
        new_laws = _WorldLaws(
            tier=self._laws.tier,
            cfg=self._laws.cfg,
            regimes=self._laws.regimes,
            shift_ticks=self._laws.shift_ticks,
            external_shift_tick=int(shift_tick),
            external_shift_intensity=float(intensity),
            external_regimes=ext_regimes,
            seed=self.seed,
        )
        return DiscreteAutomataWorld(
            tier=self.tier,
            seed=self.seed,
            horizon=self.horizon,
            lam=self.lam,
            window=self.window,
            _laws=new_laws,
        )


class DiscreteAutomataFamily:
    """Factory for Class D (Discrete Causal Automata) world instances."""

    world_class: WorldClass = "D"
    tiers: tuple[TierName, ...] = ("low", "medium", "high")

    @classmethod
    def sample(
        cls,
        tier: TierName,
        seed: int,
        horizon: int = 400,
        lam: float = 0.0,
        window: int = 50,
        *,
        shift_ticks_override: tuple[int, ...] | None = None,
        revert_after_shifts: int | None = None,
    ) -> DiscreteAutomataWorld:
        """Sample a deterministic Class D world instance for the given tier and seed."""
        return DiscreteAutomataWorld(
            tier=tier,
            seed=seed,
            horizon=horizon,
            lam=lam,
            window=window,
            shift_ticks_override=shift_ticks_override,
            revert_after_shifts=revert_after_shifts,
        )

    @classmethod
    def generate(
        cls,
        tier: TierName,
        seed: int,
        horizon: int = 400,
        lam: float = 0.0,
        window: int = 50,
        *,
        shift_ticks_override: tuple[int, ...] | None = None,
        revert_after_shifts: int | None = None,
    ) -> DiscreteAutomataWorld:
        """Generate a deterministic Class D world instance (alias for sample)."""
        return cls.sample(
            tier=tier,
            seed=seed,
            horizon=horizon,
            lam=lam,
            window=window,
            shift_ticks_override=shift_ticks_override,
            revert_after_shifts=revert_after_shifts,
        )
