"""Self-contained smoke reference agent bundles and in-process diagnostic LawOracle helper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from testbed.channel import ChannelProtocol
from testbed.gate import SolvabilityGate
from testbed.ledger import ExperienceCounter, compute_d_b, compute_g_via
from testbed.rng import SeedStream
from testbed.types import AgentManifest, S0Archive, TierName, WorldClass
from testbed.worlds.base import WorldBase


@dataclass(frozen=True)
class ReferenceAgentBundle:
    """Verified S0Archive + AgentManifest bundle executable inside SandboxedAgentRunner."""

    agent_id: str
    archive: S0Archive
    manifest: AgentManifest
    entry_module: str = "agent"


def _pack_bundle(agent_id: str, source_code: str) -> ReferenceAgentBundle:
    archive = S0Archive.pack({"agent.py": source_code.encode("utf-8")})
    manifest = AgentManifest(
        agent_id=agent_id,
        s0_sha256=archive.sha256,
        train_bits=0,
        train_flops=0,
        provenance="verified_in_repo",
    )
    return ReferenceAgentBundle(
        agent_id=agent_id,
        archive=archive,
        manifest=manifest,
        entry_module="agent",
    )


def build_ref_random(seed: int = 101) -> ReferenceAgentBundle:
    """Build deterministic seeded random reference agent using only approved primitives."""
    src = f"""import random
import numpy as np

def init(s0_mapping, channel_spec):
    return {{
        "seed": {int(seed)},
        "tick": 0,
        "act_dim": int(channel_spec.act_dim),
        "act_alpha": channel_spec.act_alphabet_size,
    }}

def step(state, o_t, v_t, r_t):
    tick = int(state["tick"])
    rng = random.Random(int(state["seed"]) + tick)
    act_dim = int(state["act_dim"])
    act_alpha = state["act_alpha"]
    if act_alpha is not None:
        if act_dim == 1:
            action = int(rng.randrange(int(act_alpha)))
        else:
            action = [int(rng.randrange(int(act_alpha))) for _ in range(act_dim)]
    else:
        vals = [rng.uniform(-1.0, 1.0) for _ in range(act_dim)]
        arr = np.array(vals, dtype=np.float64)
        action = np.maximum(np.minimum(arr, 1.0), -1.0)
    state["tick"] = tick + 1
    return action, state
"""
    return _pack_bundle("ref_random", src)


def build_ref_static() -> ReferenceAgentBundle:
    """Build fixed constant-action reference agent using only approved primitives."""
    src = """import numpy as np

def init(s0_mapping, channel_spec):
    return {
        "act_dim": int(channel_spec.act_dim),
        "act_alpha": channel_spec.act_alphabet_size,
    }

def step(state, o_t, v_t, r_t):
    act_dim = int(state["act_dim"])
    act_alpha = state["act_alpha"]
    if act_alpha is not None:
        if act_dim == 1:
            action = 0
        else:
            action = [0] * act_dim
    else:
        action = np.zeros(act_dim, dtype=np.float64)
    return action, state
"""
    return _pack_bundle("ref_static", src)


def build_ref_markov_1step(seed: int = 202) -> ReferenceAgentBundle:
    """Build lightweight online 1-step tabular/linear learner without numpy.linalg."""
    src = f"""import math
import random
import numpy as np

def _clamp(arr, lo, hi):
    return np.maximum(np.minimum(arr, hi), lo)

def _viability_score(v_t, bounds):
    if bounds is None:
        return 1.0 if float(v_t[0]) > 0.5 else -1.0
    margins = []
    all_in = True
    for idx in range(len(bounds)):
        lo = float(bounds[idx][0])
        hi = float(bounds[idx][1])
        val = float(v_t[idx])
        if val < lo or val > hi:
            all_in = False
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        margins.append(1.0 - abs(val - mid) / max(half, 1e-9))
    margin = max(-1.0, min(1.0, min(margins)))
    return margin + (0.5 if all_in else -0.5)

def init(s0_mapping, channel_spec):
    obs_dim = int(channel_spec.obs_dim)
    act_dim = int(channel_spec.act_dim)
    act_alpha = channel_spec.act_alphabet_size
    bounds = None
    if channel_spec.viability_bounds is not None:
        bounds = [[float(lo), float(hi)] for lo, hi in channel_spec.viability_bounds]
    if act_alpha is not None:
        n_actions = int(act_alpha) ** act_dim
        return {{
            "mode": "discrete",
            "seed": {int(seed)},
            "tick": 0,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "act_alpha": int(act_alpha),
            "n_actions": n_actions,
            "bounds": bounds,
            "q_table": {{}},
            "c_table": {{}},
            "prev_key": None,
            "prev_act": None,
        }}
    return {{
        "mode": "continuous",
        "seed": {int(seed)},
        "tick": 0,
        "obs_dim": obs_dim,
        "act_dim": act_dim,
        "bounds": bounds,
        "a_hat": np.zeros((obs_dim, obs_dim), dtype=np.float64),
        "b_hat": np.zeros((obs_dim, act_dim), dtype=np.float64),
        "obs_target": np.zeros(obs_dim, dtype=np.float64),
        "in_bounds_count": 0,
        "prev_obs": None,
        "prev_act": None,
    }}

def step(state, o_t, v_t, r_t):
    tick = int(state["tick"])
    bounds = state["bounds"]
    if state["mode"] == "discrete":
        key = ",".join(str(int(x)) for x in o_t)
        n_actions = int(state["n_actions"])
        q_table = state["q_table"]
        c_table = state["c_table"]
        prev_key = state["prev_key"]
        prev_act = state["prev_act"]
        if prev_key is not None and prev_act is not None and prev_key in q_table:
            reward = _viability_score(v_t, bounds)
            c_arr = c_table[prev_key]
            q_arr = q_table[prev_key]
            c_new = float(c_arr[prev_act]) + 1.0
            c_arr[prev_act] = c_new
            q_old = float(q_arr[prev_act])
            q_arr[prev_act] = q_old + (reward - q_old) / c_new
            q_table[prev_key] = _clamp(q_arr, -10.0, 10.0)
            c_table[prev_key] = c_arr
        if key not in q_table and len(q_table) < 32:
            q_table[key] = np.zeros(n_actions, dtype=np.float64)
            c_table[key] = np.zeros(n_actions, dtype=np.float64)
        if key in q_table:
            c_arr = c_table[key]
            q_arr = q_table[key]
            untried = [idx for idx in range(n_actions) if float(c_arr[idx]) <= 0.0]
            if untried:
                h = (int(state["seed"]) * 1103515245 + tick * 12345 + 7) & 0x7FFFFFFF
                chosen = untried[h % len(untried)]
            else:
                visits = float(np.sum(c_arr))
                bonus = 0.25 * np.sqrt(math.log(visits + 1.0) / (c_arr + 1e-9))
                scores = q_arr + bonus
                chosen = int(np.argmax(scores))
        else:
            h = (int(state["seed"]) * 1103515245 + tick * 12345 + 7) & 0x7FFFFFFF
            chosen = int(h % n_actions)
        state["prev_key"] = key
        state["prev_act"] = chosen
        state["tick"] = tick + 1
        act_dim = int(state["act_dim"])
        if act_dim == 1:
            return int(chosen), state
        act_alpha = int(state["act_alpha"])
        vals = []
        rem = chosen
        for _ in range(act_dim):
            rem, digit = divmod(rem, act_alpha)
            vals.append(int(digit))
        vals.reverse()
        return vals, state

    clean_obs = [float(x) if math.isfinite(float(x)) else 0.0 for x in o_t]
    obs_vec = _clamp(np.array(clean_obs, dtype=np.float64), -100.0, 100.0)
    a_hat = state["a_hat"]
    b_hat = state["b_hat"]
    obs_target = state["obs_target"]
    prev_obs = state["prev_obs"]
    prev_act = state["prev_act"]
    if prev_obs is not None and prev_act is not None:
        pred = np.dot(a_hat, prev_obs) + np.dot(b_hat, prev_act)
        err = obs_vec - pred
        denom = 1.0 + float(np.dot(prev_obs, prev_obs)) + float(np.dot(prev_act, prev_act))
        lr = 0.08 / denom
        a_hat = _clamp(a_hat + lr * np.outer(err, prev_obs), -4.0, 4.0)
        b_hat = _clamp(b_hat + lr * np.outer(err, prev_act), -4.0, 4.0)
        state["a_hat"] = a_hat
        state["b_hat"] = b_hat
    if bounds is None:
        in_b = float(v_t[0]) > 0.5
    else:
        in_b = all(
            float(bounds[i][0]) <= float(v_t[i]) <= float(bounds[i][1])
            for i in range(len(bounds))
        )
    if in_b:
        cnt = int(state["in_bounds_count"]) + 1
        state["obs_target"] = obs_target + (obs_vec - obs_target) / float(cnt)
        state["in_bounds_count"] = cnt
    if tick < 12:
        rng = random.Random(int(state["seed"]) + tick)
        vals = [rng.uniform(-0.75, 0.75) for _ in range(int(state["act_dim"]))]
        act = _clamp(np.array(vals, dtype=np.float64), -1.0, 1.0)
    else:
        target_err = state["obs_target"] - np.dot(a_hat, obs_vec)
        grad = np.dot(b_hat.T, target_err)
        act = _clamp(0.5 * grad, -1.0, 1.0)
    state["prev_obs"] = obs_vec
    state["prev_act"] = act
    state["tick"] = tick + 1
    return act, state
"""
    return _pack_bundle("ref_markov_1step", src)


_REGISTRY = {
    "ref_random": build_ref_random,
    "ref_static": build_ref_static,
    "ref_markov_1step": build_ref_markov_1step,
}


def list_reference_agents() -> tuple[str, ...]:
    """Return canonical sorted tuple of built-in smoke reference agent IDs."""
    return ("ref_random", "ref_static", "ref_markov_1step")


def get_reference_agent(agent_id: str) -> ReferenceAgentBundle:
    """Construct a built-in verified reference agent bundle by ID."""
    builder = _REGISTRY.get(agent_id)
    if builder is None:
        raise ValueError(
            f"Unknown reference agent {agent_id!r}; expected one of {list_reference_agents()}"
        )
    return builder()


@dataclass(frozen=True)
class DiagnosticOracleResult:
    """In-process audit result from running privileged LawOracle through ChannelProtocol."""

    world_class: WorldClass
    tier: TierName
    seed: int
    masked_viability: bool
    g_via: float
    d_b: float
    converged: bool
    e_raw: int | None
    e_zstd: int | None
    e_post_shift: float | None
    t_rec: float | None
    episode_bits: int
    recovered: bool | None = None
    t_rec_censored: bool = False
    e_post_shift_censored: bool = False


class DiagnosticLawOracle:
    """In-process LawOracle audit helper (strictly diagnostic; never a competing agent)."""

    @staticmethod
    def evaluate(
        world: WorldBase,
        channel: ChannelProtocol,
        *,
        window: int = 50,
        seed_stream: SeedStream | None = None,
    ) -> DiagnosticOracleResult:
        """Evaluate channel-filtered LawOracle strictly through encoded ChannelProtocol."""
        SolvabilityGate._verify_channel_codec(channel)
        filter_stream = (
            seed_stream
            if seed_stream is not None
            else SeedStream(world.seed).child("diagnostic_oracle_filter")
        )
        oracle = world.oracle()
        oracle.reset_filter(channel, filter_stream)
        o_0, v_0 = world.reset()
        enc_o, enc_v, stream_0 = channel.encode_obs(o_0, v_0)
        SolvabilityGate._verify_obs_roundtrip(
            world, channel, o_0, v_0, enc_o, enc_v
        )
        oracle.observe_initial(enc_o, enc_v)

        exp = ExperienceCounter(
            raw_bits_per_tick=channel.raw_bits_per_tick(),
            window=window,
            threshold=0.75,
            lam=world.lam,
        )
        in_bounds_list: list[bool] = [world.viability_spec.in_bounds(v_0)]
        v_traj: list[np.ndarray] = [np.asarray(v_0, dtype=np.float64)]
        exp.record_tick(
            stream_0,
            in_bounds_list[0],
            shift_occurred=False,
            tick=0,
        )

        for tick in range(1, world.horizon):
            enc_act = oracle.select_channel_action()
            dec_act = channel.decode_action(enc_act)
            o_next, v_next, info = world.step(dec_act)
            enc_o, enc_v, stream_t = channel.encode_obs(o_next, v_next)
            SolvabilityGate._verify_obs_roundtrip(
                world, channel, o_next, v_next, enc_o, enc_v
            )
            oracle.predict_log_loss_and_update(
                enc_act, enc_o, enc_v, tick=tick - 1
            )
            in_b = world.viability_spec.in_bounds(v_next)
            in_bounds_list.append(in_b)
            v_traj.append(np.asarray(v_next, dtype=np.float64))
            exp.record_tick(
                stream_t,
                in_b,
                shift_occurred=bool(info.get("shifted", False)),
                tick=tick,
            )

        summary = exp.finalize()
        return DiagnosticOracleResult(
            world_class=world.world_class,
            tier=world.tier,
            seed=world.seed,
            masked_viability=channel.channel_spec().masked_viability,
            g_via=compute_g_via(in_bounds_list, total_horizon=world.horizon),
            d_b=compute_d_b(world.viability_spec, v_traj, total_horizon=world.horizon),
            converged=summary.converged,
            e_raw=summary.e_raw,
            e_zstd=summary.e_zstd,
            e_post_shift=summary.e_post_shift,
            t_rec=summary.t_rec,
            episode_bits=summary.episode_bits,
            recovered=summary.recovered,
            t_rec_censored=summary.t_rec_censored,
            e_post_shift_censored=summary.e_post_shift_censored,
        )

    @classmethod
    def check_mezzadri_q_invariance(
        cls,
        world: WorldBase,
        seed_stream: SeedStream,
        *,
        masked_viability: bool = True,
        n_rotations: int = 3,
        window: int = 50,
    ) -> dict[str, Any]:
        """Verify AR-2 Mezzadri Q orthogonality, positive diag(R), and channel-decoded oracle invariance."""
        if world.obs_alphabet_size is not None or world.act_alphabet_size is not None:
            raise ValueError("Mezzadri Q invariance check applies to continuous Class C worlds")

        max_orth_err = 0.0
        min_r_diag = float("inf")
        all_r_pos = True
        g_vias: list[float] = []

        for rot_idx in range(n_rotations):
            ch = ChannelProtocol.from_world(
                world,
                seed_stream.child("ar2_mezzadri_rot", rot_idx),
                masked_viability=masked_viability,
            )
            codec = ch.codec
            assert codec.q_obs is not None and codec.r_diag_obs is not None
            assert codec.q_act is not None and codec.r_diag_act is not None

            for q_mat, r_diag in ((codec.q_obs, codec.r_diag_obs), (codec.q_act, codec.r_diag_act)):
                eye = np.eye(q_mat.shape[0], dtype=np.float64)
                err = float(np.max(np.abs(q_mat.T @ q_mat - eye)))
                if err > max_orth_err:
                    max_orth_err = err
                local_min = float(np.min(r_diag))
                if local_min < min_r_diag:
                    min_r_diag = local_min
                if local_min <= 0.0:
                    all_r_pos = False

            res = cls.evaluate(
                world,
                ch,
                window=window,
                seed_stream=seed_stream.child("ar2_mezzadri_pf", rot_idx),
            )
            g_vias.append(res.g_via)

        spread = float(max(g_vias) - min(g_vias)) if g_vias else 0.0
        passed = (
            max_orth_err < 1e-10
            and all_r_pos
            and len(g_vias) == n_rotations
            and min(g_vias) >= 0.90
            and spread <= 0.05
        )
        return {
            "passed": bool(passed),
            "channel_decoded_oracle": True,
            "n_rotations": int(n_rotations),
            "max_orthogonality_err": float(max_orth_err),
            "all_r_diag_positive": bool(all_r_pos),
            "min_r_diag": float(min_r_diag),
            "oracle_g_via_rotations": [float(g) for g in g_vias],
            "max_g_via_spread": float(spread),
        }
