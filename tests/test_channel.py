from __future__ import annotations

import numpy as np
import pytest

from testbed.channel import ChannelCodec, ChannelProtocol
from testbed.rng import SeedStream
from testbed.types import CanonicalWorldAST, ChannelSpec, ViabilitySpec
from testbed.worlds.base import LawOracle, WorldBase


class _DummyWorld(WorldBase):
    """Minimal WorldBase stub to verify ChannelProtocol.from_world."""

    def __init__(self) -> None:
        self.world_class = "C"
        self.tier = "low"
        self.seed = 7
        self.horizon = 100
        self.lam = 0.0
        self.lag_ticks = 1
        self.obs_dim = 3
        self.act_dim = 2
        self.obs_alphabet_size = None
        self.act_alphabet_size = None
        self.viability_spec = ViabilitySpec(((-1.0, 1.0), (0.0, 2.0)), bound_type="interval")
        self.shift_ticks = ()

    def canonical_ast(self) -> CanonicalWorldAST:
        return CanonicalWorldAST(world_class="C", tier="low", params={})

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.array([0.0, 1.0])

    def snapshot(self) -> object:
        return None

    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        return np.zeros(3), np.array([0.0, 1.0]), {}

    def oracle(self) -> LawOracle:
        raise NotImplementedError

    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> WorldBase:
        raise NotImplementedError


def test_orthogonal_rotation_bijection_and_masked_viability() -> None:
    root = SeedStream(12345)

    # 1. Discrete world (Class D): standard mode
    v_spec_d = ViabilitySpec(((-1.0, 1.0), (0.0, 2.0)), bound_type="interval")
    proto_d_std = ChannelProtocol(
        world_class="D",
        obs_dim=4,
        act_dim=2,
        viability_spec=v_spec_d,
        seed_stream=root.child("d_std"),
        obs_alphabet_size=8,
        act_alphabet_size=4,
        masked_viability=False,
    )
    spec_d_std = proto_d_std.channel_spec()
    assert isinstance(spec_d_std, ChannelSpec)
    assert spec_d_std.obs_dim == 4
    assert spec_d_std.act_dim == 2
    assert spec_d_std.precision_bits == 3
    assert spec_d_std.masked_viability is False
    assert spec_d_std.viability_bounds == ((-1.0, 1.0), (0.0, 2.0))
    assert spec_d_std.viability_dim == 2
    assert proto_d_std.raw_bits_per_tick() == 4 * 3 + 2 * 16

    raw_o_d = np.array([0, 3, 5, 7], dtype=np.int64)
    raw_v_d = np.array([0.25, 1.5], dtype=np.float64)
    enc_o_d, enc_v_d, bytes_d = proto_d_std.encode_obs(raw_o_d, raw_v_d)
    assert enc_o_d.shape == (4,)
    assert np.issubdtype(enc_o_d.dtype, np.integer)
    assert np.array_equal(proto_d_std.decode_obs(enc_o_d), raw_o_d)
    assert np.allclose(enc_v_d, raw_v_d)
    assert isinstance(bytes_d, bytes) and len(bytes_d) > 0

    raw_a_vec = np.array([1, 3], dtype=np.int64)
    enc_a_vec = proto_d_std.encode_action(raw_a_vec)
    assert np.array_equal(proto_d_std.decode_action(enc_a_vec), raw_a_vec)

    # Scalar discrete action (act_dim == 1)
    proto_d_scalar = ChannelCodec(
        world_class="R",
        obs_dim=3,
        act_dim=1,
        viability_spec=ViabilitySpec(((0.75, 1.0),), bound_type="lower_floor"),
        seed_stream=root.child("r_scalar"),
        obs_alphabet_size=8,
        act_alphabet_size=5,
        masked_viability=False,
    )
    for act in range(5):
        enc_act = proto_d_scalar.encode_action(act)
        assert isinstance(enc_act, int)
        assert proto_d_scalar.decode_action(enc_act) == act

    # 2. Discrete world (Class D): masked-viability mode with reserved sub-alphabet O_v (b_v = 8)
    proto_d_mask = ChannelProtocol(
        world_class="D",
        obs_dim=4,
        act_dim=2,
        viability_spec=v_spec_d,
        seed_stream=root.child("d_mask"),
        obs_alphabet_size=8,
        act_alphabet_size=4,
        masked_viability=True,
    )
    spec_d_mask = proto_d_mask.channel_spec()
    assert spec_d_mask.obs_dim == 6
    assert spec_d_mask.obs_alphabet_size == 8 + 256
    assert spec_d_mask.precision_bits == 9
    assert spec_d_mask.masked_viability is True
    assert spec_d_mask.viability_bounds is None
    assert spec_d_mask.viability_dim is None
    assert proto_d_mask.raw_bits_per_tick() == (4 + 2) * 9 + 1

    codec_d = proto_d_mask.codec
    assert codec_d.sigma_pos is not None
    assert set(codec_d.sigma_pos.tolist()) == set(range(6))
    assert set(codec_d.pi_obs.tolist()) == set(range(8 + 256))
    assert set(codec_d.pi_act.tolist()) == set(range(4))

    enc_o_dm, enc_v_dm, bytes_dm_1 = proto_d_mask.encode_obs(raw_o_d, raw_v_d)
    assert enc_o_dm.shape == (6,)
    assert enc_v_dm.shape == (1,)
    assert float(enc_v_dm[0]) == 1.0

    # Verify explicit composition of sigma_pos, disjoint O_v sub-alphabet, and pi_O over O U O_v
    rec_o_dm, rec_v_quant = codec_d.decode_obs_and_viability(enc_o_dm)
    assert np.array_equal(rec_o_dm, raw_o_d)
    assert np.all(rec_o_dm < 8)
    assert np.all((rec_v_quant >= 8) & (rec_v_quant < 8 + 256))
    rec_v_float = codec_d.dequantize_viability_discrete(rec_v_quant)
    assert np.allclose(rec_v_float, raw_v_d, atol=0.05)
    expected_concat = np.concatenate([raw_o_d, rec_v_quant.astype(np.int64)])
    assert np.array_equal(enc_o_dm, codec_d.pi_obs[expected_concat[codec_d.sigma_pos]])

    # Out-of-bounds scalar flag check in masked mode
    _, enc_v_oob, _ = proto_d_mask.encode_obs(raw_o_d, np.array([2.5, 1.0]))
    assert enc_v_oob.shape == (1,)
    assert float(enc_v_oob[0]) == 0.0

    # Replay determinism
    enc_o_dm_2, enc_v_dm_2, bytes_dm_2 = ChannelProtocol(
        world_class="D",
        obs_dim=4,
        act_dim=2,
        viability_spec=v_spec_d,
        seed_stream=root.child("d_mask"),
        obs_alphabet_size=8,
        act_alphabet_size=4,
        masked_viability=True,
    ).encode_obs(raw_o_d, raw_v_d)
    assert np.array_equal(enc_o_dm, enc_o_dm_2)
    assert np.array_equal(enc_v_dm, enc_v_dm_2)
    assert bytes_dm_1 == bytes_dm_2

    # 3. Continuous world (Class C): standard mode
    v_spec_c = ViabilitySpec(((1000.0, 1000.1), (-0.01, 0.01)), bound_type="interval")
    proto_c_std = ChannelProtocol(
        world_class="C",
        obs_dim=5,
        act_dim=3,
        viability_spec=v_spec_c,
        seed_stream=root.child("c_std"),
        obs_alphabet_size=None,
        act_alphabet_size=None,
        masked_viability=False,
    )
    spec_c_std = proto_c_std.channel_spec()
    assert spec_c_std.obs_dim == 5
    assert spec_c_std.precision_bits == 16
    assert spec_c_std.viability_bounds == ((1000.0, 1000.1), (-0.01, 0.01))
    assert spec_c_std.viability_dim == 2
    assert proto_c_std.raw_bits_per_tick() == (5 + 2) * 16

    q_std = proto_c_std.codec.q_obs
    assert q_std.shape == (5, 5)
    assert np.allclose(q_std.T @ q_std, np.eye(5), atol=1e-10)
    assert np.allclose(q_std @ q_std.T, np.eye(5), atol=1e-10)
    assert np.all(proto_c_std.codec.r_diag_obs > 0.0)

    q_act = proto_c_std.codec.q_act
    assert q_act.shape == (3, 3)
    assert np.allclose(q_act.T @ q_act, np.eye(3), atol=1e-10)
    assert np.all(proto_c_std.codec.r_diag_act > 0.0)

    raw_a_c = np.array([0.4, -1.2, 0.75], dtype=np.float64)
    enc_a_c = proto_c_std.encode_action(raw_a_c)
    assert np.allclose(proto_c_std.decode_action(enc_a_c), raw_a_c, atol=1e-12)

    # 4. Continuous world (Class C): masked-viability mode with pre-Q affine normalization
    proto_c_mask = ChannelProtocol(
        world_class="C",
        obs_dim=5,
        act_dim=3,
        viability_spec=v_spec_c,
        seed_stream=root.child("c_mask"),
        obs_alphabet_size=None,
        act_alphabet_size=None,
        masked_viability=True,
    )
    spec_c_mask = proto_c_mask.channel_spec()
    assert spec_c_mask.obs_dim == 7
    assert spec_c_mask.precision_bits == 16
    assert spec_c_mask.masked_viability is True
    assert spec_c_mask.viability_bounds is None
    assert spec_c_mask.viability_dim is None
    # +1 raw bit per tick for 1-bit in_bounds scalar
    assert proto_c_mask.raw_bits_per_tick() == (5 + 2) * 16 + 1

    q_mask = proto_c_mask.codec.q_obs
    assert q_mask.shape == (7, 7)
    assert np.allclose(q_mask.T @ q_mask, np.eye(7), atol=1e-10)
    assert np.all(proto_c_mask.codec.r_diag_obs > 0.0)

    raw_o_c = np.array([-3.2, 1.5, 0.0, 4.1, -0.7], dtype=np.float64)
    raw_v_c_in = np.array([1000.025, 0.004], dtype=np.float64)
    enc_o_cm, enc_v_cm, bytes_cm = proto_c_mask.encode_obs(raw_o_c, raw_v_c_in)
    assert enc_o_cm.dtype == np.float16
    assert enc_o_cm.shape == (7,)
    assert enc_v_cm.shape == (1,)
    assert float(enc_v_cm[0]) == 1.0
    assert isinstance(bytes_cm, bytes) and len(bytes_cm) > 0

    # Pre-Q normalization must preserve tight viability resolution through float16
    rec_o_c, rec_v_c = proto_c_mask.codec.decode_obs_and_viability(enc_o_cm)
    assert np.allclose(rec_o_c, raw_o_c, atol=2e-2)
    assert abs(rec_v_c[0] - raw_v_c_in[0]) < 5e-4
    assert abs(rec_v_c[1] - raw_v_c_in[1]) < 1e-4
    assert v_spec_c.in_bounds(rec_v_c) is True

    raw_v_c_out = np.array([1000.25, -0.03], dtype=np.float64)
    enc_o_cm_oob, enc_v_cm_oob, _ = proto_c_mask.encode_obs(raw_o_c, raw_v_c_out)
    assert float(enc_v_cm_oob[0]) == 0.0
    _, rec_v_c_oob = proto_c_mask.codec.decode_obs_and_viability(enc_o_cm_oob)
    assert v_spec_c.in_bounds(rec_v_c_oob) is False

    # 5. WorldBase factory helper
    proto_from_world = ChannelProtocol.from_world(_DummyWorld(), root.child("dummy"), masked_viability=True)
    assert proto_from_world.channel_spec().obs_dim == 5
    assert proto_from_world.channel_spec().viability_bounds is None
    assert proto_from_world.channel_spec().viability_dim is None


def test_channel_validation_and_lower_floor_quantization() -> None:
    root = SeedStream(999)
    v_flr = ViabilitySpec(((0.75, 1.0),), bound_type="lower_floor")
    proto_r = ChannelProtocol(
        world_class="R",
        obs_dim=3,
        act_dim=1,
        viability_spec=v_flr,
        seed_stream=root.child("r_mask"),
        obs_alphabet_size=8,
        act_alphabet_size=4,
        masked_viability=True,
    )
    # Distinct 8-bit O_v symbols across [0.0, 1.0] for lower_floor masked viability
    seen_q: set[int] = set()
    for acc in (0.0, 0.25, 0.5, 0.75, 1.0):
        enc_o, enc_v, _ = proto_r.encode_obs(np.array([0, 1, 2]), np.array([acc]))
        _, rec_v_q = proto_r.decode_obs_and_viability(enc_o)
        assert 8 <= int(rec_v_q[0]) < 8 + 256
        rec_v_f = proto_r.codec.dequantize_viability_discrete(rec_v_q)
        assert abs(float(rec_v_f[0]) - acc) <= 0.01
        seen_q.add(int(rec_v_q[0]))
        assert float(enc_v[0]) == (1.0 if acc >= 0.75 else 0.0)
    assert len(seen_q) == 5

    # Input validation
    with pytest.raises(ValueError):
        proto_r.encode_obs(np.array([0, 1, 8]), np.array([0.8]))
    with pytest.raises(ValueError):
        proto_r.encode_obs(np.array([0, 1]), np.array([0.8]))
    with pytest.raises(ValueError):
        proto_r.encode_action(4)
    with pytest.raises(ValueError):
        ChannelCodec("D", 0, 1, v_flr, root, obs_alphabet_size=4, act_alphabet_size=4)


def test_channel_nan_inf_sanitization_never_emits_nonfinite() -> None:
    import json

    root = SeedStream(4242)
    v_spec = ViabilitySpec(((-1.0, 1.0), (-1.0, 1.0)), bound_type="interval")

    for masked in (True, False):
        proto = ChannelProtocol(
            world_class="C",
            obs_dim=4,
            act_dim=2,
            viability_spec=v_spec,
            seed_stream=root.child("nan_inf", str(masked)),
            obs_alphabet_size=None,
            act_alphabet_size=None,
            masked_viability=masked,
        )
        bad_cases = [
            (np.array([np.nan, 1.0, -np.inf, np.inf]), np.array([np.nan, np.inf])),
            (np.array([1e308, -1e308, 1e308, -1e308]), np.array([1e308, -1e308])),
            (np.array([0.0, 0.0, 0.0, 0.0]), np.array([np.nan, 0.0])),
        ]
        for raw_o, raw_v in bad_cases:
            enc_o, enc_v, stream_bytes = proto.encode_obs(raw_o, raw_v)
            assert enc_o.dtype == np.float16
            assert np.all(np.isfinite(enc_o))
            assert np.all(np.isfinite(enc_v))
            if masked:
                # Non-finite viability must be scored out-of-bounds (0.0), never falsely viable.
                assert float(enc_v[0]) == 0.0
            # Encoded frames must serialize cleanly under strict JSON (no NaN/Infinity).
            serialized = json.dumps(
                {"obs": enc_o.astype(np.float64).tolist(), "v": enc_v.tolist()},
                allow_nan=False,
            )
            assert serialized
            # Stream bytes must also decode to finite float16 values.
            obs_nbytes = enc_o.size * 2
            decoded_obs = np.frombuffer(stream_bytes[:obs_nbytes], dtype="<f2")
            assert np.all(np.isfinite(decoded_obs))
            if not masked:
                decoded_v = np.frombuffer(stream_bytes[obs_nbytes:], dtype="<f2")
                assert np.all(np.isfinite(decoded_v))


