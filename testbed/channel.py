"""Unlabelled channel protocol, Mezzadri Haar rotations, bijections, and AR-3 viability masking."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import numpy as np

from testbed.rng import SeedStream
from testbed.types import ChannelSpec, ViabilitySpec, WorldClass

if TYPE_CHECKING:
    from testbed.worlds.base import WorldBase


def mezzadri_haar_orthogonal(dim: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample a Haar-uniform orthogonal matrix Q in O(dim) via Mezzadri sign normalization.

    Normalizes columns of Q by sign(diag(R)) with zero signs mapped to +1 so Q
    is uniquely determined by Z ~ N(0, I) and satisfies Q.T @ Q == I.
    """
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q_norm = np.ascontiguousarray(q * signs, dtype=np.float64)
    r_diag = np.ascontiguousarray(diag * signs, dtype=np.float64)
    return q_norm, r_diag


def _discrete_to_bytes(arr: np.ndarray, alphabet_size: int) -> bytes:
    if alphabet_size <= 256:
        return arr.astype("<u1", copy=False).tobytes()
    if alphabet_size <= 65536:
        return arr.astype("<u2", copy=False).tobytes()
    return arr.astype("<u4", copy=False).tobytes()


def _validate_discrete_array(
    values: np.ndarray | Sequence[float | int],
    expected_dim: int,
    alphabet_size: int,
    name: str,
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (expected_dim,):
        raise ValueError(f"{name} must have shape ({expected_dim},), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        if np.any(arr != np.floor(arr)):
            raise ValueError(f"{name} must contain integer symbols")
    int_arr = arr.astype(np.int64, copy=False)
    if np.any((int_arr < 0) | (int_arr >= alphabet_size)):
        raise ValueError(f"{name} symbols must lie in [0, {alphabet_size - 1}]")
    return int_arr


VIABILITY_QUANT_BITS = 8
VIABILITY_QUANT_LEVELS = 1 << VIABILITY_QUANT_BITS


class ChannelCodec:
    """Deterministic bijection, orthogonal rotation, affine scaling, and AR-3 masking codec."""

    def __init__(
        self,
        world_class: WorldClass,
        obs_dim: int,
        act_dim: int,
        viability_spec: ViabilitySpec,
        seed_stream: SeedStream,
        obs_alphabet_size: int | None = None,
        act_alphabet_size: int | None = None,
        masked_viability: bool = True,
        precision_bits: int | None = None,
        obs_affine_bounds: tuple[tuple[float, float], ...] | None = None,
        viability_quant_bits: int = VIABILITY_QUANT_BITS,
    ) -> None:
        if obs_dim < 1:
            raise ValueError(f"obs_dim must be >= 1, got {obs_dim}")
        if act_dim < 1:
            raise ValueError(f"act_dim must be >= 1, got {act_dim}")
        if obs_alphabet_size is not None and obs_alphabet_size < 2:
            raise ValueError(f"obs_alphabet_size must be >= 2, got {obs_alphabet_size}")
        if act_alphabet_size is not None and act_alphabet_size < 2:
            raise ValueError(f"act_alphabet_size must be >= 2, got {act_alphabet_size}")
        if viability_quant_bits < 1:
            raise ValueError(f"viability_quant_bits must be >= 1, got {viability_quant_bits}")
        if obs_affine_bounds is not None:
            if len(obs_affine_bounds) != obs_dim:
                raise ValueError(
                    f"obs_affine_bounds length {len(obs_affine_bounds)} != obs_dim {obs_dim}"
                )
            for idx, (low, high) in enumerate(obs_affine_bounds):
                if not (high > low):
                    raise ValueError(f"obs_affine_bounds[{idx}] requires high > low")

        self.world_class = world_class
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.viability_spec = viability_spec
        self.seed_stream = seed_stream
        self.obs_alphabet_size = obs_alphabet_size
        self.act_alphabet_size = act_alphabet_size
        self.masked_viability = masked_viability
        self.viability_quant_bits = int(viability_quant_bits)
        self.viability_quant_levels = 1 << self.viability_quant_bits
        self.effective_obs_dim = obs_dim + viability_spec.dim if masked_viability else obs_dim

        # Reserved disjoint sub-alphabet O_v for discrete masked-viability mode (42955dc spec Sec. 2)
        if obs_alphabet_size is not None and masked_viability:
            self.viability_alphabet_offset: int | None = obs_alphabet_size
            self.effective_obs_alphabet_size: int | None = (
                obs_alphabet_size + self.viability_quant_levels
            )
        else:
            self.viability_alphabet_offset = None
            self.effective_obs_alphabet_size = obs_alphabet_size

        if precision_bits is not None:
            if precision_bits < 1:
                raise ValueError(f"precision_bits must be >= 1, got {precision_bits}")
            self.precision_bits = precision_bits
        elif self.effective_obs_alphabet_size is None:
            self.precision_bits = 16
        else:
            self.precision_bits = max(1, math.ceil(math.log2(self.effective_obs_alphabet_size)))

        # Observation transforms
        self.pi_obs: np.ndarray | None = None
        self.pi_obs_inv: np.ndarray | None = None
        self.sigma_pos: np.ndarray | None = None
        self.sigma_pos_inv: np.ndarray | None = None
        self.q_obs: np.ndarray | None = None
        self.r_diag_obs: np.ndarray | None = None
        self.pre_obs_offset: np.ndarray | None = None
        self.pre_obs_scale: np.ndarray | None = None
        self.post_obs_offset: np.ndarray | None = None
        self.post_obs_scale: np.ndarray | None = None

        if self.effective_obs_alphabet_size is not None:
            obs_rng = seed_stream.child("channel", "obs_bijection").numpy_rng()
            self.pi_obs = obs_rng.permutation(self.effective_obs_alphabet_size).astype(np.int64)
            self.pi_obs_inv = np.argsort(self.pi_obs).astype(np.int64)
            if masked_viability:
                pos_rng = seed_stream.child("channel", "pos_perm").numpy_rng()
                self.sigma_pos = pos_rng.permutation(self.effective_obs_dim).astype(np.int64)
                self.sigma_pos_inv = np.argsort(self.sigma_pos).astype(np.int64)
        else:
            if obs_affine_bounds is not None:
                o_offsets = [0.5 * (low + high) for low, high in obs_affine_bounds]
                o_scales = [0.5 * (high - low) for low, high in obs_affine_bounds]
            else:
                o_offsets = [0.0] * obs_dim
                o_scales = [1.0] * obs_dim

            if masked_viability:
                v_offsets = [0.5 * (low + high) for low, high in viability_spec.bounds]
                v_scales = [0.5 * (high - low) for low, high in viability_spec.bounds]
                self.pre_obs_offset = np.array(o_offsets + v_offsets, dtype=np.float64)
                self.pre_obs_scale = np.array(o_scales + v_scales, dtype=np.float64)
            else:
                self.pre_obs_offset = np.array(o_offsets, dtype=np.float64)
                self.pre_obs_scale = np.array(o_scales, dtype=np.float64)

            rot_rng = seed_stream.child("channel", "obs_rotation").numpy_rng()
            self.q_obs, self.r_diag_obs = mezzadri_haar_orthogonal(self.effective_obs_dim, rot_rng)
            aff_rng = seed_stream.child("channel", "obs_affine").numpy_rng()
            self.post_obs_scale = aff_rng.uniform(0.5, 2.0, size=self.effective_obs_dim).astype(
                np.float64
            )
            self.post_obs_offset = aff_rng.uniform(-1.0, 1.0, size=self.effective_obs_dim).astype(
                np.float64
            )

        # Action transforms
        self.pi_act: np.ndarray | None = None
        self.pi_act_inv: np.ndarray | None = None
        self.q_act: np.ndarray | None = None
        self.r_diag_act: np.ndarray | None = None

        if act_alphabet_size is not None:
            act_rng = seed_stream.child("channel", "act_bijection").numpy_rng()
            self.pi_act = act_rng.permutation(act_alphabet_size).astype(np.int64)
            self.pi_act_inv = np.argsort(self.pi_act).astype(np.int64)
        else:
            act_rot_rng = seed_stream.child("channel", "act_rotation").numpy_rng()
            self.q_act, self.r_diag_act = mezzadri_haar_orthogonal(act_dim, act_rot_rng)

    def channel_spec(self) -> ChannelSpec:
        """Return unlabelled ChannelSpec, stripping B and k in masked-viability mode."""
        if self.masked_viability:
            return ChannelSpec(
                world_class=self.world_class,
                obs_dim=self.effective_obs_dim,
                act_dim=self.act_dim,
                obs_alphabet_size=self.effective_obs_alphabet_size,
                act_alphabet_size=self.act_alphabet_size,
                precision_bits=self.precision_bits,
                masked_viability=True,
                viability_bounds=None,
                viability_dim=None,
            )
        return ChannelSpec(
            world_class=self.world_class,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            obs_alphabet_size=self.obs_alphabet_size,
            act_alphabet_size=self.act_alphabet_size,
            precision_bits=self.precision_bits,
            masked_viability=False,
            viability_bounds=self.viability_spec.bounds,
            viability_dim=self.viability_spec.dim,
        )

    def raw_bits_per_tick(self) -> int:
        """Return exact fixed-precision channel bits per tick across o_t and v_t."""
        if self.masked_viability:
            return self.effective_obs_dim * self.precision_bits + 1
        return self.obs_dim * self.precision_bits + self.viability_spec.dim * 16

    def _quantize_viability_discrete(self, raw_v: np.ndarray) -> np.ndarray:
        """Clip raw_v to ViabilitySpec.v_range, quantize to 2^b_v levels, and map into reserved O_v."""
        assert self.viability_alphabet_offset is not None
        levels = self.viability_quant_levels
        offset = self.viability_alphabet_offset
        v_ranges = self.viability_spec.effective_v_range
        quantized = np.empty(self.viability_spec.dim, dtype=np.int64)
        for idx, (span_low, span_high) in enumerate(v_ranges):
            v_val = float(np.nan_to_num(raw_v[idx], nan=0.0, posinf=span_high, neginf=span_low))
            v_clipped = max(span_low, min(span_high, v_val))
            scaled = (v_clipped - span_low) / (span_high - span_low)
            level = int(math.floor(scaled * levels))
            level = max(0, min(levels - 1, level))
            quantized[idx] = offset + level
        return quantized

    def dequantize_viability_discrete(self, v_symbols: np.ndarray | Sequence[int]) -> np.ndarray:
        """Map reserved sub-alphabet O_v symbols back to continuous bin centers in v_range."""
        assert self.viability_alphabet_offset is not None
        levels = self.viability_quant_levels
        offset = self.viability_alphabet_offset
        v_ranges = self.viability_spec.effective_v_range
        syms = np.asarray(v_symbols, dtype=np.int64)
        if syms.shape != (self.viability_spec.dim,):
            raise ValueError(
                f"v_symbols must have shape ({self.viability_spec.dim},), got {syms.shape}"
            )
        recovered = np.empty(self.viability_spec.dim, dtype=np.float64)
        for idx, (span_low, span_high) in enumerate(v_ranges):
            level = int(syms[idx]) - offset
            if not (0 <= level < levels):
                raise ValueError(
                    f"Viability symbol {int(syms[idx])} outside reserved sub-alphabet "
                    f"[{offset}, {offset + levels - 1}]"
                )
            recovered[idx] = span_low + ((level + 0.5) / levels) * (span_high - span_low)
        return recovered

    def encode_obs(
        self,
        raw_obs: np.ndarray | Sequence[float | int],
        raw_viability: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, bytes]:
        """Encode (o_t, v_t) into channel space and emit canonical tick stream bytes."""
        v_arr = np.asarray(raw_viability, dtype=np.float64)
        if v_arr.shape != (self.viability_spec.dim,):
            raise ValueError(
                f"raw_viability must have shape ({self.viability_spec.dim},), got {v_arr.shape}"
            )
        in_bounds = self.viability_spec.in_bounds(v_arr)
        v_safe = np.nan_to_num(v_arr, nan=0.0, posinf=65504.0, neginf=-65504.0)

        if self.obs_alphabet_size is not None:
            assert self.pi_obs is not None and self.effective_obs_alphabet_size is not None
            o_int = _validate_discrete_array(raw_obs, self.obs_dim, self.obs_alphabet_size, "raw_obs")
            if self.masked_viability:
                assert self.sigma_pos is not None
                v_quant = self._quantize_viability_discrete(v_arr)
                combined = np.concatenate([o_int, v_quant])
                enc_obs = self.pi_obs[combined[self.sigma_pos]]
                enc_viability = np.array([1.0 if in_bounds else 0.0], dtype=np.float64)
                stream_bytes = _discrete_to_bytes(enc_obs, self.effective_obs_alphabet_size) + (
                    b"\x01" if in_bounds else b"\x00"
                )
            else:
                enc_obs = self.pi_obs[o_int]
                enc_viability = v_safe.copy()
                stream_bytes = (
                    _discrete_to_bytes(enc_obs, self.effective_obs_alphabet_size)
                    + np.clip(v_safe, -65504.0, 65504.0).astype("<f2").tobytes()
                )
            return enc_obs, enc_viability, stream_bytes

        # Continuous channel
        assert (
            self.q_obs is not None
            and self.pre_obs_offset is not None
            and self.pre_obs_scale is not None
            and self.post_obs_offset is not None
            and self.post_obs_scale is not None
        )
        o_arr = np.asarray(raw_obs, dtype=np.float64)
        if o_arr.shape != (self.obs_dim,):
            raise ValueError(f"raw_obs must have shape ({self.obs_dim},), got {o_arr.shape}")

        if self.masked_viability:
            raw_vec = np.concatenate([o_arr, v_arr])
            enc_viability = np.array([1.0 if in_bounds else 0.0], dtype=np.float64)
            flag_bytes = b"\x01" if in_bounds else b"\x00"
        else:
            raw_vec = o_arr
            enc_viability = v_safe.copy()
            flag_bytes = np.clip(v_safe, -65504.0, 65504.0).astype("<f2").tobytes()

        with np.errstate(over="ignore", invalid="ignore"):
            normalized = (raw_vec - self.pre_obs_offset) / self.pre_obs_scale
            rotated = self.q_obs @ normalized
            affined = self.post_obs_scale * rotated + self.post_obs_offset
        affined_safe = np.nan_to_num(affined, nan=0.0, posinf=65504.0, neginf=-65504.0)
        enc_obs = np.clip(affined_safe, -65504.0, 65504.0).astype(np.float16)
        stream_bytes = enc_obs.astype("<f2", copy=False).tobytes() + flag_bytes
        return enc_obs, enc_viability, stream_bytes

    def decode_obs_and_viability(
        self,
        encoded_obs: np.ndarray | Sequence[float | int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Invert channel observation encoding into (raw_obs, raw_or_quantized_viability)."""
        if self.obs_alphabet_size is not None:
            assert self.pi_obs_inv is not None and self.effective_obs_alphabet_size is not None
            enc_int = _validate_discrete_array(
                encoded_obs, self.effective_obs_dim, self.effective_obs_alphabet_size, "encoded_obs"
            )
            unbijected = self.pi_obs_inv[enc_int]
            if self.masked_viability:
                assert self.sigma_pos_inv is not None
                unpermuted = unbijected[self.sigma_pos_inv]
                return unpermuted[: self.obs_dim], unpermuted[self.obs_dim :]
            return unbijected, np.empty(0, dtype=np.int64)

        assert (
            self.q_obs is not None
            and self.pre_obs_offset is not None
            and self.pre_obs_scale is not None
            and self.post_obs_offset is not None
            and self.post_obs_scale is not None
        )
        enc_arr = np.asarray(encoded_obs, dtype=np.float64)
        if enc_arr.shape != (self.effective_obs_dim,):
            raise ValueError(
                f"encoded_obs must have shape ({self.effective_obs_dim},), got {enc_arr.shape}"
            )
        unaffined = (enc_arr - self.post_obs_offset) / self.post_obs_scale
        unrotated = self.q_obs.T @ unaffined
        recovered = unrotated * self.pre_obs_scale + self.pre_obs_offset
        if self.masked_viability:
            return recovered[: self.obs_dim], recovered[self.obs_dim :]
        return recovered, np.empty(0, dtype=np.float64)

    def decode_obs(self, encoded_obs: np.ndarray | Sequence[float | int]) -> np.ndarray:
        """Recover raw observation component from an encoded channel observation."""
        obs_part, _ = self.decode_obs_and_viability(encoded_obs)
        return obs_part

    def encode_action(
        self, raw_action: np.ndarray | Sequence[float | int] | int
    ) -> np.ndarray | int:
        """Map a raw world action into the unlabelled channel action space."""
        if self.act_alphabet_size is not None:
            assert self.pi_act is not None
            if isinstance(raw_action, (int, np.integer)) and self.act_dim == 1:
                val = int(raw_action)
                if not (0 <= val < self.act_alphabet_size):
                    raise ValueError(f"raw_action {val} outside [0, {self.act_alphabet_size - 1}]")
                return int(self.pi_act[val])
            arr = _validate_discrete_array(
                raw_action, self.act_dim, self.act_alphabet_size, "raw_action"
            )
            return self.pi_act[arr]

        assert self.q_act is not None
        arr_f = np.asarray(raw_action, dtype=np.float64)
        if arr_f.shape != (self.act_dim,):
            raise ValueError(f"raw_action must have shape ({self.act_dim},), got {arr_f.shape}")
        return np.ascontiguousarray(self.q_act @ arr_f, dtype=np.float64)

    def decode_action(
        self, encoded_action: np.ndarray | Sequence[float | int] | int
    ) -> np.ndarray | int:
        """Map an agent channel action back into raw world action coordinates."""
        if self.act_alphabet_size is not None:
            assert self.pi_act_inv is not None
            if isinstance(encoded_action, (int, np.integer)) and self.act_dim == 1:
                val = int(encoded_action)
                if not (0 <= val < self.act_alphabet_size):
                    raise ValueError(
                        f"encoded_action {val} outside [0, {self.act_alphabet_size - 1}]"
                    )
                return int(self.pi_act_inv[val])
            arr = _validate_discrete_array(
                encoded_action, self.act_dim, self.act_alphabet_size, "encoded_action"
            )
            return self.pi_act_inv[arr]

        assert self.q_act is not None
        arr_f = np.asarray(encoded_action, dtype=np.float64)
        if arr_f.shape != (self.act_dim,):
            raise ValueError(
                f"encoded_action must have shape ({self.act_dim},), got {arr_f.shape}"
            )
        return np.ascontiguousarray(self.q_act.T @ arr_f, dtype=np.float64)


class ChannelProtocol:
    """Subject-facing unlabelled channel interface wrapping a ChannelCodec."""

    def __init__(
        self,
        world_class: WorldClass | None = None,
        obs_dim: int | None = None,
        act_dim: int | None = None,
        viability_spec: ViabilitySpec | None = None,
        seed_stream: SeedStream | None = None,
        obs_alphabet_size: int | None = None,
        act_alphabet_size: int | None = None,
        masked_viability: bool = True,
        precision_bits: int | None = None,
        obs_affine_bounds: tuple[tuple[float, float], ...] | None = None,
        *,
        codec: ChannelCodec | None = None,
    ) -> None:
        if codec is not None:
            self.codec = codec
            return
        if (
            world_class is None
            or obs_dim is None
            or act_dim is None
            or viability_spec is None
            or seed_stream is None
        ):
            raise ValueError(
                "Must pass either codec or (world_class, obs_dim, act_dim, viability_spec, seed_stream)"
            )
        self.codec = ChannelCodec(
            world_class=world_class,
            obs_dim=obs_dim,
            act_dim=act_dim,
            viability_spec=viability_spec,
            seed_stream=seed_stream,
            obs_alphabet_size=obs_alphabet_size,
            act_alphabet_size=act_alphabet_size,
            masked_viability=masked_viability,
            precision_bits=precision_bits,
            obs_affine_bounds=obs_affine_bounds,
        )

    @classmethod
    def from_world(
        cls,
        world: WorldBase,
        seed_stream: SeedStream,
        masked_viability: bool = True,
        precision_bits: int | None = None,
        obs_affine_bounds: tuple[tuple[float, float], ...] | None = None,
    ) -> ChannelProtocol:
        """Construct a ChannelProtocol directly from a WorldBase instance."""
        return cls(
            world_class=world.world_class,
            obs_dim=world.obs_dim,
            act_dim=world.act_dim,
            viability_spec=world.viability_spec,
            seed_stream=seed_stream,
            obs_alphabet_size=world.obs_alphabet_size,
            act_alphabet_size=world.act_alphabet_size,
            masked_viability=masked_viability,
            precision_bits=precision_bits,
            obs_affine_bounds=obs_affine_bounds,
        )

    def channel_spec(self) -> ChannelSpec:
        return self.codec.channel_spec()

    def encode_obs(
        self,
        raw_obs: np.ndarray | Sequence[float | int],
        raw_viability: np.ndarray | Sequence[float],
    ) -> tuple[np.ndarray, np.ndarray, bytes]:
        return self.codec.encode_obs(raw_obs, raw_viability)

    def decode_obs(self, encoded_obs: np.ndarray | Sequence[float | int]) -> np.ndarray:
        return self.codec.decode_obs(encoded_obs)

    def decode_obs_and_viability(
        self, encoded_obs: np.ndarray | Sequence[float | int]
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.codec.decode_obs_and_viability(encoded_obs)

    def encode_action(
        self, raw_action: np.ndarray | Sequence[float | int] | int
    ) -> np.ndarray | int:
        return self.codec.encode_action(raw_action)

    def decode_action(
        self, encoded_action: np.ndarray | Sequence[float | int] | int
    ) -> np.ndarray | int:
        return self.codec.decode_action(encoded_action)

    def raw_bits_per_tick(self) -> int:
        return self.codec.raw_bits_per_tick()
