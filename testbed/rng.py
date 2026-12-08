"""Deterministic hierarchical seed streams for world, channel, and probe RNGs."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SeedStream:
    """Collision-free hierarchical PRNG seed tree derived via BLAKE2b."""

    seed: int

    def child(self, *labels: str | int) -> SeedStream:
        hasher = hashlib.blake2b(digest_size=16)
        hasher.update(str(self.seed).encode("ascii"))
        for label in labels:
            encoded = str(label).encode("utf-8")
            hasher.update(len(encoded).to_bytes(4, "big"))
            hasher.update(encoded)
        derived = int.from_bytes(hasher.digest()[:8], "big") & ((1 << 63) - 1)
        return SeedStream(derived)

    def spawn_int(self, bits: int = 63) -> int:
        if not (1 <= bits <= 64):
            raise ValueError(f"bits must be in [1, 64], got {bits}")
        mask = (1 << bits) - 1
        return self.seed & mask

    def numpy_rng(self) -> np.random.Generator:
        return np.random.Generator(np.random.PCG64(self.seed))

    def py_rng(self) -> random.Random:
        return random.Random(self.seed)
