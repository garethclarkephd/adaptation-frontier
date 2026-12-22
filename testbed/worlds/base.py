"""Shared world and law-oracle abstractions plus R1 shift scheduling."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from testbed.types import CanonicalWorldAST, TierName, ViabilitySpec, WorldClass

if TYPE_CHECKING:
    from testbed.channel import ChannelProtocol
    from testbed.rng import SeedStream


def schedule_shifts(
    rng: np.random.Generator,
    horizon: int,
    lam: float,
    window: int = 50,
) -> tuple[int, ...]:
    """Sample shift ticks with spacing >= 2W and zero shifts in the final 2W ticks."""
    if lam <= 0.0 or horizon < 4 * window:
        return ()
    shifts: list[int] = []
    min_spacing = 2 * window
    last_allowed = horizon - 2 * window - 1
    t = min_spacing
    while t <= last_allowed:
        if rng.random() < lam:
            shifts.append(t)
            t += min_spacing
        else:
            t += 1
    return tuple(shifts)


class LawOracle(ABC):
    """Privileged world-law policy and channel-filtered predictive log-loss evaluator."""

    @abstractmethod
    def reset(self) -> None:
        """Reset any internal oracle history before a new episode."""

    @abstractmethod
    def reset_filter(
        self,
        channel: ChannelProtocol,
        seed_stream: SeedStream,
    ) -> None:
        """Reset channel-filtered Bayesian/particle belief state for a new episode."""

    @abstractmethod
    def observe_initial(
        self,
        enc_obs: np.ndarray,
        enc_v: np.ndarray,
    ) -> None:
        """Condition initial filtered belief on channel-encoded (o_0, v_0)."""

    @abstractmethod
    def select_channel_action(self) -> np.ndarray | int:
        """Select an encoded channel action strictly from current filtered belief."""

    @abstractmethod
    def predict_log_loss_and_update(
        self,
        enc_action: np.ndarray | int,
        enc_next_obs: np.ndarray,
        enc_next_v: np.ndarray,
        tick: int,
        eps: float = 1e-4,
    ) -> float:
        """Propagate belief via decoded action, score filtered predictive NLL, and condition posterior."""

    @abstractmethod
    def oracle_action(self, world: WorldBase) -> np.ndarray | int:
        """Return an optimal stabilizing raw action given privileged world state."""

    @abstractmethod
    def one_step_log_loss(
        self,
        world_snapshot: Any,
        raw_action: np.ndarray | int,
        next_obs_raw: np.ndarray,
        eps: float = 1e-4,
    ) -> float:
        """Return epsilon-smoothed negative log-likelihood in raw d-dim space."""


class WorldBase(ABC):
    """Abstract base class implemented by Class D, Class C, and Class R worlds."""

    world_class: WorldClass
    tier: TierName
    seed: int
    horizon: int
    lam: float
    lag_ticks: int
    obs_dim: int
    act_dim: int
    obs_alphabet_size: int | None
    act_alphabet_size: int | None
    viability_spec: ViabilitySpec
    shift_ticks: tuple[int, ...]

    @abstractmethod
    def canonical_ast(self) -> CanonicalWorldAST:
        """Return canonical generator AST for CBOR+zstd L_g calculation."""

    @abstractmethod
    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        """Reset episode state (initialized outside B) and return (o_0, v_0)."""

    @abstractmethod
    def snapshot(self) -> Any:
        """Return an immutable snapshot of pre-step latent state for oracle log-loss."""

    @abstractmethod
    def step(self, raw_action: np.ndarray | int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Advance one tick using raw_action and return (o_{t+1}, v_{t+1}, info)."""

    @abstractmethod
    def oracle(self) -> LawOracle:
        """Return the privileged LawOracle bound to this world instance."""

    @abstractmethod
    def clone_with_external_shift(self, shift_tick: int, intensity: float) -> WorldBase:
        """Return a deterministic clone applying an external law shift at shift_tick."""
