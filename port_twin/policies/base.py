"""Policy interfaces: the engine depends ONLY on these ABCs. Gist §4.5, Phase 5."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from port_twin.entities.berth import Berth
    from port_twin.entities.container import Container
    from port_twin.entities.crane import QuayCrane
    from port_twin.entities.vessel import Vessel
    from port_twin.sim.context import SimContext


@dataclass
class BerthDecision:
    """berth_id to use (None => keep waiting); optional planned_start_h."""

    berth_id: str | None
    planned_start_h: float | None = None


class BerthAllocationPolicy(ABC):
    """Which berth a waiting vessel gets."""

    @abstractmethod
    def decide(self, vessel: Vessel, waiting: list[Vessel], berths: list[Berth],
               ctx: SimContext) -> BerthDecision:
        """Pure w.r.t. simulation state (no mutation). May use ctx.now() and ctx.rng('policy.berth')."""


class CraneAssignmentPolicy(ABC):
    """How many/which QCs work a vessel."""

    @abstractmethod
    def assign(self, vessel: Vessel, available_cranes: list[QuayCrane], ctx: SimContext) -> list[QuayCrane]:
        """Subset of available_cranes, len <= vessel max_cranes."""


class YardAllocationPolicy(ABC):
    """Yard block for an incoming container."""

    @abstractmethod
    def choose_block(self, container: Container, blocks: list[Any], ctx: SimContext) -> str:
        """block_id with can_accept True; RuntimeError if none (caller handles yard-full)."""


class DispatchPolicy(ABC):
    """Match ITV jobs to idle vehicles."""

    @abstractmethod
    def select(self, idle_vehicles: list[Any], pending_jobs: list[Any], ctx: SimContext) -> list[Any]:
        """List of (vehicle, job); each appears at most once."""


class MaintenancePolicy(ABC):
    """When equipment is taken for maintenance."""

    @abstractmethod
    def next_maintenance(self, resource: Any, ctx: SimContext) -> float | None:
        """Absolute time of next maintenance start (None = never)."""


class GateAppointmentPolicy(ABC):
    """Appointment slot design."""

    @abstractmethod
    def assign_slot(self, truck_request: Any, ctx: SimContext) -> float | None:
        """Granted slot start (None = walk-in allowed)."""


@dataclass
class PolicyBundle:
    """The policies used by one run."""

    berth: BerthAllocationPolicy
    crane: CraneAssignmentPolicy
    yard: YardAllocationPolicy
    dispatch: DispatchPolicy
    maintenance: MaintenancePolicy
    gate: GateAppointmentPolicy
