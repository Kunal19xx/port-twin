"""Yard block entity (A-09: block-level capacity + stochastic rehandle model, no 3-D stack)."""
from __future__ import annotations

from typing import Any

import numpy as np

from port_twin.data.schemas import YardBlockSpec
from port_twin.entities.container import Container


class YardBlock:
    """Attributes: spec, occupancy_teu, containers {id: slot}, rtgs, rtg_pool (simpy.Store), reefer_used."""

    def __init__(self, spec: YardBlockSpec) -> None:
        """Store spec; SimPy objects and ctx created in ``attach``."""
        self.spec = spec
        self.block_id = spec.block_id
        self.occupancy_teu = 0
        self.containers: dict[str, tuple[int, int, int]] = {}
        self.rtgs: list[Any] = []
        self.rtg_pool: Any = None  # simpy.Store, created in ``attach``
        self.reefer_used = 0
        self.dg_used = False
        self.ctx: Any = None

    def attach(self, ctx: Any) -> None:
        """Create rtg_pool Store, register tags ('yard', block id)."""
        import simpy

        self.ctx = ctx
        self.rtg_pool = simpy.Store(ctx.env, capacity=max(0, len(self.rtgs)))
        # seed the pool with the block's RTGs (Store capacity counts ITEMS, not borrowers);
        # the put processes are created here, so they run before any sim process at t=0.
        for rtg in self.rtgs:
            self.rtg_pool.put(rtg)
        registry = getattr(ctx, "registry", None)
        if registry is not None:
            for rtg in self.rtgs:
                registry.register(rtg.resource)

    def free_capacity_teu(self) -> int:
        """Capacity - occupancy."""
        return self.spec.capacity_teu - self.occupancy_teu

    def can_accept(self, container: Container) -> bool:
        """Capacity, reefer slot, DG permission, block available."""
        if self.free_capacity_teu() < container.teu:
            return False
        if container.record.cargo_type == "reefer" and self.reefer_used >= self.spec.reefer_slots:
            return False
        if container.record.cargo_type == "dangerous" and not self.spec.dg_allowed:
            return False
        return True

    def allocate(self, container: Container) -> tuple[int, int, int]:
        """Reserve slot (bay,row,tier); RuntimeError if can_accept False; never exceed capacity."""
        if not self.can_accept(container):
            msg = f"cannot allocate {container.container_id} to block {self.block_id}"
            raise RuntimeError(msg)
        if container.container_id in self.containers:
            msg = f"{container.container_id} already allocated in {self.block_id}"
            raise RuntimeError(msg)
        # deterministic first-fit slot scan (bay, row, tier); conservation-critical order (A-21)
        taken = set(self.containers.values())
        slot: tuple[int, int, int] | None = None
        for bay in range(self.spec.bays):
            for row in range(self.spec.rows):
                for tier in range(self.spec.tiers):
                    if (bay, row, tier) not in taken:
                        slot = (bay, row, tier)
                        break
                if slot is not None:
                    break
            if slot is not None:
                break
        if slot is None:  # pragma: no cover - capacity check should prevent this
            msg = f"no free slot in {self.block_id}"
            raise RuntimeError(msg)
        self.containers[container.container_id] = slot
        self.occupancy_teu += container.teu
        if container.record.cargo_type == "reefer":
            self.reefer_used += 1
        if container.record.cargo_type == "dangerous":
            self.dg_used = True
        container.block_id = self.block_id
        container.slot = slot
        return slot

    def release(self, container: Container) -> None:
        """Free slot, decrement occupancy."""
        if container.container_id not in self.containers:
            msg = f"{container.container_id} not allocated in {self.block_id}"
            raise RuntimeError(msg)
        del self.containers[container.container_id]
        self.occupancy_teu -= container.teu
        if container.record.cargo_type == "reefer":
            self.reefer_used -= 1
        container.block_id = None
        container.slot = None

    def expected_rehandles(self, container: Container, rng: np.random.Generator) -> int:
        """Sample rehandles ~ Binomial(tiers-1, p); p = prob_at_full * occupancy (A-09)."""
        frac = self.occupancy_teu / self.spec.capacity_teu if self.spec.capacity_teu > 0 else 0.0
        p_full = 0.0
        if self.ctx is not None and self.ctx.cfg is not None:
            svc = self.ctx.cfg.service
            p_full = (svc.rehandle_prob_at_full
                      if svc.rehandle_model == "occupancy_linear" else 0.0)
        p = p_full * frac
        if p <= 0.0 or self.spec.tiers <= 1:
            return 0
        return int(rng.binomial(self.spec.tiers - 1, p))