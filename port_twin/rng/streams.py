"""Deterministic named random streams. Gist §2.4 (common random numbers), §8 (child streams). A-21, A-27."""
from __future__ import annotations

import hashlib

import numpy as np


class StreamFactory:
    """Creates independent ``numpy.random.Generator`` objects keyed by (root_seed, name).

    Contract:
      * Same (seed, name) => identical stream, in any order of creation (hash-based, not call-order based).
      * Stream names encode PURPOSE and ENTITY, never the scenario: e.g. ``demand.vessel.17``,
        ``failure.QC3``, ``weather.wind``, ``service.QC3``. Hence scenario changes that do not touch an
        entity leave its draws unchanged (CRN). Adding a process/entity cannot shift other streams.
      * Replication r uses ``root_seed = SeedSequence(base_seed).spawn(replications)[r]`` (A-27).
    """

    def __init__(self, root_seed: int, replication: int = 0) -> None:
        """Store seed material; no generator created yet."""
        self._root_seed = int(root_seed)
        self._replication = int(replication)
        self._cache: dict[str, np.random.Generator] = {}
        # Replication-specific seed via SpawnSequence semantics (A-27): independent child seeds.
        spawned = np.random.SeedSequence(self._root_seed).spawn(self._replication + 1)
        self._seed = int(spawned[self._replication].generate_state(1)[0])

    def stream(self, name: str) -> np.random.Generator:
        """Return the generator for ``name`` (cached; calling twice returns the SAME object).

        Implementation: ``SeedSequence(entropy=[seed, replication], spawn_key=(stable_hash(name),))``
        with ``stable_hash`` = first 8 bytes of blake2b (NOT Python ``hash``, which is salted).
        """
        gen = self._cache.get(name)
        if gen is None:
            gen = self._make(name)
            self._cache[name] = gen
        return gen

    def fresh(self, name: str) -> np.random.Generator:
        """Uncached new generator for ``name`` (restarts the stream) - used by tests."""
        return self._make(name)

    def _make(self, name: str) -> np.random.Generator:
        return np.random.default_rng(
            np.random.SeedSequence(
                entropy=[self._seed, self._replication],
                spawn_key=(stable_hash(name),),
            )
        )


def stable_hash(name: str) -> int:
    """Process-independent 64-bit hash of a stream name (SeedSequence spawn_key needs < 2**32)."""
    digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest[:4], "big")