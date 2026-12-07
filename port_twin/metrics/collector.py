"""Event/metric collection."""


class MetricsCollector:
    """Append-only event log + time-weighted state tracking.

    Methods: record_event(t, kind, **fields); track_state(entity_id, t, state) for
    utilisation intervals; to_dataframe() -> pandas DataFrame with columns
    [t, kind, ...fields]; state_intervals() -> DataFrame [entity_id, state, t0, t1]."""

    def __init__(self):
        raise NotImplementedError

    def record_event(self, t: float, kind: str, **fields) -> None:
        """Append one event; must be O(1)."""
        raise NotImplementedError

    def track_state(self, entity_id: str, t: float, state: str) -> None:
        """Close previous interval of entity_id at t and open a new one with `state`."""
        raise NotImplementedError

    def to_dataframe(self):
        raise NotImplementedError

    def state_intervals(self, until: float):
        """Return intervals, closing open ones at `until`."""
        raise NotImplementedError
