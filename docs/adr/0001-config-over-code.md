# ADR-0001: Config-driven engine, overlays, typed schema
Decision: pydantic v2 schema (`extra=forbid`), scenarios as dotted-path overlays on the config dict, merged config stored with results.
Rejected: code-level scenario classes (not comparable/reproducible), dataclass-only config (no validation messages).
