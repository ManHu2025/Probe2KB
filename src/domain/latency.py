from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class LatencyAccumulator:
    _total_ms: int = field(default=0)
    _calls: int = field(default=0)

    def add(self, latency_ms: int | None) -> None:
        if latency_ms is not None:
            self._total_ms += latency_ms
            self._calls += 1

    def to_dict(self) -> dict[str, int | None]:
        if self._calls == 0:
            return {"latency_ms": None, "calls": 0}
        return {"latency_ms": self._total_ms, "calls": self._calls}
