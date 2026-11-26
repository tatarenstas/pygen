"""Per-run log: one JSON line per node with status, timing, retries and cost."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


@dataclass
class StepRecord:
    node_id: str
    node_type: str
    status: str = "running"  # ok | failed
    duration_ms: float = 0.0
    retries: int = 0
    cost_usd: float = 0.0
    error: str | None = None


@dataclass
class RunLog:
    run_id: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-") + uuid4().hex[:6])
    steps: list[StepRecord] = field(default_factory=list)

    @contextmanager
    def step(self, node_id: str, node_type: str):
        record = StepRecord(node_id, node_type)
        self.steps.append(record)
        start = time.perf_counter()
        try:
            yield record
            record.status = "ok"
        except Exception as exc:
            record.status = "failed"
            record.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record.duration_ms = (time.perf_counter() - start) * 1000

    @property
    def total_cost(self) -> float:
        return sum(s.cost_usd for s in self.steps)

    @property
    def total_ms(self) -> float:
        return sum(s.duration_ms for s in self.steps)

    def save(self, directory: str | Path = "runs") -> Path:
        path = Path(directory) / f"{self.run_id}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as fh:
            for record in self.steps:
                fh.write(json.dumps(asdict(record)) + "\n")
        return path

    def summary(self) -> str:
        width = max((len(s.node_id) for s in self.steps), default=4)
        type_width = max((len(s.node_type) for s in self.steps), default=4)
        lines = []
        for s in self.steps:
            extra = f"  retry={s.retries}" if s.retries else ""
            extra += f"  ${s.cost_usd:.3f}" if s.cost_usd else ""
            extra += f"  {s.error}" if s.error else ""
            lines.append(
                f"{s.node_id:<{width}}  {s.node_type:<{type_width}}  {s.status:<6} {s.duration_ms:7.0f} ms{extra}"
            )
        lines.append(f"total {self.total_ms:.0f} ms · cost ${self.total_cost:.3f}")
        return "\n".join(lines)
