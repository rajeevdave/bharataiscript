"""
bharatai.telemetry
~~~~~~~~~~~~~~~~~~
Built-in observability for BharatAI Script runtime.

Every inference call, agent execution, and approval event is automatically
recorded. No instrumentation code required in BAS scripts.

Emits structured events compatible with OpenTelemetry.
"""

from __future__ import annotations
import time
import uuid
import json
import threading
from dataclasses import dataclass, field, asdict
from typing import Optional, Any
from enum import Enum, auto


class EventKind(Enum):
    INFERENCE_START    = "bas.inference.start"
    INFERENCE_END      = "bas.inference.end"
    INFERENCE_FAILED   = "bas.inference.failed"
    AGENT_START        = "bas.agent.start"
    AGENT_END          = "bas.agent.end"
    AGENT_FAILED       = "bas.agent.failed"
    APPROVAL_SENT      = "bas.approval.sent"
    APPROVAL_RECEIVED  = "bas.approval.received"
    APPROVAL_TIMEOUT   = "bas.approval.timeout"
    SCHEMA_VALIDATED   = "bas.schema.validated"
    SCHEMA_FAILED      = "bas.schema.failed"
    SECURITY_EVENT     = "bas.security.event"
    WORKFLOW_START     = "bas.workflow.start"
    WORKFLOW_END       = "bas.workflow.end"


@dataclass
class TelemetryEvent:
    kind:       str
    trace_id:   str
    span_id:    str
    timestamp:  float
    workflow:   str
    data:       dict
    parent_span_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "event":     self.kind,
            "trace_id":  self.trace_id,
            "span_id":   self.span_id,
            "timestamp": self.timestamp,
            "workflow":  self.workflow,
            "parent_span_id": self.parent_span_id,
            **self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, default=str)


@dataclass
class SessionStats:
    """Aggregated stats for the current execution session."""
    inference_count:  int = 0
    total_input_tokens:  int = 0
    total_output_tokens: int = 0
    cost_usd_total:   float = 0.0
    avg_latency_ms:   float = 0.0
    approval_count:   int = 0
    approved_count:   int = 0
    rejected_count:   int = 0
    timeout_count:    int = 0
    error_count:      int = 0
    _latency_sum:     float = field(default=0.0, repr=False)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def record_inference(self, in_tok: int, out_tok: int,
                          cost: float, latency_ms: float) -> None:
        self.inference_count += 1
        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        self.cost_usd_total += cost
        self._latency_sum += latency_ms
        self.avg_latency_ms = self._latency_sum / self.inference_count

    def record_approval(self, outcome: str) -> None:
        self.approval_count += 1
        if outcome == "approved":
            self.approved_count += 1
        elif outcome == "rejected":
            self.rejected_count += 1
        elif outcome == "timeout":
            self.timeout_count += 1


class TelemetryCollector:
    """
    Thread-safe telemetry collector for a single BAS execution session.

    Each session gets a unique trace_id. Events are buffered in memory
    and can be exported to various sinks (stdout, file, OTLP).
    """

    def __init__(self, workflow: str = "unnamed",
                 output_mode: str = "structured"):
        """
        Args:
            workflow: Name of the top-level workflow being executed
            output_mode: "structured" (JSON lines), "pretty", or "silent"
        """
        self.trace_id = str(uuid.uuid4())
        self.workflow = workflow
        self.output_mode = output_mode
        self.stats = SessionStats()
        self._events: list[TelemetryEvent] = []
        self._lock = threading.Lock()
        self._start_time = time.time()

    # ── Span management ───────────────────────────────────────────────────────

    def new_span_id(self) -> str:
        return str(uuid.uuid4())[:8]

    # ── Event emission ────────────────────────────────────────────────────────

    def emit(self, kind: EventKind, data: dict,
             parent_span_id: Optional[str] = None) -> str:
        span_id = self.new_span_id()
        event = TelemetryEvent(
            kind=kind.value,
            trace_id=self.trace_id,
            span_id=span_id,
            timestamp=time.time(),
            workflow=self.workflow,
            data=data,
            parent_span_id=parent_span_id,
        )
        with self._lock:
            self._events.append(event)
        self._output_event(event)
        return span_id

    def record_inference(self, block_name: str, model: str, provider: str,
                          in_tokens: int, out_tokens: int, latency_ms: float,
                          cost_usd: float, schema: Optional[str],
                          validation_pass: bool) -> None:
        self.stats.record_inference(in_tokens, out_tokens, cost_usd, latency_ms)
        self.emit(EventKind.INFERENCE_END, {
            "ai_block":         block_name,
            "model":            model,
            "provider":         provider,
            "input_tokens":     in_tokens,
            "output_tokens":    out_tokens,
            "total_tokens":     in_tokens + out_tokens,
            "latency_ms":       round(latency_ms, 2),
            "cost_usd":         round(cost_usd, 6),
            "schema":           schema,
            "validation_pass":  validation_pass,
            "session_cost_usd": round(self.stats.cost_usd_total, 6),
        })

    def record_approval(self, approval_name: str, outcome: str,
                         channel: str) -> None:
        self.stats.record_approval(outcome)
        self.emit(EventKind.APPROVAL_RECEIVED, {
            "approval_name": approval_name,
            "outcome":       outcome,
            "channel":       channel,
        })

    def record_error(self, error_type: str, message: str) -> None:
        self.stats.error_count += 1
        self.emit(EventKind.INFERENCE_FAILED, {
            "error_type": error_type,
            "message":    message,
        })

    # ── Accessors (for __telemetry__ in scripts) ──────────────────────────────

    def session_stats(self) -> SessionStats:
        return self.stats

    @property
    def cost_usd_total(self) -> float:
        return self.stats.cost_usd_total

    @property
    def all_events(self) -> list[TelemetryEvent]:
        with self._lock:
            return list(self._events)

    def export_jsonl(self) -> str:
        """Export all events as JSON Lines."""
        with self._lock:
            return '\n'.join(e.to_json() for e in self._events)

    def summary(self) -> str:
        s = self.stats
        elapsed = time.time() - self._start_time
        lines = [
            "═" * 50,
            "  BharatAI Script — Session Telemetry",
            "═" * 50,
            f"  Trace ID:        {self.trace_id}",
            f"  Workflow:        {self.workflow}",
            f"  Elapsed:         {elapsed:.2f}s",
            "─" * 50,
            f"  Inference calls: {s.inference_count}",
            f"  Input tokens:    {s.total_input_tokens:,}",
            f"  Output tokens:   {s.total_output_tokens:,}",
            f"  Total tokens:    {s.total_tokens:,}",
            f"  Avg latency:     {s.avg_latency_ms:.0f}ms",
            f"  Total cost:      ${s.cost_usd_total:.4f} USD",
            "─" * 50,
            f"  Approval gates:  {s.approval_count}",
            f"  ├─ Approved:     {s.approved_count}",
            f"  ├─ Rejected:     {s.rejected_count}",
            f"  └─ Timeout:      {s.timeout_count}",
            "─" * 50,
            f"  Errors:          {s.error_count}",
            "═" * 50,
        ]
        return '\n'.join(lines)

    # ── Output formatting ─────────────────────────────────────────────────────

    def _output_event(self, event: TelemetryEvent) -> None:
        if self.output_mode == "silent":
            return
        if self.output_mode == "structured":
            print(f"[TELEMETRY] {event.to_json()}")
        elif self.output_mode == "pretty":
            self._pretty_print(event)

    def _pretty_print(self, event: TelemetryEvent) -> None:
        kind = event.kind.replace("bas.", "").upper()
        data_str = ", ".join(f"{k}={v}" for k, v in event.data.items()
                             if k not in ("session_cost_usd",))
        print(f"  📊 [{kind}] {data_str}")
