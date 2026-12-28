"""Agent observability: spans, audit events, redaction.

Traces answer what happened and why; audit events record side effects.
Capture decision summaries, never secrets. Inspired by OpenTelemetry
GenAI conventions without depending on them.
"""
from __future__ import annotations
import hashlib, re, time, uuid
from dataclasses import dataclass, field

_SECRET = re.compile(r"(sk-[A-Za-z0-9_-]{8,}|api[_-]?key\s*[:=]\s*\S+|Bearer\s+\S+)", re.I)

def redact(text: str) -> str:
    return _SECRET.sub("[REDACTED]", str(text))

@dataclass
class Span:
    name: str; trace_id: str; span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_id: str | None = None; start: float = field(default_factory=time.time)
    end: float | None = None; attributes: dict = field(default_factory=dict); status: str = "ok"
    @property
    def duration_ms(self) -> float | None:
        return None if self.end is None else (self.end - self.start) * 1000

class Tracer:
    def __init__(self):
        self.spans: list[Span] = []; self.audit: list[dict] = []
    def span(self, name: str, trace_id: str | None = None, parent_id: str | None = None, **attrs) -> Span:
        s = Span(name, trace_id or uuid.uuid4().hex, parent_id=parent_id,
                 attributes={k: redact(v) if isinstance(v, str) else v for k, v in attrs.items()})
        self.spans.append(s); return s
    def finish(self, span: Span, status: str = "ok") -> Span:
        span.end = time.time(); span.status = status; return span
    def audit_event(self, actor: str, action: str, resource: str, result: str, trace_id: str = "") -> dict:
        prev = self.audit[-1]["hash"] if self.audit else "genesis"
        event = {"actor": actor, "action": action, "resource": redact(resource),
                 "result": result, "trace_id": trace_id, "ts": time.time(), "prev": prev}
        event["hash"] = hashlib.sha256(repr(sorted(event.items())).encode()).hexdigest()
        self.audit.append(event); return event
    def verify_audit_chain(self) -> bool:
        prev = "genesis"
        for e in self.audit:
            if e["prev"] != prev: return False
            body = {k: v for k, v in e.items() if k != "hash"}
            if hashlib.sha256(repr(sorted(body.items())).encode()).hexdigest() != e["hash"]: return False
            prev = e["hash"]
        return True
    def summary(self) -> dict:
        tools = [s for s in self.spans if s.name.startswith("tool.")]
        return {"spans": len(self.spans), "tool_calls": len(tools),
                "errors": sum(1 for s in self.spans if s.status != "ok"),
                "audit_events": len(self.audit), "audit_chain_valid": self.verify_audit_chain()}
