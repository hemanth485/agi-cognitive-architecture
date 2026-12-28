"""Agent observability: spans, audit events, redaction.

Traces answer what happened and why; audit events record side effects.
Capture decision summaries, never secrets. Inspired by OpenTelemetry
GenAI conventions without depending on them.
"""
from __future__ import annotations
import hashlib
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

# Known credential shapes plus ``key=value`` / ``key: value`` assignments
# for common secret names.  Deliberately requires the ``:``/``=`` so
# ordinary prose ("the token count is high") is left alone.
_SECRET = re.compile(r"""(
    sk-[A-Za-z0-9_-]{8,}
  | gh[pousr]_[A-Za-z0-9]{20,} | github_pat_[A-Za-z0-9_]{20,}
  | AKIA[0-9A-Z]{16}
  | xox[baprs]-[A-Za-z0-9-]{10,}
  | Bearer\s+\S+
  | \b(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|passwd
        |secret|token)\s*[:=]\s*(?:"[^"]*"|'[^']*'|\S+)
)""", re.I | re.X)

def redact(text: str) -> str:
    return _SECRET.sub("[REDACTED]", str(text))

def _redact_value(value, _depth: int = 0):
    """Redact strings nested inside span attributes, not just top level."""
    if isinstance(value, str):
        return redact(value)
    if _depth > 10:  # cyclic / pathological nesting: fail closed
        return "[REDACTED]"
    if isinstance(value, dict):
        return {(redact(k) if isinstance(k, str) else k):
                _redact_value(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_redact_value(v, _depth + 1) for v in value]
        return type(value)(items)
    return value

@dataclass
class Span:
    name: str; trace_id: str; span_id: str = field(default_factory=lambda: uuid.uuid4().hex[:16])
    parent_id: str | None = None; start: float = field(default_factory=time.time)
    end: float | None = None; attributes: dict = field(default_factory=dict); status: str = "ok"
    @property
    def duration_ms(self) -> float | None:
        return None if self.end is None else max(0.0, (self.end - self.start) * 1000)

class Tracer:
    def __init__(self):
        self.spans: list[Span] = []; self.audit: list[dict] = []
    def span(self, name: str, trace_id: str | None = None,
             parent_id: str | None = None, **attrs: Any) -> Span:
        s = Span(str(name), str(trace_id) if trace_id else uuid.uuid4().hex,
                 parent_id=parent_id,
                 attributes={k: _redact_value(v) for k, v in attrs.items()})
        self.spans.append(s); return s
    def finish(self, span: Span, status: str = "ok") -> Span:
        if span.end is None:  # finishing twice must not move end/status
            span.end = time.time(); span.status = status
        return span
    def audit_event(self, actor: str, action: str, resource: str,
                    result: str, trace_id: str = "") -> dict:
        prev = self.audit[-1]["hash"] if self.audit else "genesis"
        # Every field is redacted, not just resource: a secret pasted
        # into actor/result would otherwise persist in the audit log.
        event = {"actor": redact(actor), "action": redact(action),
                 "resource": redact(resource), "result": redact(result),
                 "trace_id": redact(trace_id), "ts": time.time(), "prev": prev}
        event["hash"] = hashlib.sha256(
            repr(sorted(event.items())).encode()).hexdigest()
        self.audit.append(event); return event
    def verify_audit_chain(self) -> bool:
        prev = "genesis"
        for e in self.audit:
            if not isinstance(e, dict) or e.get("prev") != prev: return False
            body = {k: v for k, v in e.items() if k != "hash"}
            try:
                digest = hashlib.sha256(
                    repr(sorted(body.items())).encode()).hexdigest()
            except Exception:
                return False
            if digest != e.get("hash"): return False
            prev = e["hash"]
        return True
    def summary(self) -> dict:
        tools = [s for s in self.spans if str(s.name).startswith("tool.")]
        return {"spans": len(self.spans), "tool_calls": len(tools),
                "errors": sum(1 for s in self.spans if s.status != "ok"),
                "audit_events": len(self.audit),
                "audit_chain_valid": self.verify_audit_chain()}
