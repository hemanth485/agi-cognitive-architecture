"""Tool firewall: LLM proposes, policy decides.

Defence against prompt injection / excessive agency: allowlists per
workflow, risk tiers, argument validation, budgets, approval gates.
The model never executes anything directly.
"""
from __future__ import annotations
from dataclasses import dataclass, field

RISK_ORDER = {"read": 0, "write": 1, "external": 2, "destructive": 3}

@dataclass
class ToolPolicy:
    name: str
    risk: str = "read"
    max_calls: int = 20
    requires_approval: bool = False
    allowed_arg_keys: set[str] | None = None
    max_arg_chars: int = 4000

@dataclass
class Decision:
    allowed: bool
    reason: str
    requires_approval: bool = False

class ToolFirewall:
    def __init__(self, policies: list[ToolPolicy], max_risk: str = "write", total_budget: int = 50):
        self.policies = {p.name: p for p in policies}
        self.max_risk = max_risk; self.total_budget = total_budget
        self.calls: dict[str, int] = {}; self.total = 0; self.log: list[dict] = []
    def check(self, tool: str, arguments: dict | None = None, approved: bool = False) -> Decision:
        arguments = arguments or {}
        def deny(reason): 
            d = Decision(False, reason); self.log.append({"tool": tool, "allowed": False, "reason": reason}); return d
        policy = self.policies.get(tool)
        if policy is None: return deny("tool not in workflow allowlist")
        if RISK_ORDER.get(policy.risk, 99) > RISK_ORDER[self.max_risk]:
            return deny(f"risk tier {policy.risk} exceeds workflow max {self.max_risk}")
        if self.total >= self.total_budget: return deny("total tool-call budget exhausted")
        if self.calls.get(tool, 0) >= policy.max_calls: return deny("per-tool call budget exhausted")
        if policy.allowed_arg_keys is not None and set(arguments) - policy.allowed_arg_keys:
            return deny("unexpected argument keys")
        if sum(len(str(v)) for v in arguments.values()) > policy.max_arg_chars:
            return deny("arguments too large")
        if policy.requires_approval and not approved:
            d = Decision(False, "requires human approval", requires_approval=True)
            self.log.append({"tool": tool, "allowed": False, "reason": d.reason}); return d
        self.calls[tool] = self.calls.get(tool, 0) + 1; self.total += 1
        self.log.append({"tool": tool, "allowed": True, "reason": "ok"})
        return Decision(True, "ok")
