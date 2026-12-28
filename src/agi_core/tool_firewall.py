"""Tool firewall: LLM proposes, policy decides.

Defence against prompt injection / excessive agency: allowlists per
workflow, risk tiers, argument validation, budgets, approval gates.
The model never executes anything directly.

Configuration errors (unknown risk tier, duplicate tool names, negative
budgets) raise ``ValueError`` at construction rather than failing --
or worse, silently downgrading a policy -- at call time.  At call time
the firewall always fails closed: malformed arguments are denied, never
an exception, and a denial never consumes budget.
"""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass

RISK_ORDER = {"read": 0, "write": 1, "external": 2, "destructive": 3}

@dataclass
class ToolPolicy:
    name: str
    risk: str = "read"
    max_calls: int = 20
    requires_approval: bool = False
    allowed_arg_keys: set[str] | None = None
    max_arg_chars: int = 4000
    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("tool policy name must be a non-empty string")
        if self.risk not in RISK_ORDER:
            raise ValueError(f"risk must be one of {sorted(RISK_ORDER)}, "
                             f"got {self.risk!r}")
        if self.max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        if self.max_arg_chars < 0:
            raise ValueError("max_arg_chars must be >= 0")
        if self.allowed_arg_keys is not None:
            self.allowed_arg_keys = set(self.allowed_arg_keys)

@dataclass
class Decision:
    allowed: bool
    reason: str
    requires_approval: bool = False

class ToolFirewall:
    def __init__(self, policies: list[ToolPolicy],
                 max_risk: str = "write", total_budget: int = 50) -> None:
        if max_risk not in RISK_ORDER:
            raise ValueError(f"max_risk must be one of {sorted(RISK_ORDER)}, "
                             f"got {max_risk!r}")
        if total_budget < 0:
            raise ValueError("total_budget must be >= 0")
        self.policies: dict[str, ToolPolicy] = {}
        for policy in policies:
            if policy.name in self.policies:
                # Last-wins would let a duplicate silently replace e.g.
                # a destructive policy with a read one.
                raise ValueError(f"duplicate tool policy: {policy.name!r}")
            self.policies[policy.name] = policy
        self.max_risk = max_risk; self.total_budget = total_budget
        self.calls: dict[str, int] = {}; self.total = 0; self.log: list[dict] = []
    def check(self, tool: str, arguments: dict | None = None,
              approved: bool = False) -> Decision:
        def deny(reason: str) -> Decision:
            d = Decision(False, reason)
            self.log.append({"tool": tool, "allowed": False,
                             "reason": reason})
            return d
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return deny("arguments must be a mapping")
        policy = self.policies.get(tool)
        if policy is None: return deny("tool not in workflow allowlist")
        if RISK_ORDER.get(policy.risk, 99) > RISK_ORDER[self.max_risk]:
            return deny(f"risk tier {policy.risk} exceeds "
                        f"workflow max {self.max_risk}")
        if self.total >= self.total_budget: return deny("total tool-call budget exhausted")
        if self.calls.get(tool, 0) >= policy.max_calls:
            return deny("per-tool call budget exhausted")
        if policy.allowed_arg_keys is not None and set(arguments) - policy.allowed_arg_keys:
            return deny("unexpected argument keys")
        # Keys count toward the cap too, not just values.
        if sum(len(str(k)) + len(str(v)) for k, v in arguments.items()) > policy.max_arg_chars:
            return deny("arguments too large")
        # Approval must be exactly True: a truthy string/number arriving
        # from model-produced JSON is not human approval.
        if policy.requires_approval and approved is not True:
            d = Decision(False, "requires human approval", requires_approval=True)
            self.log.append({"tool": tool, "allowed": False, "reason": d.reason}); return d
        self.calls[tool] = self.calls.get(tool, 0) + 1; self.total += 1
        self.log.append({"tool": tool, "allowed": True, "reason": "ok"})
        return Decision(True, "ok")
