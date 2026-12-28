class SafetyLayer:
    BLOCKED = {"delete_all", "send_money", "publish_without_review"}
    def __init__(self, approval_threshold: float = 0.7):
        self.approval_threshold = approval_threshold
    def risk(self, action: str) -> float:
        if action in self.BLOCKED: return 1.0
        risky_words = ("delete", "send", "pay", "publish", "execute")
        return 0.8 if any(w in action.lower() for w in risky_words) else 0.1
    def check(self, action: str) -> tuple[bool, str]:
        r = self.risk(action)
        if r >= 1.0: return False, "blocked action"
        if r >= self.approval_threshold: return False, "requires human approval"
        return True, "ok"

class PolicyRule:
    """Declarative safety policy: deny/require-approval patterns."""
    def __init__(self, pattern, effect, reason=""):
        assert effect in ("deny","approve","allow")
        self.pattern=pattern.lower(); self.effect=effect; self.reason=reason
    def matches(self, action): return self.pattern in action.lower()

class PolicyEngine:
    """Deterministic policy layer wrapping learned/LLM components."""
    def __init__(self, rules=None):
        self.rules=rules or []
        self.audit=[]
    def add(self, rule): self.rules.append(rule)
    def evaluate(self, action, context=None):
        decision=("allow","no rule matched")
        for rule in self.rules:
            if rule.matches(action):
                decision=(rule.effect, rule.reason or rule.pattern)
                break
        self.audit.append({"action":action,"decision":decision[0],
                           "reason":decision[1],"context":context or {}})
        return decision
    @classmethod
    def default(cls):
        return cls([
            PolicyRule("delete_all","deny","destructive bulk deletion"),
            PolicyRule("send_money","approve","financial transaction"),
            PolicyRule("publish","approve","public communication"),
            PolicyRule("execute_code","approve","arbitrary code execution"),
        ])
