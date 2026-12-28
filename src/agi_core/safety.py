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
