"""Independent verification: generator != verifier (MAST lesson)."""
from dataclasses import dataclass

@dataclass
class Verdict:
    accepted: bool; reasons: list[str]; confidence: float

class Verifier:
    def __init__(self, min_confidence: float = 0.6):
        self.min_confidence = min_confidence
    def verify(self, claim: str, evidence: list[str], confidence: float) -> Verdict:
        reasons = []
        if not evidence: reasons.append("no evidence")
        if confidence < self.min_confidence: reasons.append("low confidence")
        if any(w in claim.lower() for w in ("guaranteed", "always", "agi achieved")) and confidence < 0.99:
            reasons.append("overclaim")
        return Verdict(not reasons, reasons or ["ok"], confidence)
