"""Perception: normalise raw inputs into typed, salience-scored percepts.

Inspired by predictive processing: a percept carries a prediction error
(how surprising it is relative to expectation) which drives attention.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

@dataclass
class Observation:
    raw: str
    modality: str = "text"
    features: dict = field(default_factory=dict)
    salience: float = 0.5
    prediction_error: float = 0.0

class TextPerceptor:
    """Extract simple features (entities, numbers, questions, urgency)."""
    URGENT = {"urgent","now","immediately","danger","help","error","failed"}
    def perceive(self, text: str, expected: str | None = None) -> Observation:
        words = re.findall(r"[A-Za-z0-9']+", text.lower())
        numbers = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]
        entities = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b", text)
        salience = 0.3
        if "?" in text: salience += 0.2
        if self.URGENT & set(words): salience += 0.3
        if numbers: salience += 0.1
        err = 0.0
        if expected is not None:
            exp = set(expected.lower().split()); got = set(words)
            err = 1.0 - (len(exp & got) / max(1, len(exp | got)))
            salience = min(1.0, salience + err * 0.3)
        return Observation(text, "text",
            {"words": words, "numbers": numbers, "entities": entities,
             "is_question": "?" in text, "length": len(words)},
            min(1.0, salience), err)

class MultiModalPerceptor:
    def __init__(self):
        self.text = TextPerceptor()
    def perceive(self, payload) -> Observation:
        if isinstance(payload, str): return self.text.perceive(payload)
        if isinstance(payload, dict):
            modality = payload.get("modality", "structured")
            return Observation(str(payload.get("content","")), modality,
                               dict(payload), float(payload.get("salience", 0.5)))
        return Observation(str(payload), "unknown", {}, 0.4)
