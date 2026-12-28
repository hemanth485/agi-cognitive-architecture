"""Language: intent parsing, dialogue state, simple generation."""
from __future__ import annotations
import re
from dataclasses import dataclass, field

INTENTS = {
    "greeting": r"\b(hi|hello|hey|namaste)\b",
    "question": r"\?|\b(what|why|how|when|where|who)\b",
    "request": r"\b(please|can you|could you|make|create|find|get)\b",
    "farewell": r"\b(bye|goodbye|see you)\b",
    "thanks": r"\b(thank|thanks)\b",
    "goal": r"\b(i want|i need|my goal|i will)\b",
}

def parse_intent(text: str) -> str:
    low=text.lower()
    for intent,pattern in INTENTS.items():
        if re.search(pattern, low): return intent
    return "statement"

@dataclass
class DialogueState:
    turns: list = field(default_factory=list)
    slots: dict = field(default_factory=dict)
    def add(self, speaker, text):
        self.turns.append({"speaker":speaker,"text":text,"intent":parse_intent(text)})
    def last_intent(self):
        return self.turns[-1]["intent"] if self.turns else None
    def context(self, k=5):
        return "\n".join(f"{t['speaker']}: {t['text']}" for t in self.turns[-k:])

def summarise(texts: list, max_sentences=2) -> str:
    """Extractive summary: sentences scored by word frequency."""
    sentences=[]
    for t in texts: sentences += [s.strip() for s in re.split(r"(?<=[.!?])\s+", t) if s.strip()]
    if not sentences: return ""
    freq={}
    for s in sentences:
        for w in re.findall(r"[a-z]+", s.lower()): freq[w]=freq.get(w,0)+1
    scored=sorted(sentences, key=lambda s:-sum(freq.get(w,0) for w in re.findall(r"[a-z]+",s.lower())))
    chosen=scored[:max_sentences]
    return " ".join(s for s in sentences if s in chosen)
