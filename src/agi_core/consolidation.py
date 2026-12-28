"""Consolidation: prioritised interleaved replay (CLS logic).

Fast episodic -> slow semantic, limiting interference. Offline phase is an
engineering schedule, not a consciousness claim.
"""
import random
from dataclasses import dataclass

@dataclass
class ReplayItem:
    content: str; surprise: float; age: int = 0; rehearsals: int = 0
    @property
    def priority(self) -> float:
        return self.surprise / (1 + self.rehearsals) + 0.01 * self.age

class Consolidator:
    def __init__(self, seed: int = 0):
        self.buffer: list[ReplayItem] = []; self.rng = random.Random(seed)
    def add(self, content: str, surprise: float) -> None:
        self.buffer.append(ReplayItem(content, max(0.0, surprise)))
    def sleep(self, semantic_memory, batch: int = 10) -> list[str]:
        """Replay highest-priority items interleaved with random old items."""
        if not self.buffer: return []
        ranked = sorted(self.buffer, key=lambda x: -x.priority)
        chosen = ranked[: max(1, batch // 2)]
        rest = [i for i in self.buffer if i not in chosen]
        self.rng.shuffle(rest); chosen += rest[: batch - len(chosen)]
        replayed = []
        for item in chosen:
            item.rehearsals += 1; replayed.append(item.content)
            # semantic_memory may be SemanticMemory with Fact, or a set/dict
            try:
                from .memory import Fact
                semantic_memory.add(Fact(item.content, "consolidated", "true", confidence=0.7, source="replay"))
            except Exception:
                try: semantic_memory.add(item.content)
                except Exception: pass
        for item in self.buffer: item.age += 1
        return replayed
