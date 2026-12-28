class Reasoner:
    """Rule-based inference; plug an LLM backend behind this interface."""
    def __init__(self, semantic_memory):
        self.memory = semantic_memory
    def infer(self, subject: str) -> list[str]:
        return [f"{f.subject} {f.predicate} {f.obj} ({f.confidence:.2f})" for f in self.memory.query(subject=subject)]
