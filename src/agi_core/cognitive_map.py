"""Structure-content factorisation (TEM-inspired): relational structure
separate from sensory content, enabling transfer across contents.
"""
class CognitiveMap:
    def __init__(self):
        self.structure: dict[tuple[str,str], str] = {}  # (place, action)->place
        self.content: dict[str, str] = {}  # place -> observed content
    def observe(self, place: str, content: str, action: str | None = None, next_place: str | None = None):
        self.content[place] = content
        if action and next_place: self.structure[(place, action)] = next_place
    def predict_place(self, place: str, action: str) -> str | None:
        return self.structure.get((place, action))
    def transfer(self, new_content: dict[str,str]) -> dict[str,str]:
        """Same structure, new contents: map places to new observations."""
        return {place: new_content.get(place, old) for place, old in self.content.items()}
