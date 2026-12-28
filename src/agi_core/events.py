"""Event bus: decoupled communication between cognitive modules."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, field
import time

@dataclass
class Event:
    type: str
    payload: dict = field(default_factory=dict)
    source: str = "agent"
    timestamp: float = field(default_factory=time.time)

class EventBus:
    def __init__(self):
        self.subscribers = defaultdict(list)
        self.log: list[Event] = []
    def subscribe(self, event_type: str, handler) -> None:
        self.subscribers[event_type].append(handler)
    def publish(self, event: Event) -> list:
        self.log.append(event)
        results = []
        for handler in self.subscribers.get(event.type, []) + self.subscribers.get("*", []):
            results.append(handler(event))
        return results
    def recent(self, event_type: str | None = None, k: int = 10) -> list[Event]:
        evts = [e for e in self.log if event_type is None or e.type == event_type]
        return evts[-k:]
