"""LLM backend interface: pluggable, provider-agnostic, testable offline.

The scaffold never hard-depends on a vendor SDK. A backend implements
complete(prompt) -> str. EchoBackend/MockBackend support tests and demos;
an HTTP backend can be added by users with their own API key.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass
class LLMResponse:
    text: str
    model: str = "mock"
    tokens_used: int = 0

class LLMBackend:
    name="base"
    def complete(self, prompt: str, system: str = "") -> LLMResponse:
        raise NotImplementedError

class MockBackend(LLMBackend):
    """Deterministic backend: returns canned responses by keyword match."""
    name="mock"
    def __init__(self, responses=None, default="I don't know yet."):
        self.responses=responses or {}; self.default=default; self.calls=[]
    def complete(self, prompt, system=""):
        self.calls.append((system,prompt))
        for key,text in self.responses.items():
            if key.lower() in prompt.lower():
                return LLMResponse(text, self.name, len(prompt.split()))
        return LLMResponse(self.default, self.name, len(prompt.split()))

class EchoBackend(LLMBackend):
    name="echo"
    def complete(self, prompt, system=""):
        return LLMResponse(prompt.strip(), self.name, len(prompt.split()))

class ReActLoop:
    """ReAct (Yao et al., 2023): interleave Thought / Action / Observation.

    The backend proposes 'Action: tool(args)' lines; the registry executes
    them; observations are fed back until 'Final:' or max steps.
    """
    def __init__(self, backend, registry, max_steps=6):
        self.backend=backend; self.registry=registry; self.max_steps=max_steps
    def run(self, task: str):
        trace=[]; context=f"Task: {task}\n"
        for step in range(self.max_steps):
            out=self.backend.complete(context+"Thought:").text.strip()
            trace.append({"thought":out})
            if out.startswith("Final:"):
                return {"answer":out[6:].strip(),"trace":trace,"steps":step+1}
            if out.startswith("Action:"):
                spec=out[7:].strip()
                name=spec.split("(")[0].strip()
                arg=spec[spec.find("(")+1:spec.rfind(")")] if "(" in spec else ""
                tool=self.registry.tools.get(name)
                args={}
                if tool and tool.required_args:
                    args={tool.required_args[0]: arg.strip().strip("'\"")}
                call=self.registry.call(name,args)
                obs=str(call.result if call.ok else call.error)
                trace[-1].update({"action":name,"observation":obs})
                context+=f"Thought: {out}\nObservation: {obs}\n"
            else:
                context+=f"Thought: {out}\n"
        return {"answer":None,"trace":trace,"steps":self.max_steps}
