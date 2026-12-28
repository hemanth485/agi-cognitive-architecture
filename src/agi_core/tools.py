"""Tool use: registry, schema validation, sandboxed execution, audit log.

Tools are capabilities the agent may invoke only after a safety check.
Every call is logged with arguments and outcome (inspectability).
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field

@dataclass
class Tool:
    name: str
    description: str
    func: object
    required_args: tuple = ()
    risk: float = 0.1
    def validate(self, args: dict):
        missing=[a for a in self.required_args if a not in args]
        return (not missing, missing)

@dataclass
class ToolCall:
    tool: str; args: dict; ok: bool; result: object = None
    error: str = ""; timestamp: float = field(default_factory=time.time)

class ToolRegistry:
    def __init__(self, safety=None):
        self.tools={}; self.log=[]; self.safety=safety
    def register(self, tool: Tool): self.tools[tool.name]=tool
    def describe(self):
        return [{"name":t.name,"description":t.description,
                 "required_args":list(t.required_args),"risk":t.risk}
                for t in self.tools.values()]
    def call(self, name, args=None, approved=False):
        args=args or {}
        tool=self.tools.get(name)
        if tool is None:
            call=ToolCall(name,args,False,error="unknown tool"); self.log.append(call); return call
        ok,missing=tool.validate(args)
        if not ok:
            call=ToolCall(name,args,False,error=f"missing args: {missing}")
            self.log.append(call); return call
        if tool.risk>=0.7 and not approved:
            call=ToolCall(name,args,False,error="requires human approval")
            self.log.append(call); return call
        if self.safety is not None:
            allowed,reason=self.safety.check(name)
            if not allowed and not approved:
                call=ToolCall(name,args,False,error=reason); self.log.append(call); return call
        try:
            result=tool.func(**args)
            call=ToolCall(name,args,True,result=result)
        except Exception as e:  # tool errors are data, not crashes
            call=ToolCall(name,args,False,error=f"{type(e).__name__}: {e}")
        self.log.append(call); return call

def default_tools(registry: ToolRegistry):
    registry.register(Tool("calculator","Evaluate a simple arithmetic expression safely",
        lambda expression: _safe_eval(expression), ("expression",), risk=0.1))
    registry.register(Tool("echo","Return text unchanged", lambda text: text, ("text",)))
    return registry

def _safe_eval(expression: str):
    import ast, operator
    ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
         ast.Div:operator.truediv,ast.Pow:operator.pow,ast.USub:operator.neg}
    def ev(node):
        if isinstance(node, ast.Expression): return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value,(int,float)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.operand))
        raise ValueError("unsupported expression")
    return ev(ast.parse(expression, mode="eval"))
