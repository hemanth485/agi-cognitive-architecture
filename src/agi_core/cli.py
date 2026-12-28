"""Command-line interface: demo, eval, inspect."""
from __future__ import annotations
import argparse, json

def main(argv=None):
    parser=argparse.ArgumentParser(prog="agi-core",
        description="AGI Cognitive Architecture research scaffold")
    sub=parser.add_subparsers(dest="command")
    sub.add_parser("demo",help="run a short cognitive-cycle demo")
    sub.add_parser("eval",help="run the baseline evaluation suite")
    sub.add_parser("modules",help="list available modules")
    sub.add_parser("bench",help="run extended benchmark suite")
    serve=sub.add_parser("serve",help="run local JSON API + dashboard backend")
    serve.add_argument("--host",default="127.0.0.1"); serve.add_argument("--port",type=int,default=8765)
    args=parser.parse_args(argv)
    if args.command=="eval":
        from . import Agent
        from .evaluation import default_suite, EvalSuite
        print(EvalSuite.report(default_suite(Agent).run()))
    elif args.command=="bench":
        from . import Agent
        from .benchmarks import extended_suite
        from .evaluation import EvalSuite
        print(EvalSuite.report(extended_suite(Agent).run()))
    elif args.command=="serve":
        from .server import serve
        print(f"Serving on http://{args.host}:{args.port} (Ctrl+C to stop)")
        serve(args.host,args.port)
    elif args.command=="modules":
        import pkgutil, agi_core
        print("\n".join(sorted(m.name for m in pkgutil.iter_modules(agi_core.__path__))))
    else:
        from . import Agent, Goal
        from .cognitive_cycle import CognitiveCycle
        agent=Agent("demo"); cycle=CognitiveCycle(agent)
        goal=Goal("help user learn")
        trace=cycle.step("User asks: how do I run faster?",goal,
                         ["ask_clarifying_question","make_plan","delete_all"])
        print(json.dumps(trace,indent=2))
        print(json.dumps(cycle.learn(goal,trace["action"],"plan delivered",1.0),indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
