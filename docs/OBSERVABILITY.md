# Observability

`agi_core.tracing.Tracer` records spans (agent/model/tool/memory/policy), redacts secrets, and maintains a hash-chained audit trail for side effects. Dashboard data can be exported from `Tracer.summary()` and benchmark `results.json`. Capture decision summaries, not private chain-of-thought or credentials.
