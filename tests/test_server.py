from agi_core.server import App

def test_health_and_modules():
    app = App(); status, body = app.handle("GET", "/health", None)
    assert status == 200 and body["status"] == "ok"
    status, body = app.handle("GET", "/modules", None)
    assert "hybrid_retrieval" in body["modules"]

def test_documents_and_query():
    app = App()
    assert app.handle("POST", "/documents", {"id": "a", "text": "VO2 max interval training"})[0] == 201
    status, body = app.handle("POST", "/rag/query", {"query": "VO2 max", "k": 1})
    assert status == 200 and body["hits"][0]["id"] == "a"
    assert app.handle("GET", "/nope", None)[0] == 404
