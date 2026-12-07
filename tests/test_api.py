def test_health_reports_index_size_and_llm_status(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0
    assert body["llm_enabled"] is False


def test_ask_returns_answer_with_sources(client):
    r = client.post("/ask", json={"question": "How long should a password be?"})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "extractive"
    assert "14 characters" in body["answer"]
    assert body["sources"][0]["source"] == "it_security.en"


def test_arabic_question_over_the_api(client):
    r = client.post("/ask", json={"question": "كم مدة فترة الاختبار؟"})
    assert r.status_code == 200
    assert r.json()["sources"][0]["source"] == "onboarding.ar"


def test_out_of_scope_question_abstains(client):
    body = client.post("/ask", json={"question": "How do I cook rice?"}).json()
    assert body["mode"] == "abstain" and body["sources"] == []


def test_top_k_controls_number_of_sources(client):
    body = client.post("/ask", json={"question": "annual leave days", "top_k": 5}).json()
    assert len(body["sources"]) == 5


def test_invalid_requests_are_rejected(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "top_k": 99}).status_code == 422


def test_home_page_is_served_and_calls_the_api(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/ask" in r.text and "/health" in r.text
