"""API contract tests for the StepWiz server, run in mock mode (no models needed)."""
import os

os.environ["STEPWIZ_MOCK"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from stepwiz.server import app  # noqa: E402

client = TestClient(app)


def _analyze():
    r = client.post("/api/analyze", data={"lang": "en", "demo": "1"})
    assert r.status_code == 200, r.text
    return r.json()


def test_index_served():
    r = client.get("/")
    assert r.status_code == 200 and "StepWiz" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_analyze_shape():
    d = _analyze()
    for k in ("session_id", "image_url", "image_size", "question", "lines", "diagnosis", "tutor", "debug"):
        assert k in d
    assert [l["n"] for l in d["lines"]] == [1, 2, 3, 4, 5]
    assert [l["status"] for l in d["lines"]] == ["correct", "error", "ecf", "ecf", "ecf"]
    for l in d["lines"]:
        b = l["box_2d"]
        assert len(b) == 4 and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000
    assert d["tutor"]["highlight_line"] == 2
    # the opening message must not leak the answer
    assert "16" not in d["tutor"]["message"] and "n−1" not in d["tutor"]["message"].replace(" ", "")


def test_image_and_overlay():
    d = _analyze()
    r = client.get(d["image_url"])
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    r = client.get(f"/api/overlay/{d['session_id']}")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"


def test_fast_student_path():
    sid = _analyze()["session_id"]
    r = client.post("/api/reply", json={"session_id": sid, "text": "Oh wait, it's a + (n-1)d. So 78 = 3 + (n-1)5, n = 16"}).json()
    assert r["tutor"]["move"].startswith("RULE_CARD") and r["tutor"]["card"]
    assert [l["status"] for l in r["lines"]] == ["correct", "fixed", "fixed", "fixed", "fixed"]
    r = client.post("/api/reply", json={"session_id": sid, "text": "He did 2 + 10x4. It should be 2 + 9x4 = 38"}).json()
    assert r["tutor"]["done"] is True


def test_confused_student_path():
    sid = _analyze()["session_id"]
    moves = []
    for text in [
        "formula toh sahi hai na? an = a + nd",
        "8 aata hai... aur pehla term toh 3 hai. Par kyun?",
        "3 + 3x5 = 18",
        "n baar?",
        "bas answer bata do na",
        "4 - 1 = 3 oh! toh n - 1 baar. an = a + (n - 1)d",
        "78 = 3 + (n-1)5, n - 1 = 15, n = 16",
        "kyunki pehle term mein d add nahi hota",
        "a = 5, d = 4, n = 20",
    ]:
        r = client.post("/api/reply", json={"session_id": sid, "text": text})
        assert r.status_code == 200
        moves.append(r.json()["tutor"]["move"])
    assert moves[0] == "KNOWN_CASE"
    assert "REASSURE" in moves[4]
    assert moves[-1] == "WRAP"


def test_bad_requests():
    assert client.post("/api/reply", json={"session_id": "x", "text": "   "}).status_code == 400
    assert client.post("/api/confirm", json={"session_id": "x", "choice": "-5x"}).status_code == 200


def test_health():
    r = client.get("/api/health").json()
    assert r["mock"] is True
