import pytest

from ratai import ARTIFACT

pytestmark = pytest.mark.skipif(not ARTIFACT.exists(), reason="run python -m scripts.train first")
LONG = "Most teams think more dashboards mean better decisions, but that is rarely true. " * 6


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from ratai.server import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_score_schema(client):
    body = client.post("/score", json={"text": LONG}).json()
    assert body["verdict"] in {"likely_ai", "uncertain", "likely_human"}
    assert 0 <= body["p_ai"] <= 1 and body["reasons"] and body["latency_ms"] > 0


def test_short_text(client):
    assert client.post("/score", json={"text": "Excited to share my new role!"}).json()["verdict"] == "too_short"


def test_empty_text_rejected(client):
    assert client.post("/score", json={"text": ""}).status_code == 422


def test_demo_page(client):
    r = client.get("/demo")
    assert r.status_code == 200 and "feed-shared-update-v2__description" in r.text


def test_cors_allows_extension_only(client):
    h = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
    ext = "chrome-extension://afalaooaohjeopjnffhdeccphnpgmgap"
    assert client.options("/score", headers={**h, "Origin": ext}).headers["access-control-allow-origin"] == ext
    assert "access-control-allow-origin" not in client.options("/score", headers={**h, "Origin": "https://evil.example"}).headers
