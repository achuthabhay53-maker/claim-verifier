"""API tests: auth, rate limiting, jobs, caching. No network and no model calls."""
import time

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

keys_seen = []
CLAIM = "Virtual reality training improves surgical skills."
RESULT = {"claim": CLAIM, "summary": {"headline": "ok"}, "papers": [], "results": []}


@pytest.fixture(autouse=True)
def env(monkeypatch):
    keys_seen.clear()
    monkeypatch.setenv("API_KEYS", "key-one-123456,key-two-123456")
    monkeypatch.setenv("VERTEX_API_KEY", "vertex-secret")
    monkeypatch.delenv("API_ALLOW_SERVER_GEMINI_KEY", raising=False)
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "100")
    api._jobs.clear(); api._cache.clear(); api._hits.clear()
    calls = []

    def fake_verify(key, claim, **kw):
        calls.append(claim)
        keys_seen.append(key)
        kw["progress"]("Analyzed 1/1 papers", 0.5)
        return dict(RESULT, claim=claim)

    monkeypatch.setattr(api, "verify_claim", fake_verify)
    monkeypatch.setattr(api, "_pool", type("Inline", (), {"submit": lambda self, fn, *a: fn(*a)})())  # run jobs inline
    return calls


@pytest.fixture
def client():
    return TestClient(api.app)


H = {"X-API-Key": "key-one-123456", "X-Gemini-Key": "caller-gemini-key"}


def test_health_is_public_and_hides_secrets(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["callers_must_send_gemini_key"] is True
    assert "vertex-secret" not in str(body) and "key-one" not in str(body)


def test_requests_without_a_valid_key_are_rejected(client):
    assert client.post("/v1/verify", json={"claim": CLAIM}).status_code == 401
    assert client.post("/v1/verify", json={"claim": CLAIM}, headers={"X-API-Key": "nope"}).status_code == 401
    assert client.get("/v1/jobs/abc").status_code == 401


def test_bearer_token_also_works(client):
    r = client.post("/v1/verify", json={"claim": CLAIM}, headers={"Authorization": "Bearer key-two-123456", "X-Gemini-Key": "g"})
    assert r.status_code == 202


def test_api_refuses_everything_when_no_keys_are_configured(client, monkeypatch):
    monkeypatch.delenv("API_KEYS")
    assert client.post("/v1/verify", json={"claim": CLAIM}, headers=H).status_code == 503


def test_callers_must_send_their_own_gemini_key(client):
    only_api_key = {"X-API-Key": "key-one-123456"}
    r = client.post("/v1/verify", json={"claim": CLAIM}, headers=only_api_key)
    assert r.status_code == 400 and "X-Gemini-Key" in r.json()["detail"]
    assert client.post("/v1/search", json={"claim": CLAIM}, headers=only_api_key).status_code == 400
    assert keys_seen == []                                # the server's own key was NOT used as a fallback


def test_server_key_is_used_only_when_explicitly_allowed(client, monkeypatch):
    monkeypatch.setenv("API_ALLOW_SERVER_GEMINI_KEY", "true")
    assert client.get("/health").json()["callers_must_send_gemini_key"] is False
    client.post("/v1/verify", json={"claim": CLAIM}, headers={"X-API-Key": "key-one-123456"})
    assert keys_seen == ["vertex-secret"]


def test_the_callers_gemini_key_is_used_but_never_stored_or_returned(client):
    r = client.post("/v1/verify", json={"claim": CLAIM}, headers=H)
    job = client.get(r.json()["status_url"], headers=H)
    assert keys_seen == ["caller-gemini-key"]
    assert "caller-gemini-key" not in r.text + job.text
    assert not any("caller-gemini-key" in str(v) for v in api._jobs.values())
    assert not any("caller-gemini-key" in str(v) for v in api._cache.values())


def test_cache_is_shared_across_callers_whatever_their_gemini_key(client):
    client.post("/v1/verify", json={"claim": CLAIM}, headers=H)
    other = dict(H, **{"X-Gemini-Key": "someone-elses-key"})
    assert client.post("/v1/verify", json={"claim": CLAIM}, headers=other).json()["cached"] is True


def test_verify_returns_a_job_and_the_result_is_fetchable(client):
    r = client.post("/v1/verify", json={"claim": CLAIM}, headers=H)
    assert r.status_code == 202
    job = client.get(r.json()["status_url"], headers=H).json()
    assert job["status"] == "done" and job["result"]["claim"] == CLAIM and job["progress"] == 1.0


def test_same_claim_is_served_from_cache_unless_disabled(client, env):
    client.post("/v1/verify", json={"claim": CLAIM}, headers=H)
    second = client.post("/v1/verify", json={"claim": CLAIM.lower() + "  "}, headers=H).json()
    assert second["cached"] is True and len(env) == 1
    client.post("/v1/verify", json={"claim": CLAIM, "use_cache": False}, headers=H)
    assert len(env) == 2


def test_jobs_are_private_to_the_key_that_created_them(client):
    job_id = client.post("/v1/verify", json={"claim": CLAIM}, headers=H).json()["job_id"]
    other = client.get(f"/v1/jobs/{job_id}", headers={"X-API-Key": "key-two-123456"})
    assert other.status_code == 404


def test_failed_job_reports_error_without_leaking_secrets(client, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("HTTP 403 for key vertex-secret / caller-gemini-key")

    monkeypatch.setattr(api, "verify_claim", boom)
    job_id = client.post("/v1/verify", json={"claim": CLAIM}, headers=H).json()["job_id"]
    job = client.get(f"/v1/jobs/{job_id}", headers=H).json()
    msg = job["error"]["message"]
    assert job["status"] == "failed" and "vertex-secret" not in msg and "caller-gemini-key" not in msg


def test_rate_limit_returns_429_with_retry_after(client, monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "2")
    body = {"claim": CLAIM, "use_cache": False}
    codes = [client.post("/v1/verify", json=body, headers=H).status_code for _ in range(3)]
    assert codes == [202, 202, 429]
    assert client.post("/v1/verify", json=body, headers=H).headers["retry-after"]
    other = dict(H, **{"X-API-Key": "key-two-123456"})
    assert client.post("/v1/verify", json=body, headers=other).status_code == 202      # limit is per key


def test_polling_has_its_own_higher_limit_so_clients_can_poll_every_few_seconds(client, monkeypatch):
    monkeypatch.setenv("API_RATE_LIMIT_PER_MIN", "2")
    codes = {client.get("/v1/jobs/x", headers=H).status_code for _ in range(30)}
    assert codes == {404}                      # never 429
    monkeypatch.setenv("API_POLL_LIMIT_PER_MIN", "3")
    api._hits.clear()
    assert [client.get("/v1/jobs/x", headers=H).status_code for _ in range(4)] == [404, 404, 404, 429]


def test_server_busy_returns_503(client, monkeypatch):
    monkeypatch.setenv("API_MAX_ACTIVE_JOBS", "1")
    api._jobs["running"] = {"owner": "x", "status": "running", "progress": 0, "message": "", "created": time.time()}
    r = client.post("/v1/verify", json={"claim": CLAIM, "use_cache": False}, headers=H)
    assert r.status_code == 503 and r.headers["retry-after"]


@pytest.mark.parametrize("body", [{"claim": "short"}, {"claim": CLAIM, "limit": 0}, {"claim": CLAIM, "limit": 99}, {}])
def test_bad_input_is_rejected_with_422(client, body):
    assert client.post("/v1/verify", json=body, headers=H).status_code == 422


def test_search_endpoint_returns_papers_and_plan(client, monkeypatch):
    monkeypatch.setattr(api, "plan_and_search", lambda *a, **k: ([{"title": "T"}], [], {"queries": {}}))
    body = client.post("/v1/search", json={"claim": CLAIM}, headers=H).json()
    assert body["papers"] == [{"title": "T"}] and "plan" in body


def test_search_failure_is_a_502_not_a_crash(client, monkeypatch):
    def boom(*a, **k):
        raise ValueError("planner down")

    monkeypatch.setattr(api, "plan_and_search", boom)
    assert client.post("/v1/search", json={"claim": CLAIM}, headers=H).status_code == 502
