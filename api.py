"""HTTP API for the evidence checker, so other apps (on other machines) can use it.

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
Docs: http://<host>:8000/docs

Every endpoint except /health needs an API key in the `X-API-Key` header (or `Authorization: Bearer <key>`).
Set the allowed keys in API_KEYS (comma separated). With no keys configured the API refuses all requests.
Callers also send their OWN Gemini (Vertex AI) key in `X-Gemini-Key`, so their usage is billed to them.
A full check takes about a minute, so /v1/verify starts a job and you poll /v1/jobs/{id}.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

import find_papers as fp           # also loads .env and sets up logging
from evidence import DEFAULT_MODEL, plan_and_search
from verify import verify_claim

log = logging.getLogger("research")


# ---- configuration (read at call time so tests and restarts pick up changes) -----------------------------------

def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def allowed_keys() -> list[str]:
    return [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]


def vertex_key() -> str | None:
    """The server's own Gemini key. Used only when API_ALLOW_SERVER_GEMINI_KEY=true (off by default)."""
    return (os.environ.get("VERTEX_API_KEY") or "").strip() or None


def server_key_allowed() -> bool:
    return (os.environ.get("API_ALLOW_SERVER_GEMINI_KEY") or "").strip().lower() in ("1", "true", "yes")


def model_name() -> str:
    return (os.environ.get("GEMINI_MODEL") or "").strip() or DEFAULT_MODEL


RATE_LIMIT_PER_MIN = lambda: _int_env("API_RATE_LIMIT_PER_MIN", 10)        # starting a check or search (costs money)
POLL_LIMIT_PER_MIN = lambda: _int_env("API_POLL_LIMIT_PER_MIN", 120)       # reading a job's status (free)
MAX_ACTIVE_JOBS = lambda: _int_env("API_MAX_ACTIVE_JOBS", 20)
CACHE_TTL_S = lambda: _int_env("API_CACHE_TTL_HOURS", 24) * 3600
JOB_TTL_S = lambda: _int_env("API_JOB_TTL_MINUTES", 60) * 60


# ---- auth + rate limit ---------------------------------------------------------------------------------------

def _fingerprint(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:16]


_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def _identify(x_api_key: str | None, authorization: str | None, bucket: str, limit: int) -> str:
    """Check the API key and apply a per-key, per-bucket rate limit. Returns a fingerprint of the key."""
    keys = allowed_keys()
    if not keys:
        raise HTTPException(503, "The API has no keys configured (set API_KEYS on the server).")
    supplied = x_api_key or (authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else "")
    if not supplied or not any(hmac.compare_digest(supplied.encode(), k.encode()) for k in keys):
        raise HTTPException(401, "Missing or invalid API key.", headers={"WWW-Authenticate": "ApiKey"})
    who = _fingerprint(supplied)
    now = time.time()
    with _hits_lock:
        window = _hits[f"{who}:{bucket}"]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= limit:
            retry = max(1, int(60 - (now - window[0])))
            raise HTTPException(429, f"Rate limit of {limit} requests/minute exceeded.", headers={"Retry-After": str(retry)})
        window.append(now)
    return who


def authenticate(x_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> str:
    """For endpoints that start work (and spend Gemini quota): strict limit."""
    return _identify(x_api_key, authorization, "work", RATE_LIMIT_PER_MIN())


def authenticate_poll(x_api_key: str | None = Header(default=None), authorization: str | None = Header(default=None)) -> str:
    """For reading job status: a much higher limit so clients can poll every few seconds."""
    return _identify(x_api_key, authorization, "poll", POLL_LIMIT_PER_MIN())


def gemini_key(x_gemini_key: str | None = Header(default=None)) -> str:
    """Each caller pays for their own Gemini usage: their Vertex key comes in the X-Gemini-Key header.
    It is used for that request only; it is never stored, cached, logged or returned."""
    supplied = (x_gemini_key or "").strip()
    if supplied:
        return supplied
    if server_key_allowed() and vertex_key():
        return vertex_key()
    raise HTTPException(400, "Send your own Gemini (Vertex AI) API key in the X-Gemini-Key header.")


# ---- schemas ---------------------------------------------------------------------------------------------------

class VerifyRequest(BaseModel):
    claim: str = Field(min_length=10, max_length=1000, description="The claim to check, as one sentence.")
    limit: int = Field(15, ge=1, le=30, description="Results per source.")
    deeper: bool = Field(True, description="Run a second outcome-targeted search if the evidence level is too low.")
    enrich: bool = Field(True, description="Add citation counts (Semantic Scholar).")
    use_cache: bool = Field(True, description="Reuse a result for the same claim from the last 24 hours.")


class SearchRequest(BaseModel):
    claim: str = Field(min_length=10, max_length=1000)
    limit: int = Field(15, ge=1, le=30)
    enrich: bool = True


# ---- jobs --------------------------------------------------------------------------------------------------------

_jobs: dict[str, dict] = {}
_cache: dict[str, tuple[float, dict]] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=max(1, _int_env("API_WORKERS", 2)))


def _scrub(text: str, *extra: str) -> str:
    for secret in (vertex_key(), *allowed_keys(), *extra):
        if secret:
            text = text.replace(secret, "***")
    return text


def _cache_key(req: VerifyRequest, model: str) -> str:
    raw = f"{' '.join(req.claim.lower().split())}|{req.limit}|{req.deeper}|{req.enrich}|{model}"
    return hashlib.sha256(raw.encode()).hexdigest()


def _purge() -> None:
    now = time.time()
    for job_id in [j for j, v in _jobs.items() if v["status"] in ("done", "failed") and now - v["finished"] > JOB_TTL_S()]:
        del _jobs[job_id]
    for key in [k for k, (exp, _) in _cache.items() if exp < now]:
        del _cache[key]


def _run_job(job_id: str, req: VerifyRequest, model: str, cache_key: str, gem_key: str) -> None:
    """gem_key lives only in this call's arguments, never in the job record or the cache."""
    job = _jobs[job_id]

    def progress(message: str, fraction: float) -> None:
        job.update(message=message, progress=round(fraction, 2))

    job.update(status="running", message="Starting")
    try:
        result = verify_claim(gem_key, req.claim, limit=req.limit, model=model, enrich=req.enrich,
                              deeper=req.deeper, progress=progress)
        with _lock:
            _cache[cache_key] = (time.time() + CACHE_TTL_S(), result)
        job.update(status="done", result=result, progress=1.0, message="Done", finished=time.time())
    except Exception as e:
        log.exception("Verify job %s failed", job_id)
        job.update(status="failed", finished=time.time(), message="Failed",
                   error={"type": e.__class__.__name__, "message": _scrub(str(e), gem_key)[:500]})


def _public(job_id: str, job: dict) -> dict:
    body = {"job_id": job_id, "status": job["status"], "progress": job["progress"], "message": job["message"],
            "cached": job.get("cached", False)}
    if job["status"] == "done":
        body["result"] = job["result"]
    if job["status"] == "failed":
        body["error"] = job["error"]
    return body


# ---- app ----------------------------------------------------------------------------------------------------------

app = FastAPI(title="Research evidence API", version="1.0.0",
              description="Find papers (PubMed / Semantic Scholar) and judge whether they support a claim.")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "api_keys_configured": bool(allowed_keys()),
            "callers_must_send_gemini_key": not (server_key_allowed() and vertex_key()), "model": model_name()}


@app.post("/v1/search")
def search(req: SearchRequest, _who: str = Depends(authenticate), key: str = Depends(gemini_key)) -> dict:
    """Find papers for a claim (builds the keyword query with Gemini). Does not judge the papers."""
    medical = fp.is_medical(req.claim)
    try:
        papers, errors, plan = plan_and_search(key, model_name(), req.claim, req.limit, medical, req.enrich)
    except Exception as e:
        log.exception("Search failed")
        raise HTTPException(502, f"Search failed: {e.__class__.__name__}: {_scrub(str(e), key)[:300]}")
    return {"claim": req.claim, "medical_routing": medical, "plan": plan, "errors": errors, "papers": papers}


@app.post("/v1/verify", status_code=202)
def verify(req: VerifyRequest, who: str = Depends(authenticate), key: str = Depends(gemini_key)) -> dict:
    """Start a full check (search + judge every paper). Returns a job id; poll GET /v1/jobs/{job_id}.
    Send your own Gemini key in X-Gemini-Key; the cache key never includes it."""
    model = model_name()
    cache_key = _cache_key(req, model)
    with _lock:
        _purge()
        job_id = uuid.uuid4().hex
        hit = _cache.get(cache_key) if req.use_cache else None
        if hit:
            _jobs[job_id] = {"owner": who, "status": "done", "progress": 1.0, "message": "Done (cached)",
                             "result": hit[1], "cached": True, "finished": time.time()}
            return {"job_id": job_id, "status": "done", "cached": True, "status_url": f"/v1/jobs/{job_id}"}
        active = sum(1 for j in _jobs.values() if j["status"] in ("queued", "running"))
        if active >= MAX_ACTIVE_JOBS():
            raise HTTPException(503, "The server is busy. Try again shortly.", headers={"Retry-After": "30"})
        _jobs[job_id] = {"owner": who, "status": "queued", "progress": 0.0, "message": "Queued", "created": time.time()}
    _pool.submit(_run_job, job_id, req, model, cache_key, key)
    return {"job_id": job_id, "status": "queued", "cached": False, "status_url": f"/v1/jobs/{job_id}"}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str, who: str = Depends(authenticate_poll)) -> dict:
    job = _jobs.get(job_id)
    if job is None or job["owner"] != who:          # another caller's job looks the same as a missing one
        raise HTTPException(404, "Job not found (it may have expired).")
    return _public(job_id, job)
