# Using the Evidence API

This guide is for developers who want to call the Claim Evidence API from their own project, on any machine.
Send it a research claim; it finds papers (PubMed / Semantic Scholar) and judges whether each one supports the claim.

## 1. What you need

| Item | Where it comes from |
|---|---|
| **Base URL**, e.g. `https://evidence.example.com` | The person who runs the server |
| **`X-API-Key`** | A password the server owner creates for you |
| **`X-Gemini-Key`** | Your **own** Gemini (Vertex AI) API key. Your usage is billed to you. |

Send both keys as HTTP headers on every request. Always use an `https://` URL: your Gemini key travels in a header.
Your Gemini key is used for your job only. It is never stored, cached, logged or returned.

Quick check that the server is reachable (no keys needed):

```bash
curl https://evidence.example.com/health
```

Interactive docs, where you can try every call in a browser, are at `<base URL>/docs`.

## 2. How a check works

A full check takes about a minute, so it is asynchronous:

1. `POST /v1/verify` returns a `job_id` straight away.
2. `GET /v1/jobs/{job_id}` every few seconds until `status` is `done` (or `failed`).
3. Read `result` from the final response.

## 3. Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | No keys needed. Shows whether the server is up and configured. |
| `POST /v1/search` | `{claim, limit}`. Returns the papers and how the search query was built. No judging. Quick. |
| `POST /v1/verify` | `{claim, limit, deeper, enrich, use_cache}`. Starts a full check and returns `{job_id, status_url}`. |
| `GET /v1/jobs/{job_id}` | Returns `status` (`queued`, `running`, `done`, `failed`), `progress` (0 to 1), then `result` or `error`. |

Request fields for `/v1/verify`:

| Field | Default | Meaning |
|---|---|---|
| `claim` | required | One sentence, 10 to 1000 characters |
| `limit` | 15 | Results per source (1 to 30) |
| `deeper` | true | Run a second, outcome-targeted search if the evidence level is too low |
| `enrich` | true | Add citation counts |
| `use_cache` | true | Reuse a result for the same claim from the last 24 hours |

## 4. Examples

### curl

```bash
BASE=https://evidence.example.com
curl -X POST $BASE/v1/verify \
  -H "X-API-Key: YOUR_API_KEY" -H "X-Gemini-Key: YOUR_GEMINI_KEY" \
  -H "Content-Type: application/json" \
  -d '{"claim": "Virtual reality training improves surgical skills."}'
# -> {"job_id": "abc123...", "status": "queued", "status_url": "/v1/jobs/abc123..."}

curl $BASE/v1/jobs/abc123... -H "X-API-Key: YOUR_API_KEY"
```

### Python

```python
import time, requests

BASE = "https://evidence.example.com"
HEADERS = {"X-API-Key": "YOUR_API_KEY", "X-Gemini-Key": "YOUR_GEMINI_KEY"}

def check_claim(claim: str, timeout_s: int = 300) -> dict:
    r = requests.post(f"{BASE}/v1/verify", headers=HEADERS, json={"claim": claim}, timeout=30)
    r.raise_for_status()
    status_url = r.json()["status_url"]
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        job = requests.get(BASE + status_url, headers=HEADERS, timeout=30).json()
        if job["status"] == "done":
            return job["result"]
        if job["status"] == "failed":
            raise RuntimeError(job["error"]["message"])
        time.sleep(5)
    raise TimeoutError("The check did not finish in time")

result = check_claim("Virtual reality training improves surgical skills.")
print(result["summary"]["headline"])
for item in result["results"]:
    paper = result["papers"][item["index"]]
    print(item["label"], "|", paper["title"])
```

### JavaScript / Node 18+

```js
const BASE = "https://evidence.example.com";
const headers = { "X-API-Key": "YOUR_API_KEY", "X-Gemini-Key": "YOUR_GEMINI_KEY", "Content-Type": "application/json" };

async function checkClaim(claim) {
  const start = await fetch(`${BASE}/v1/verify`, { method: "POST", headers, body: JSON.stringify({ claim }) });
  if (!start.ok) throw new Error(`${start.status} ${await start.text()}`);
  const { status_url } = await start.json();
  for (;;) {
    const job = await (await fetch(BASE + status_url, { headers })).json();
    if (job.status === "done") return job.result;
    if (job.status === "failed") throw new Error(job.error.message);
    await new Promise(r => setTimeout(r, 5000));
  }
}
```

## 5. What the result contains

- `summary.headline`: one-line verdict, for example "2 paper(s) give direct, moderate-to-strong support..."
- `summary`: label counts and whether the answer is thin (too few papers checked).
- `claim_info`: the claim split into intervention, comparator, outcome and population, plus the outcome level it needs.
- `papers`: title, abstract, year, authors, venue, citations, DOI, PMID, URL. Each has an `index`.
- `results`: one entry per judged paper, matched to `papers` by `index`: `label`, strength, study design, sample size, reasons, verified quotes.
- `warnings`: for example "Only 5 paper(s) were checked; treat the answer as inconclusive."

Labels: `SUPPORTS`, `PARTIALLY_SUPPORTS`, `CONTRADICTS`, `MIXED`, `INSUFFICIENT_EVIDENCE`, `IRRELEVANT` (see the main README).
Papers are judged from abstracts only, so treat the output as decision support for a human reviewer.

## 6. Errors

| Status | Meaning | What to do |
|---|---|---|
| 400 | `X-Gemini-Key` missing | Send your own Gemini key |
| 401 | Missing or wrong `X-API-Key` | Check the key with the server owner |
| 404 | Job not found | It expired (jobs last about an hour) or belongs to another key |
| 422 | Invalid body | Claim too short or long, `limit` out of range |
| 429 | Rate limit | Wait for the `Retry-After` seconds |
| 502 | Search failed (`/v1/search`) | Retry; check your Gemini key and quota |
| 503 | Server busy, or no API keys configured | Retry after `Retry-After` |

A job with `status: "failed"` includes `error.message` (secrets removed). A wrong or exhausted Gemini key shows up here.

Limits: each API key can start 10 checks or searches per minute and read job status 120 times per minute.
Polling every 5 seconds is fine.

## 7. For the server owner

### Create keys for callers

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Give each caller a different key. List them in the server's `API_KEYS`, comma separated. To revoke one, remove it and restart.
With no `API_KEYS` set, the server refuses every request.

### Run it

```powershell
copy .env.example .env      # set API_KEYS (and optionally S2_API_KEY)
run_api.bat                 # or: .venv\Scripts\python.exe -m uvicorn api:app --host 0.0.0.0 --port 8000
```

`localhost` only works on the same computer. Other machines need an address that reaches the server:

| Option | Good for | How |
|---|---|---|
| Same network (LAN) | Testing | Use your PC's IP from `ipconfig`, e.g. `http://192.168.1.25:8000`, and allow port 8000 in Windows Firewall. Use HTTPS if keys cross anything untrusted. |
| Tunnel | Temporary sharing | Cloudflare Tunnel, ngrok or Tailscale gives an HTTPS address. Your PC must stay on. |
| Cloud server | Real use | Deploy the included `Dockerfile` (Cloud Run, Render, Railway, a VM). Set `API_KEYS` as environment variables. Put HTTPS in front. |

```bash
docker build -t evidence-api .
docker run -p 8000:8000 -e API_KEYS=key1,key2 evidence-api
```

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `API_KEYS` | none | Allowed caller keys (required) |
| `API_ALLOW_SERVER_GEMINI_KEY` | off | If `true`, callers without `X-Gemini-Key` use the server's `VERTEX_API_KEY` (you pay) |
| `VERTEX_API_KEY` | none | Server's own Gemini key, used only when the setting above is on |
| `S2_API_KEY` | none | Semantic Scholar key, reduces rate limiting |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Model used for judging |
| `API_RATE_LIMIT_PER_MIN` | 10 | Starts per key per minute |
| `API_POLL_LIMIT_PER_MIN` | 120 | Status reads per key per minute |
| `API_MAX_ACTIVE_JOBS` | 20 | Server returns 503 above this |
| `API_WORKERS` | 2 | Jobs run at the same time |
| `API_CACHE_TTL_HOURS` | 24 | How long a result is reused |

Run **one** server process: jobs and the cache live in memory and are lost on restart.
