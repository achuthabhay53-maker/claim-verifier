# Claim Evidence Finder

Type a research claim. The app finds papers on PubMed and Semantic Scholar, then checks whether each paper
**really** supports the claim, how **directly**, and how **strongly**.

It is built as an evidence-validation tool, not a paper summarizer. For each paper it answers three questions:

1. Does the paper actually discuss the claim?
2. Does it support or contradict it?
3. How strong and direct is that evidence?

## How it works

```
claim ──► 1. Search ──► 2. Validate ──► 3. Second search (automatic, only if needed)
```

**1. Search** ([find_papers.py](find_papers.py), [evidence.py](evidence.py))
- The claim is **not** sent to PubMed as a sentence. PubMed requires every word, so a full sentence often finds only
  a handful of papers. Gemini instead lists search terms and synonyms, and the app builds
  `(intervention terms) AND (setting terms) AND (outcome terms)`. If that finds fewer than 8 papers, it retries once
  without the outcome terms. The page shows the query that was used. A query you type yourself is used as typed.
- Medical topics search **PubMed only**. All other topics search **PubMed + Semantic Scholar**.
  The topic is auto-detected from keywords and can be overridden in the sidebar.
- Results are merged and de-duplicated (by DOI, then PMID, then title).
- Citation counts are added with a Semantic Scholar lookup by DOI/PMID (PubMed has no citation counts).

**2. Validate** ([evidence.py](evidence.py))
- Gemini splits the claim into **intervention, comparator, outcome, population** and decides which
  **outcome level** the claim needs (see below).
- For every paper, Gemini fills in a structured checklist: study design, sample size, intervention,
  comparator, the outcomes actually measured, limitations and key quotes.
- Rules written in code then downgrade over-generous labels. Every downgrade shows its reason on the page. They check
  the intervention, the comparator, the **population** (for example anaesthesia residents are not surgical trainees),
  and the outcome level. Evidence **against** a claim gets the same care: a null result from a mismatched or small
  study (fewer than 30 people) is capped at `MIXED`, because it cannot rule a benefit out.
- If fewer than 8 papers were found or checked, the page warns that the answer is inconclusive.
- Each quote is checked to appear **word for word** in the abstract. Invented quotes are flagged.

**3. Second search**
If no on-topic paper answers the claim at the outcome level it needs, the app runs one more search aimed
at that outcome (for example complications or survival), checks only the new papers and merges them in.

### The outcome ladder

A claim about a higher level cannot be proven by evidence from a lower one. Better simulator scores do not
show that patients survive more often.

| Level | What was measured |
|------:|-------------------|
| 1 | Knowledge, satisfaction, confidence, cognitive load |
| 2 | Performance inside the training tool or simulator |
| 3 | Skill assessed on a standard task (for example OSATS) |
| 4 | Performance or errors in real operations / practice |
| 5 | Patient outcomes (complications, survival, safety) |

### Labels

| Label | Meaning |
|-------|---------|
| `SUPPORTS` | Direct evidence for the claim at the level it needs |
| `PARTIALLY_SUPPORTS` | Related but not an exact match (a variant intervention, a different comparator) |
| `CONTRADICTS` | Evidence against the claim |
| `MIXED` | Findings point both ways |
| `INSUFFICIENT_EVIDENCE` | On topic, but did not measure what the claim needs |
| `IRRELEVANT` | About a different intervention |

Strength is `strong`, `moderate`, `weak` or `indirect`, based on study design, sample size and directness.

## Setup

Requires Python 3.13 (older 3.x versions probably work, but only 3.13 was used).

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env      # then fill in your keys
```

`.env` (never committed):

```
S2_API_KEY=...          # Semantic Scholar key; free, avoids rate limiting
VERTEX_API_KEY=...      # Vertex AI API key (Gemini); used for claim analysis and evidence validation
```

Both keys are optional to start: without `S2_API_KEY` searches still work but are rate-limited, and without
`VERTEX_API_KEY` you can search but not validate. You can also paste the Vertex key in the sidebar.
The default model is `gemini-3.5-flash`; change it in the sidebar if your key has access to another one.

## Run

Double-click [run.bat](run.bat), or:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

Use the `.venv` interpreter every time. A different Python can have different package versions, which causes
confusing errors.

Then:
1. Enter your claim. Leave the search box empty for the automatic keyword search, or type your own query
   (it can be a PubMed boolean query).
2. Click **1. Search papers**.
3. Click **2. Validate evidence for the claim**.
4. Read the headline result, the table (downloadable as CSV) and the per-paper details.

## Use it as an API (from another app or machine)

**Full guide for callers and server owners: [API.md](API.md).**

`api.py` exposes the same pipeline over HTTP. Start it with `run_api.bat` (or
`uvicorn api:app --host 0.0.0.0 --port 8000`); interactive docs are at `/docs`.

Two different keys are involved:

- **`X-API-Key`**: a password *you* invent for each caller. List them in the server's `API_KEYS` (comma-separated;
  make each with `python -c "import secrets; print(secrets.token_urlsafe(32))"`). With no `API_KEYS` the API
  refuses every request.
- **`X-Gemini-Key`**: the caller's **own** Gemini (Vertex AI) key. Their usage is billed to them, and your key is
  never used for their requests. The key is used for that one job only; it is never stored, cached, logged or
  returned, and it is stripped from error messages. A request without it gets `400`.

(To let callers without a key use the server's `VERTEX_API_KEY`, set `API_ALLOW_SERVER_GEMINI_KEY=true`. It is off by
default.) `S2_API_KEY` is optional and stays on the server.

| Endpoint | What it does |
|---|---|
| `GET /health` | No key needed. Reports whether keys are configured. |
| `POST /v1/search` | `{claim, limit}` → papers and how the query was built. No judging. |
| `POST /v1/verify` | `{claim, limit, deeper, enrich, use_cache}` → `{job_id}` straight away (a full check takes about a minute). |
| `GET /v1/jobs/{job_id}` | `status` (`queued`/`running`/`done`/`failed`), `progress` 0–1, then `result` (headline, counts, papers, per-paper labels, quotes). |

```bash
curl -X POST http://HOST:8000/v1/verify -H "X-API-Key: YOUR_KEY" -H "X-Gemini-Key: YOUR_OWN_GEMINI_KEY" \
     -H "Content-Type: application/json" -d '{"claim": "Virtual reality training improves surgical skills."}'
curl http://HOST:8000/v1/jobs/JOB_ID -H "X-API-Key: YOUR_KEY"
```

```python
import time, requests
H = {"X-API-Key": "YOUR_KEY", "X-Gemini-Key": "YOUR_OWN_GEMINI_KEY"}
job = requests.post("http://HOST:8000/v1/verify", headers=H, json={"claim": "..."}).json()
while (r := requests.get(f"http://HOST:8000{job['status_url']}", headers=H).json())["status"] in ("queued", "running"):
    time.sleep(5)
print(r["result"]["summary"]["headline"])
```

Behaviour to know: a job is visible only to the key that created it; the same claim is served from a 24-hour cache
(`use_cache: false` to force a fresh run); each key may start 10 checks/searches per minute and read job status 120 times per minute (`429` + `Retry-After`) and the
server answers `503` when more than 20 jobs are active; jobs and cache live in memory, so a restart loses them and
you should run **one** server process. Each caller's Gemini usage is billed to their own key, so **HTTPS is essential** (their key travels in a header).

**Putting it on another machine safely.** Use HTTPS: run it behind a reverse proxy (nginx, Caddy, a cloud load
balancer) that terminates TLS, because API keys travel in a header. A `Dockerfile` is included
(`docker build -t evidence-api .`, then `docker run -p 8000:8000 -e API_KEYS=... -e VERTEX_API_KEY=... evidence-api`).
Prefer restricting the port to the caller's IP range. Rotate a key by editing `API_KEYS` and restarting.

## Tests

The default suite is offline: no network and no API keys.

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
```

Smoke tests against the real services are skipped unless you opt in:

```powershell
$env:RUN_LIVE = "1"; .venv\Scripts\python.exe -m pytest tests/test_live.py
```

## Logs

Everything is logged to `logs/research.log` (rotating, API keys never logged) and to the console. The page
has an **Activity log** panel at the bottom. The log shows every HTTP attempt, retries, routing decisions,
and the full traceback for any failure.

## GitHub automation (Gemini)

Both workflows use [`google-github-actions/run-gemini-cli`](https://github.com/google-github-actions/run-gemini-cli)
and need one repository secret named `VERTEX_API_KEY` (Settings > Secrets and variables > Actions; get a key
from Google AI Studio).

| Workflow | What it does |
|----------|--------------|
| [gemini-scheduled.yml](.github/workflows/gemini-scheduled.yml) | Weekdays 06:00 UTC (and on demand): runs the tests, has Gemini explain the result, opens or updates an issue if they fail |
| [gemini-chat.yml](.github/workflows/gemini-chat.yml) | Comment `@gemini-cli <question>` on an issue or pull request and Gemini replies. Only owners, members and collaborators can trigger it |

## Project layout

```
app.py              Streamlit page
find_papers.py      Search, retries, parsing, merging, citation lookup, logging
evidence.py         Claim breakdown, paper checklist, rules, quote check, summary, second search
tests/              Offline tests (+ opt-in live tests)
.github/workflows/  Gemini automation
```

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `unexpected keyword argument ...` right after code changes | Streamlit is still running old code. Stop it (Ctrl+C) and start it again |
| `429 RESOURCE_EXHAUSTED` from Gemini | Quota limit on the Vertex key. The app retries with backoff and carries on; if it keeps failing, wait a minute or ask for a higher quota |
| `404 NOT_FOUND` for a model | Your key cannot use that model name. Try another in the sidebar (for example `gemini-2.5-flash`) |
| `401` / `403` from Gemini | The Vertex key is wrong, disabled or lacks access (check `VERTEX_API_KEY`) |
| Semantic Scholar `HTTP 429` in the log | Rate limit. The app retries and continues; set `S2_API_KEY` to reduce it |
| Citation counts show `n/a` | The lookup was rate limited or the paper has no DOI/PMID match. Searching still works |
| Every paper shows `ERROR` | Open the Activity log; the traceback says why (key, credits, network) |

## Limitations

- Papers are judged from **abstracts only**. Abstracts often omit sample sizes, bias and secondary outcomes.
  Reading full texts (for example via Unpaywall or CORE) is the main next step.
- Each search looks at the top results per source, so "insufficient evidence" means *none of the papers
  found*, not *no such evidence exists*.
- Outcome levels are assigned by the model and can vary slightly between runs. The final label is also
  shaped by the rules in code, which makes it more stable than the raw model answer.
- The medical-topic detection is a keyword list, a rough guess. Use the sidebar override when it is wrong.
- This tool supports a human reviewer. It does not replace one.
