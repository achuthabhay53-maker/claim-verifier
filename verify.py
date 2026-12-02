"""The whole pipeline as one function: claim in, evidence verdict out. Used by the API (and usable from scripts)."""
from __future__ import annotations

import logging
from typing import Callable

import find_papers as fp
from evidence import (DEFAULT_MODEL, THIN_RESULT_THRESHOLD, analyze_papers, deeper_pass, plan_and_search,
                      summarize)

log = logging.getLogger("research")

ProgressCb = Callable[[str, float], None]   # (message, fraction 0..1)


def _clean_paper(p: dict, index: int) -> dict:
    keep = ("title", "abstract", "year", "authors", "venue", "citations", "doi", "pmid", "url", "pdf_url", "round")
    out = {k: p.get(k) for k in keep}
    out["index"] = index
    out["sources"] = p.get("sources") or ([p["source"]] if p.get("source") else [])
    return out


def verify_claim(api_key: str, claim: str, *, limit: int = 15, model: str = DEFAULT_MODEL, enrich: bool = True,
                 deeper: bool = True, only_abstract: bool = True, progress: ProgressCb | None = None) -> dict:
    """Search, validate and summarise. Raises on failures that make an answer impossible (e.g. bad API key);
    a failure on a single paper is reported inside the result instead."""
    say = progress or (lambda msg, frac: None)
    medical = fp.is_medical(claim)

    say("Planning the search", 0.02)
    try:
        papers, errors, plan = plan_and_search(api_key, model, claim, limit, medical, enrich)
    except Exception as e:                      # planner failed: fall back to the raw sentence so we still answer
        log.exception("Search planning failed; using the raw claim")
        papers, errors = fp.run_search(claim, limit, medical, enrich=enrich)
        plan = {"explanation": f"Search planning failed ({e.__class__.__name__}); the claim text was searched as-is.",
                "terms": {}, "precise": claim, "precise_count": len(papers), "relaxed": None,
                "relaxed_count": None, "relaxed_used": False, "queries": {"pubmed": claim, "semanticscholar": claim}}
    if only_abstract:
        papers = [p for p in papers if p.get("abstract")]
    if not papers:
        return {"claim": claim, "medical_routing": medical, "plan": plan, "errors": errors, "papers": [],
                "results": [], "claim_info": None, "summary": None, "deeper": None,
                "warnings": ["No papers were found for this claim."]}

    def per_paper(d, n):
        say(f"Analyzed {d}/{n} papers", 0.1 + 0.7 * d / n)

    say(f"Analyzing {len(papers)} papers", 0.1)
    claim_info, results = analyze_papers(api_key, model, claim, papers, progress_cb=per_paper)
    summary = summarize(claim_info, results)

    deeper_out = None
    if deeper and summary["needs_deeper"]:
        say("Evidence level too low; running a second, outcome-targeted search", 0.82)
        deeper_out = deeper_pass(api_key, model, claim, claim_info, papers, limit, medical, enrich, only_abstract,
                                 progress_cb=lambda d, n: say(f"Second search: analyzed {d}/{n} new papers",
                                                              0.82 + 0.15 * d / n))
        results.update(deeper_out["results"])
        papers = papers + deeper_out["papers"]
        summary = summarize(claim_info, results, deeper_query=deeper_out["query"])

    warnings = []
    if summary.get("thin"):
        warnings.append(f"Only {summary['n_checked']} paper(s) were checked (fewer than {THIN_RESULT_THRESHOLD}); "
                        "treat the answer as inconclusive.")
    failed = sum(1 for r in results.values() if r["label"] == "ERROR")
    if failed:
        warnings.append(f"{failed} paper(s) could not be analyzed.")
    say("Done", 1.0)
    return {
        "claim": claim,
        "model": model,
        "medical_routing": medical,
        "plan": plan,
        "claim_info": claim_info,
        "summary": summary,
        "papers": [_clean_paper(p, i) for i, p in enumerate(papers)],
        "results": [{"index": i, **results[i]} for i in sorted(results)],
        "deeper": None if deeper_out is None else {k: deeper_out[k] for k in ("query", "explanation", "found", "errors")},
        "errors": errors,
        "warnings": warnings,
    }
