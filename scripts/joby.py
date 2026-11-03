"""Joby's engine: the Buen Paso HQ employee runs Job Scout through this script.

Two commands, both using the saved candidate (data/candidate/profile.json) and
traced in Opik like any other run (tag ``joby``):

    # find jobs for a role/location (overrides the profile's roles/locations for this run)
    uv run python scripts/joby.py search --role "Customer Success Manager" --location "Medellín, Colombia" --out DIR

    # tailor ONE job: a pasted posting (JSON with title/company/location/description/url) ...
    uv run python scripts/joby.py tailor --job-file DIR/job.json --out DIR
    # ... or a job from an earlier search
    uv run python scripts/joby.py tailor --search-file DIR/search.json --pick 3 --out DIR

``tailor`` writes cv.html and cover_letter.html (ready to upload to Google Drive,
which converts HTML into an editable Google Doc) plus result.json with the fit
score and the fabrication validator's flags. The grounding rules are the same
as in the app: every CV bullet must point at a real corpus item.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import sys
from pathlib import Path
from uuid import uuid4

import job_scout.graph  # noqa: F401 - import the graph first (jobs_api <-> fetch_jobs import order)
from job_scout.candidate_store import load_candidate
from job_scout.config import get_settings
from job_scout.graph import get_compiled_graph
from job_scout.graph.nodes.rank_jobs import rank_jobs
from job_scout.graph.schemas import JobPosting, Profile, RankedJob, TailoringPack
from job_scout.runner import stream_search
from job_scout.tools.jobs_api import location_to_country, run_search
from job_scout.tracing import configure_opik, get_tracer, trace_graph

TAGS = ["joby"]


def _candidate():
    stored = load_candidate()
    if stored is None:
        sys.exit("No saved candidate. Load the CV once in the Job Scout app (data/candidate/profile.json).")
    return stored


def _direct_search(profile: Profile, query: str, location: str, remote: bool) -> tuple[list[RankedJob], list[str]]:
    """Search EXACTLY what Rafael asked for, then rank with the app's ranking prompt.

    The graph lets an LLM write the query from the profile; on Nov 3 2026 it wrote
    "Senior Sales Supervisor AI-driven customer success remote" and JSearch found 0.
    When a human names the role, their words are the query.
    """
    jobs, sources = run_search(query=query, location=location or None, country=location_to_country(location), remote=remote)
    ranked = rank_jobs({"profile": profile, "jobs": jobs})["ranked_jobs"] if jobs else []
    return ranked, sources


def cmd_search(args: argparse.Namespace) -> None:
    stored = _candidate()
    profile: Profile = stored.profile.model_copy(deep=True)
    if args.location:
        profile.locations = [args.location]
    if args.remote:
        profile.remote_ok = True

    if args.role:  # Rafael named the role: search his words, not an LLM rewrite
        run = _direct_search
        if configure_opik():
            import opik

            run = opik.track(name="joby.search", tags=TAGS + ["search"], metadata={"query": args.role})(run)
        ranked_jobs, sources = run(profile, args.role, args.location, args.remote)
    else:  # no role given: the agent picks the query from the profile (the tutorial's graph)
        result = None
        for kind, payload in stream_search(profile, cv_text=stored.cv_text, thread_id=str(uuid4()), tags=TAGS + ["search"]):
            if kind == "result":
                result = payload
        if result is None or result.failed:
            sys.exit(f"Search failed: {getattr(result, 'error_message', 'no result')}")
        ranked_jobs, sources = result.ranked_jobs, result.jobs_sources

    jobs = [
        {
            "job_id": r.job.job_id,
            "title": r.job.title,
            "company": r.job.company,
            "location": r.job.location,
            "remote": r.job.remote,
            "url": r.job.url,
            "source": r.job.source,
            "fit_score": r.fit_score,
            "why": r.fit_explanation,
            "gaps": r.gaps,
            "description": r.job.description,
        }
        for r in sorted(ranked_jobs, key=lambda r: r.fit_score, reverse=True)
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "search.json").write_text(
        json.dumps({"sources": sources, "jobs": jobs}, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"sources: {', '.join(sources)} | {len(jobs)} ranked | saved {out / 'search.json'}")
    for n, j in enumerate(jobs[: args.top], 1):  # tailor one later with --pick N
        print(f"#{n} [{j['fit_score']}] {j['title']} | {j['company']} | {j['location']} | {j['url']}")


def _job_from_args(args: argparse.Namespace) -> JobPosting:
    if args.job_file:
        raw = json.loads(Path(args.job_file).read_text(encoding="utf-8"))
        key = f"{raw.get('company', '')}|{raw.get('title', '')}|{raw.get('url', '')}"
        return JobPosting(
            job_id="pasted-" + hashlib.sha1(key.encode()).hexdigest()[:10],
            title=raw.get("title", "Unknown role"),
            company=raw.get("company", "Unknown company"),
            location=raw.get("location", ""),
            remote=bool(raw.get("remote", False)),
            description=raw.get("description", ""),
            url=raw.get("url", ""),
            source="cache",
        )
    data = json.loads(Path(args.search_file).read_text(encoding="utf-8"))
    if not 1 <= args.pick <= len(data["jobs"]):
        sys.exit(f"--pick must be between 1 and {len(data['jobs'])}")
    match = data["jobs"][args.pick - 1]
    fields = {k: match[k] for k in ("job_id", "title", "company", "location", "remote", "description", "url", "source")}
    return JobPosting(**fields)


def cmd_tailor(args: argparse.Namespace) -> None:
    stored = _candidate()
    job = _job_from_args(args)
    if len(job.description) < 200:
        sys.exit("The job description is too short to tailor well (<200 characters). Paste the full posting.")

    # 1) Fit score for this one job (same ranking prompt as the search).
    ranked: list[RankedJob] = rank_jobs({"profile": stored.profile, "jobs": [job]})["ranked_jobs"]
    if not ranked:
        sys.exit("Ranking returned nothing for this job.")

    # 2) Tailor + validate on a fresh thread, entering the graph at the tailor node.
    final = _tailor_with_retry(stored, ranked, job.job_id)
    pack: TailoringPack | None = final.get("tailoring")
    if pack is None:
        sys.exit(f"Tailoring failed: {final.get('errors')}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = stored.profile.name or "Rafael Gonzalez"
    (out / "cv.html").write_text(_cv_html(pack, name), encoding="utf-8")
    (out / "cover_letter.html").write_text(_letter_html(pack, name), encoding="utf-8")
    report = final.get("fabrication_report")
    result = {
        "job": job.model_dump(exclude={"description"}),
        "fit_score": ranked[0].fit_score,
        "why": ranked[0].fit_explanation,
        "matched_skills": ranked[0].matched_skills,
        "gaps": ranked[0].gaps,
        "honesty_note": pack.honesty_note,
        "fabrication_flags": report.flags if report else 0,
        "claims_checked": report.claims_checked if report else 0,
        "flagged": [f.model_dump() for f in report.flagged] if report else [],
        "files": ["cv.html", "cover_letter.html"],
    }
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {k: result[k] for k in ("fit_score", "gaps", "fabrication_flags", "claims_checked", "flagged")}, ensure_ascii=False
        )
    )
    print(f"wrote {out / 'cv.html'}, {out / 'cover_letter.html'}, {out / 'result.json'}")


def _tailor_with_retry(stored, ranked: list[RankedJob], job_id: str, attempts: int = 2) -> dict:
    """Run tailor -> validate; retry once on a fresh thread if the model breaks its JSON.

    Groq's open models occasionally emit malformed structured output on a long
    CV ("Failed to parse tool call arguments as JSON", seen Nov 3 2026). It's
    random per call, so one clean retry usually fixes it; both attempts are traced.
    """
    for attempt in range(1, attempts + 1):
        thread_id = str(uuid4())
        tracer = get_tracer(thread_id, TAGS + ["tailor"] + (["retry"] if attempt > 1 else []))
        graph = trace_graph(get_compiled_graph(), tracer)
        config = {"configurable": {"thread_id": thread_id}, "callbacks": [tracer] if tracer else [], "recursion_limit": 25}
        inputs = {"profile": stored.profile, "cv_text": stored.cv_text, "ranked_jobs": ranked, "selected_job_id": job_id}
        try:
            for _ in graph.stream(inputs, config=config, stream_mode="updates"):
                pass
            return graph.get_state(config).values
        except Exception as exc:  # noqa: BLE001 - provider errors vary; report the last one
            print(f"attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:150]}", file=sys.stderr)
            if attempt == attempts:
                sys.exit("Tailoring failed twice. Try again in a minute (provider hiccup or rate limit).")
        finally:
            if tracer:
                tracer.flush()
    return {}


def _e(text: str) -> str:
    # The model writes non-breaking hyphens (U+2011, "T‑Mobile"); some ATS parsers drop them.
    return html.escape((text or "").replace("‑", "-").replace("‐", "-"))


def _cv_html(pack: TailoringPack, name: str) -> str:
    cv = pack.cv
    contact = (
        get_settings().scout_contact_line.strip() or "ADD YOUR CONTACT: email · phone · LinkedIn URL (SCOUT_CONTACT_LINE in .env)"
    )
    parts = [
        f"<h1>{_e(name)}</h1>",
        f"<p>{_e(contact)}</p>",
        f"<p><b>{_e(cv.headline)}</b></p>",
        f"<p>{_e(cv.summary)}</p>",
        "<h2>Experience</h2>",
    ]
    for entry in cv.experience:
        dates = f" — {_e(entry.dates)}" if entry.dates else ""
        parts.append(f"<h3>{_e(entry.role)} · {_e(entry.company)}{dates}</h3>")
        parts.append("<ul>" + "".join(f"<li>{_e(b.text)}</li>" for b in entry.bullets) + "</ul>")
    if cv.skills:
        parts += ["<h2>Skills</h2>", f"<p>{_e(' · '.join(cv.skills))}</p>"]
    if cv.education:
        parts += ["<h2>Education</h2>", "<ul>" + "".join(f"<li>{_e(x)}</li>" for x in cv.education) + "</ul>"]
    return _page("\n".join(parts))


def _letter_html(pack: TailoringPack, name: str) -> str:
    paragraphs = [p.strip() for p in pack.cover_letter.split("\n") if p.strip()]
    if not paragraphs or paragraphs[-1].lower() != name.lower():  # the model usually signs it already
        paragraphs.append(name)
    return _page("\n".join(f"<p>{_e(p)}</p>" for p in paragraphs))


def _page(body: str) -> str:
    return f'<!doctype html><html><head><meta charset="utf-8"></head><body>\n{body}\n</body></html>\n'


def main() -> None:
    parser = argparse.ArgumentParser(description="Joby (Buen Paso HQ) — search and tailor with Job Scout")
    sub = parser.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="find and rank jobs")
    s.add_argument("--role", default="")
    s.add_argument("--location", default="")
    s.add_argument("--remote", action="store_true")
    s.add_argument("--top", type=int, default=10)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_search)

    t = sub.add_parser("tailor", help="tailor CV + cover letter for one job")
    src = t.add_mutually_exclusive_group(required=True)
    src.add_argument("--job-file")
    src.add_argument("--search-file")
    t.add_argument("--pick", type=int, help="the #N shown by search")
    t.add_argument("--out", required=True)
    t.set_defaults(func=cmd_tailor)

    args = parser.parse_args()
    if getattr(args, "search_file", None) and not args.pick:
        parser.error("--search-file needs --pick N")
    args.func(args)


if __name__ == "__main__":
    main()
