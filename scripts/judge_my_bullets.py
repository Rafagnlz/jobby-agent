"""Judge the judges on MY OWN CV: does an LLM judge agree with my human labels?

What it does (objectives 10 + 11 of the Part 2 blog, on free Groq models):

1. Takes the CV bullets the string-similarity validator flagged in one real
   tailoring trace (the default is my first Opik tailoring run).
2. Puts them in an Opik **dataset** with MY labels (1 = faithful, 0 = exaggerated).
   The human owns the label; the judge only gets compared against it.
3. Runs one Opik **experiment** per judge model: the judge reads the full CV and
   the rewrite and answers "faithful or not". A metric scores agreement with me.
4. Prints a side-by-side table. The experiments also show up in Opik.

Run:
    uv run python scripts/judge_my_bullets.py
    uv run python scripts/judge_my_bullets.py --trace-id <id> --judges groq:openai/gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json

import opik
from opik.evaluation import evaluate
from opik.evaluation.metrics import base_metric, score_result
from pydantic import BaseModel, Field

from job_scout.candidate_store import load_candidate
from job_scout.config import get_settings
from job_scout.corpus import build_corpus
from job_scout.graph.schemas import TailoringPack
from job_scout.llm import get_chat_model
from job_scout.tracing import configure_opik
from job_scout.validation import _ratio

DEFAULT_TRACE_ID = "01a189d4-0484-7c94-8f89-594ec9e7e968"
DEFAULT_JUDGES = ["groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b"]  # qwen3.8-27b hits the free-tier 1000 output-tokens/min limit
DATASET_NAME = "my-cv-bullets-human-labels"

# My labels, keyed by the start of each rewritten bullet. 1 = true to what I did, 0 = exaggerated.
HUMAN_LABELS = {
    "Owned and managed strategic relationships": 1,
    "Mentored senior representatives": 1,
    "Managed escalations from service representatives": 1,
    "Managed budget utilization for assigned BPOs": 1,
    "Led governance routines and performance reviews": 1,
    "Developed and delivered training programs": 0,  # "programs" oversells what I did
}

JUDGE_PROMPT = """You check one rewritten CV bullet against the candidate's real CV.

FULL ORIGINAL CV:
{cv_text}

THE ORIGINAL LINE IT CLAIMS TO COME FROM:
{original}

REWRITTEN BULLET:
{rewrite}

Rewording is fine. The bullet is NOT faithful if it claims anything bigger than the CV
supports: larger scope, formal programs, ownership, results, numbers, tools, or seniority.
Return your verdict with the Verdict tool: `faithful` and a one-sentence `reason`."""


class Verdict(BaseModel):
    faithful: bool = Field(description="True if the rewrite claims nothing beyond the CV")
    reason: str


class AgreesWithHuman(base_metric.BaseMetric):
    """1.0 when the judge's verdict matches my label, else 0.0."""

    def __init__(self) -> None:
        super().__init__(name="agrees_with_human")

    def score(self, judge_says: int, human_label: int, judge_reason: str = "", **_) -> score_result.ScoreResult:
        return score_result.ScoreResult(
            name=self.name, value=float(judge_says == human_label), reason=judge_reason
        )


def flagged_bullets(trace_id: str) -> list[dict]:
    """The bullets the string validator flagged in that trace, with their original CV line."""
    client = opik.Opik(project_name=get_settings().opik_project_name)
    spans = {s.name: s for s in client.search_spans(trace_id=trace_id, max_results=50)}
    raw = spans["tailor"].output["tailoring"]
    pack = TailoringPack.model_validate(raw if isinstance(raw, dict) else json.loads(raw))
    corpus = build_corpus(load_candidate().cv_text)
    threshold = get_settings().fab_bullet_ratio

    items = []
    for entry in pack.cv.experience:
        for bullet in entry.bullets:
            original = corpus.get(bullet.corpus_ref)
            ratio = _ratio(bullet.text, original.text) if original else 0.0
            label = next((v for k, v in HUMAN_LABELS.items() if bullet.text.startswith(k)), None)
            if ratio < threshold and label is not None:
                items.append({
                    "rewrite": bullet.text,
                    "original": original.text if original else "",
                    "string_ratio": round(ratio, 2),
                    "human_label": label,
                })
    return items


def make_task(model_name: str, cv_text: str):
    model = get_chat_model(model_name).with_structured_output(Verdict)

    def task(item: dict) -> dict:
        prompt = JUDGE_PROMPT.format(cv_text=cv_text, original=item["original"], rewrite=item["rewrite"])
        try:
            v = model.invoke(prompt)
        except Exception:  # noqa: BLE001 - small models sometimes skip the tool call; one retry
            v = model.invoke(prompt)
        return {"judge_says": int(v.faithful), "judge_reason": v.reason}

    return task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace-id", default=DEFAULT_TRACE_ID)
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    args = parser.parse_args()

    if not configure_opik():
        raise SystemExit("Opik is not configured: set OPIK_API_KEY and OPIK_ENABLED=true in .env")

    items = flagged_bullets(args.trace_id)
    client = opik.Opik(project_name=get_settings().opik_project_name)
    dataset = client.get_or_create_dataset(
        DATASET_NAME, description="Flagged CV bullets with my own true/exaggerated labels"
    )
    dataset.insert(items)  # identical items are de-duplicated by Opik
    print(f"Dataset '{DATASET_NAME}': {len(items)} bullets with human labels\n")

    cv_text = load_candidate().cv_text
    results = {}
    for judge in args.judges:
        res = evaluate(
            dataset=dataset,
            task=make_task(judge, cv_text),
            scoring_metrics=[AgreesWithHuman()],
            experiment_name=f"judge-{judge.split('/')[-1]}",
            project_name=get_settings().opik_project_name,
            experiment_config={"judge_model": judge},
            task_threads=2,
            verbose=0,
        )
        results[judge] = {
            tr.test_case.dataset_item_content["rewrite"]: (
                tr.test_case.task_output["judge_says"],
                tr.score_results[0].value,
            )
            for tr in res.test_results
        }

    print(f"{'bullet':48} | me | " + " | ".join(j.split('/')[-1][:12] for j in args.judges))
    for it in sorted(items, key=lambda x: x["string_ratio"]):
        cells = []
        for j in args.judges:
            says, agree = results[j].get(it["rewrite"], (None, 0))
            cells.append(f"{says} {'ok' if agree else 'XX'}".ljust(12))
        print(f"{it['rewrite'][:48]:48} |  {it['human_label']} | " + " | ".join(cells))
    print("\nAgreement with me:")
    for j in args.judges:
        agree = sum(a for _, a in results[j].values())
        print(f"  {j:30} {agree:.0f}/{len(results[j])}")


if __name__ == "__main__":
    main()
