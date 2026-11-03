"""Corpus ids must never reach the prose a recruiter reads."""

from job_scout.graph.nodes.tailor import _clean


def test_strips_parenthesised_and_ranged_ids() -> None:
    assert _clean("consistent quality (cv-bullet-016). This") == "consistent quality. This"
    assert _clean("initiatives (cv-bullet-021–cv-bullet-027). My") == "initiatives. My"
    assert _clean("metrics (cv-bullet-040, cv-bullet-041).") == "metrics."


def test_keeps_normal_parentheses() -> None:
    assert _clean("automation (n8n, Claude) (cv-bullet-007), data") == "automation (n8n, Claude), data"


def test_groq_uses_json_schema_structured_output() -> None:
    from job_scout.llm import structured_method

    assert structured_method("groq:openai/gpt-oss-120b") == "json_schema"
    assert structured_method("openai:gpt-4o-mini") == "function_calling"


def test_strip_corpus_ids_covers_education_and_skills() -> None:
    from job_scout.graph.nodes.tailor import _strip_corpus_ids
    from job_scout.graph.schemas import CVContent, TailoringPack

    pack = TailoringPack(
        cv=CVContent(
            headline="Ops lead (cv-summary-001)",
            summary="s",
            skills=["Excel (cv-bullet-003)"],
            education=["Bachelor's degree, Modern languages (cv-bullet-045)"],
        ),
        cover_letter="x",
    )
    cleaned = _strip_corpus_ids(pack).cv
    assert cleaned.headline == "Ops lead"
    assert cleaned.skills == ["Excel"]
    assert cleaned.education == ["Bachelor's degree, Modern languages"]
