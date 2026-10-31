"""Corpus ids must never reach the prose a recruiter reads."""

from job_scout.graph.nodes.tailor import _clean


def test_strips_parenthesised_and_ranged_ids() -> None:
    assert _clean("consistent quality (cv-bullet-016). This") == "consistent quality. This"
    assert _clean("initiatives (cv-bullet-021–cv-bullet-027). My") == "initiatives. My"
    assert _clean("metrics (cv-bullet-040, cv-bullet-041).") == "metrics."


def test_keeps_normal_parentheses() -> None:
    assert _clean("automation (n8n, Claude) (cv-bullet-007), data") == "automation (n8n, Claude), data"
