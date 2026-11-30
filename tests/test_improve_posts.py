"""Smoke test: improve_posts.py must import and build both prompts.
Guards against an edit dropping module-level constants (FOOTER_SPLIT, PROMPT ...),
which made every rewrite fail with NameError on 2026-11-30."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import improve_posts as ip  # noqa: E402


def test_constants_present():
    for name in ("FOOTER_SPLIT", "TAIL_RX", "MARKER_RX", "CODE_RX", "SYSTEM", "PROMPT"):
        assert hasattr(ip, name), name


def test_prompt_formats_in_both_modes():
    for rule in (ip.SOURCES_RULE_DEFAULT, ip.SOURCES_RULE_PROBATION):
        text = ip.PROMPT.format(min_words=1800, unverified="-", flagged="-", feedback="",
                                title="T", body="B", sources_rule=rule)
        assert rule in text and "===BODY===" in text


def test_split_content_strips_tails():
    body = "Intro\n\n## Related reading\n- x\n" + ip.FOOTER_SPLIT + "\nfooter"
    assert ip.split_content(body) == "Intro"
