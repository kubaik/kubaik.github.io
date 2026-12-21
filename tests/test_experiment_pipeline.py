"""Every new post must ship with a validated experiment (experiment_pipeline.py)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from adsense_fixes import experiment_pipeline as xp  # noqa: E402

EXP = xp.experiments_dir(ROOT)
needs_exp = pytest.mark.skipif(EXP is None, reason="kubailabs-experiments not checked out")

GOOD = '''import random
from _lib.sim import check, table
rng = random.Random(7)
a = sum(rng.random() < 0.2 for _ in range(1000)); b = sum(rng.random() < 0.05 for _ in range(1000))
print("TITLE: Measured: duplicates with and without keys")
print("SCOPE: simulates a client; the 20% and 5% rates are inputs, not measurements.")
print()
print(table(["Strategy", "Duplicates"], [["no key", a], ["key", b]]))
check(b < a, "keys reduce duplicates")
check(a > 0, "failures happen")
'''


@pytest.mark.parametrize("topic,ok", [
    ("Designing webhooks with delivery guarantees", True),
    ("Idempotency keys for payment retries", True),
    ("Read replicas and replication lag", True),
    ("Threat modeling a new API endpoint", False),
    ("Choosing a career path in engineering", False),
])
def test_measurable_topics(topic, ok):
    assert xp.topic_is_measurable(topic) is ok


@pytest.mark.parametrize("code,needle", [
    ("import socket\n", "socket"),
    ("import subprocess\n", "subprocess"),
    ('from pathlib import Path\nPath("x").write_text("y")\n', "write_text"),
    ('eval("1")\n', "eval"),
    ("import time\n", "time"),
    ("import random\nprint(random.random())\n", "seeded"),
])
def test_static_rejects_unsafe_code(code, needle):
    assert any(needle in p for p in xp.static_problems(code))


def test_static_accepts_good_code():
    assert xp.static_problems(GOOD) == []


@needs_exp
def test_dynamic_accepts_good_and_rejects_failing_claim():
    out, problems = xp.run_candidate(xp.extract_code(GOOD), EXP)
    assert problems == [] and out.startswith("TITLE: Measured:")
    bad = GOOD.replace("check(b < a", "check(b > a")
    out, problems = xp.run_candidate(xp.extract_code(bad), EXP)
    assert out is None and "exited" in problems[0]


@needs_exp
def test_dynamic_rejects_nondeterminism_and_illustrative():
    nd = GOOD + 'print(hash("x") % 997)\n'  # str hashes differ per PYTHONHASHSEED
    assert any("non-deterministic" in p for p in xp.run_candidate(xp.extract_code(nd), EXP)[1])
    ill = GOOD.replace("simulates a client", "an illustrative client")
    assert any("illustrative" in p for p in xp.run_candidate(xp.extract_code(ill), EXP)[1])


def test_ci_without_token_blocks_publishing(monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("EXPERIMENTS_PUSH", raising=False)
    if EXP is not None:
        assert "EXPERIMENTS_REPO_TOKEN" in xp.publish_blocker(ROOT)
    monkeypatch.setenv("EXPERIMENTS_PUSH", "true")
    assert (xp.publish_blocker(ROOT) is None) is (EXP is not None)


def test_article_context_forbids_own_measured_section():
    ctx = xp.article_context("TITLE: Measured: x\nSCOPE: y\n\n|a|\n|---|\n")
    assert "do not write" in ctx.lower() and "Measured: x" in ctx


def test_config_requires_experiments():
    import yaml
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    assert xp.required(cfg) is True
